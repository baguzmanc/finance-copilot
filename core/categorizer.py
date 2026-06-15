"""
Categorizador de transacciones con Google Gemini API.

Toma un DataFrame de transacciones normalizadas (output de data_loader)
y agrega una columna 'category' con la categoría asignada por IA.

Diseño:
- Batching de 40 transacciones por request (sweet spot calidad/cuota)
- Rate limiting defensivo (sleep entre requests para respetar 15 RPM)
- Structured output JSON para parseo confiable
- Retry con backoff exponencial ante fallos transitorios
- Cache en disco (data/.category_cache.json) para no re-categorizar
  el mismo dataset entre runs y sobrevivir reinicios de Streamlit
- Fallback a 'Other' si una transacción falla después de 3 intentos

Uso típico:
    from core.categorizer import categorize_transactions
    df_categorized = categorize_transactions(df)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

import google.generativeai as genai


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

CATEGORIES = [
    "Revenue",
    "Payroll",
    "Rent",
    "Utilities",
    "Software & SaaS",
    "Cloud Infrastructure",
    "Marketing",
    "Professional Services",
    "Meals",
    "Transport",
    "Office Supplies",
    "Travel",
    "Bank Fees",
    "Taxes",
    "Refunds",
    "Loan/Financing",
    "Other",
]

BATCH_SIZE = 40                    # Transacciones por request a Gemini
SLEEP_BETWEEN_REQUESTS = 4.5       # Segundos. 60s / 15 RPM = 4s mínimo, dejamos margen.
MAX_RETRIES = 3                    # Intentos por batch antes de fallback
MODEL_NAME = "gemini-2.5-flash"

CACHE_PATH = Path(__file__).parent.parent / "data" / ".category_cache.json"


# ---------------------------------------------------------------------------
# Cache en disco
# ---------------------------------------------------------------------------

def _transaction_hash(description: str, amount: float) -> str:
    """
    Genera un hash estable de (description, amount) para usar como clave de cache.
    Si la misma transacción aparece en otro CSV, reusa la categoría sin llamar a Gemini.
    """
    key = f"{description.strip().lower()}|{round(amount, 2)}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def _load_cache() -> dict[str, str]:
    """Carga el cache de categorías desde disco. Si no existe, retorna dict vacío."""
    if not CACHE_PATH.exists():
        return {}
    try:
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_cache(cache: dict[str, str]) -> None:
    """Persiste el cache a disco."""
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Prompt y parseo
# ---------------------------------------------------------------------------

def _build_prompt(batch: list[dict]) -> str:
    """Construye el prompt para Gemini para un batch de transacciones."""
    categories_str = ", ".join(f'"{c}"' for c in CATEGORIES)

    transactions_text = "\n".join(
        f'{i+1}. "{tx["description"]}" | monto: {tx["amount"]:,.0f}'
        for i, tx in enumerate(batch)
    )

    prompt = f"""Eres un experto contador clasificando transacciones bancarias de una PYME tecnológica latinoamericana.

Categorías PERMITIDAS (usa SOLO estas, exactamente como están escritas):
{categories_str}

Reglas de clasificación:
- "Revenue": ingresos de clientes (Stripe, Mercado Pago, transferencias recibidas, pagos de facturas).
- "Payroll": sueldos, remuneraciones, honorarios fijos del equipo.
- "Rent": arriendo de oficina o espacio físico.
- "Utilities": luz, agua, internet, telefonía.
- "Software & SaaS": suscripciones a software (Notion, Slack, Figma, GitHub, Google Workspace).
- "Cloud Infrastructure": AWS, Vercel, GCP, Azure, hosting, infraestructura técnica.
- "Marketing": Google Ads, Meta Ads, LinkedIn Ads, publicidad.
- "Professional Services": contadores, abogados, consultores externos puntuales.
- "Meals": comida, almuerzos, cafetería, restaurantes.
- "Transport": Uber, taxis, combustible para movilización local.
- "Office Supplies": insumos, mobiliario, computadores, materiales de oficina.
- "Travel": vuelos, hoteles, viajes de negocios.
- "Bank Fees": comisiones bancarias, mantención de cuenta, transferencias internacionales.
- "Taxes": SII, IVA, F29, PPM, impuestos.
- "Refunds": devoluciones a clientes o de proveedores.
- "Loan/Financing": cuotas de crédito, préstamos, financiamiento.
- "Other": SOLO si realmente no calza en ninguna categoría anterior.

Transacciones a clasificar:
{transactions_text}

INSTRUCCIÓN DE FORMATO (CRÍTICA):
Responde ÚNICAMENTE con un array JSON válido. Cada elemento debe tener:
- "id": el número de la transacción (1, 2, 3...)
- "category": una de las categorías permitidas, exactamente como aparece arriba.

Ejemplo de formato esperado:
[{{"id": 1, "category": "Revenue"}}, {{"id": 2, "category": "Cloud Infrastructure"}}]

NO incluyas explicaciones, NO uses markdown, NO uses bloques de código. SOLO el array JSON.
"""
    return prompt


def _parse_response(response_text: str, batch_size: int) -> list[Optional[str]]:
    """Parsea la respuesta JSON de Gemini a una lista de categorías."""
    result: list[Optional[str]] = [None] * batch_size

    text = response_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
        text = text.strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return result

    if not isinstance(parsed, list):
        return result

    valid_categories = set(CATEGORIES)

    for item in parsed:
        if not isinstance(item, dict):
            continue
        idx = item.get("id")
        category = item.get("category")
        if not isinstance(idx, int) or idx < 1 or idx > batch_size:
            continue
        if not isinstance(category, str):
            continue
        if category not in valid_categories:
            match = next(
                (c for c in CATEGORIES if c.lower() == category.lower()),
                None,
            )
            if match is None:
                continue
            category = match
        result[idx - 1] = category

    return result


# ---------------------------------------------------------------------------
# Llamadas a Gemini con retry
# ---------------------------------------------------------------------------

def _call_gemini_with_retry(
    model: genai.GenerativeModel,
    prompt: str,
    batch_size: int,
) -> list[Optional[str]]:
    """Llama a Gemini con retry y backoff exponencial."""
    for attempt in range(MAX_RETRIES):
        try:
            response = model.generate_content(prompt)
            categories = _parse_response(response.text, batch_size)
            if sum(1 for c in categories if c is not None) >= batch_size // 2:
                return categories
            print(f"  Reintento {attempt + 1}: parseo insuficiente")
        except Exception as e:
            print(f"  Reintento {attempt + 1}: {type(e).__name__}: {e}")

        if attempt < MAX_RETRIES - 1:
            time.sleep(2 ** attempt)

    return [None] * batch_size


# ---------------------------------------------------------------------------
# Entry point público
# ---------------------------------------------------------------------------

def categorize_transactions(
    df: pd.DataFrame,
    use_cache: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Categoriza un DataFrame de transacciones."""
    if df.empty:
        df_out = df.copy()
        df_out["category"] = pd.Series(dtype=str)
        return df_out

    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY no encontrada. Configura el .env antes de categorizar."
        )

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(MODEL_NAME)

    cache = _load_cache() if use_cache else {}

    df_out = df.copy().reset_index(drop=True)
    categories: list[Optional[str]] = [None] * len(df_out)
    to_query_indices: list[int] = []

    for i, row in df_out.iterrows():
        h = _transaction_hash(row["description"], row["amount"])
        if h in cache:
            categories[i] = cache[h]
        else:
            to_query_indices.append(i)

    if verbose:
        cached_count = len(df_out) - len(to_query_indices)
        print(f"Categorizador: {cached_count} en cache, {len(to_query_indices)} a consultar")

    total_batches = (len(to_query_indices) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_num, start in enumerate(range(0, len(to_query_indices), BATCH_SIZE), 1):
        end = min(start + BATCH_SIZE, len(to_query_indices))
        batch_indices = to_query_indices[start:end]
        batch_data = [
            {
                "description": df_out.iloc[i]["description"],
                "amount": df_out.iloc[i]["amount"],
            }
            for i in batch_indices
        ]

        if verbose:
            print(f"  Batch {batch_num}/{total_batches} ({len(batch_data)} transacciones)...")

        prompt = _build_prompt(batch_data)
        batch_categories = _call_gemini_with_retry(model, prompt, len(batch_data))

        for local_idx, original_idx in enumerate(batch_indices):
            cat = batch_categories[local_idx]
            if cat is None:
                cat = "Other"
            categories[original_idx] = cat

            if batch_categories[local_idx] is not None:
                h = _transaction_hash(
                    df_out.iloc[original_idx]["description"],
                    df_out.iloc[original_idx]["amount"],
                )
                cache[h] = cat

        if batch_num < total_batches:
            if verbose:
                print(f"  Esperando {SLEEP_BETWEEN_REQUESTS}s (rate limit)...")
            time.sleep(SLEEP_BETWEEN_REQUESTS)

    if use_cache and to_query_indices:
        _save_cache(cache)

    df_out["category"] = categories

    if verbose:
        print(f"OK - Categorizadas {len(df_out)} transacciones")

    return df_out