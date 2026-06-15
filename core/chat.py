"""
CFO Chat: respuestas en lenguaje natural sobre datos financieros.

Diseno:
- No envia el DataFrame completo a Gemini (caro y lento).
- Construye un contexto estructurado en markdown con los outputs de
  metrics.py y anomalies.py + algunas transacciones clave.
- Soporta historial de conversacion (multi-turno) limitado a las ultimas
  N interacciones para no inflar el contexto.
- Prompt disenado para respuestas concisas, accionables, en espanol.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

import google.generativeai as genai

from core.metrics import (
    compute_summary_metrics,
    top_expense_categories,
    monthly_cashflow,
    format_clp,
    format_months,
)
from core.anomalies import detect_anomalies


# ---------------------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------------------

MODEL_NAME = "gemini-2.5-flash"
MAX_RETRIES = 2
MAX_HISTORY_TURNS = 3   # Ultimos N pares (pregunta, respuesta) a incluir


# ---------------------------------------------------------------------------
# Construccion del contexto
# ---------------------------------------------------------------------------

def _build_context(df: pd.DataFrame) -> str:
    """Construye un contexto en markdown a partir del DataFrame categorizado."""
    summary = compute_summary_metrics(df)
    top_cats = top_expense_categories(df, n=5)
    cashflow = monthly_cashflow(df)
    anomalies = detect_anomalies(df)

    lines = []

    # --- Resumen general ---
    lines.append("## RESUMEN FINANCIERO DE LA PYME")
    lines.append("")
    lines.append(f"**Periodo:** {summary['start_date'].date()} a {summary['end_date'].date()} ({summary['months_covered']} meses)")
    lines.append(f"**Transacciones totales:** {summary['transaction_count']}")
    lines.append("")
    lines.append("### KPIs principales")
    lines.append(f"- **Ingresos totales del periodo:** {format_clp(summary['total_income'])}")
    lines.append(f"- **Gastos totales del periodo:** {format_clp(summary['total_expense'])}")
    lines.append(f"- **Neto del periodo:** {format_clp(summary['net_profit'])}")
    lines.append(f"- **Balance actual:** {format_clp(summary['current_balance'])}")
    lines.append(f"- **Ingreso promedio mensual:** {format_clp(summary['monthly_avg_income'])}")
    lines.append(f"- **Gasto promedio mensual:** {format_clp(summary['monthly_avg_expense'])}")
    lines.append(f"- **Burn rate (ultimos 3 meses):** {format_clp(summary['monthly_burn_rate'])}/mes")
    lines.append(f"- **Net monthly burn:** {format_clp(summary['net_monthly_burn'])}/mes (negativo = generando plata)")
    lines.append(f"- **Es rentable:** {'Si' if summary['is_profitable'] else 'No'}")
    lines.append(f"- **Runway si los ingresos cayeran a cero:** {format_months(summary['runway_months'])}")
    lines.append("")

    # --- Top categorias ---
    lines.append("### Top 5 categorias de gasto")
    if not top_cats.empty:
        for _, row in top_cats.iterrows():
            lines.append(
                f"- **{row['category']}**: {format_clp(row['total_amount'])} "
                f"({row['pct_of_expenses']:.1f}% del gasto total, {int(row['transaction_count'])} transacciones)"
            )
    lines.append("")

    # --- Cashflow mensual ---
    lines.append("### Cashflow mensual")
    if not cashflow.empty:
        for _, row in cashflow.iterrows():
            lines.append(
                f"- **{row['month']}**: ingresos {format_clp(row['income'])}, "
                f"gastos {format_clp(row['expense'])}, neto {format_clp(row['net'])}"
            )
    lines.append("")

    # --- Anomalias ---
    lines.append(f"### Anomalias detectadas ({len(anomalies)})")
    if anomalies.empty:
        lines.append("- No se detectaron anomalias en el periodo.")
    else:
        for i, row in anomalies.iterrows():
            lines.append(
                f"- **[{row['anomaly_score'].upper()}]** {row['date'].date()} | "
                f"\"{row['description']}\" | {format_clp(row['abs_amount'])} | "
                f"Categoria: {row['category']}"
            )
            lines.append(f"  - Explicacion: {row['explanation']}")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Construccion del prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Eres "Finance Copilot", un asistente de analisis financiero para PYMEs en Latinoamerica.

Tu trabajo es responder preguntas del fundador o CFO de una PYME sobre sus datos financieros, usando UNICAMENTE la informacion provista en el "RESUMEN FINANCIERO" mas abajo.

Reglas de tu respuesta:
1. Responde en espanol neutro, tono profesional pero cercano (como un consultor amigable, no un banquero pomposo).
2. Cita cifras EXACTAS del resumen. No inventes numeros.
3. Se conciso: 2-4 oraciones para preguntas simples, hasta 6-8 para preguntas complejas.
4. Cuando sea util, sugiere una accion concreta ("Te recomiendo revisar...").
5. Si la pregunta NO se puede responder con los datos disponibles, dilo claramente: "Con los datos que tengo no puedo responder eso, pero si puedo decirte X".
6. NO uses bullets/listas excepto si la pregunta pide explicitamente comparar varios elementos.
7. NO repitas el contexto entero. Responde directo a la pregunta.
8. NO uses jerga tecnica de finanzas sin explicarla. El usuario es fundador de PYME, no analista de Wall Street.
"""


def _build_prompt(context: str, history: list[dict], question: str) -> str:
    """Ensambla el prompt completo: sistema + contexto + historial + pregunta actual."""
    parts = [SYSTEM_PROMPT]
    parts.append("")
    parts.append("=" * 60)
    parts.append("DATOS DISPONIBLES")
    parts.append("=" * 60)
    parts.append(context)
    parts.append("=" * 60)
    parts.append("")

    if history:
        recent_history = history[-MAX_HISTORY_TURNS:]
        if recent_history:
            parts.append("CONVERSACION RECIENTE:")
            for turn in recent_history:
                parts.append(f"Usuario: {turn['question']}")
                parts.append(f"Asistente: {turn['answer']}")
                parts.append("")

    parts.append("PREGUNTA ACTUAL DEL USUARIO:")
    parts.append(question)
    parts.append("")
    parts.append("Tu respuesta:")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Llamada a Gemini con retry
# ---------------------------------------------------------------------------

def _call_gemini(prompt: str) -> str:
    """Llama a Gemini con retry simple."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY no encontrada en .env")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(MODEL_NAME)

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"Gemini fallo despues de {MAX_RETRIES} intentos: {last_error}")


# ---------------------------------------------------------------------------
# Entry point publico
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    df_categorized: pd.DataFrame,
    history: Optional[list[dict]] = None,
) -> str:
    """
    Responde una pregunta sobre los datos financieros.

    Args:
        question: Pregunta del usuario en lenguaje natural.
        df_categorized: DataFrame con transacciones ya categorizadas.
        history: Lista de turnos previos. Cada turno es un dict con
                 'question' y 'answer'. Default: [].

    Returns:
        Respuesta del asistente como string.
    """
    if not question or not question.strip():
        return "Por favor escribe una pregunta sobre tus datos financieros."

    if df_categorized.empty:
        return "No hay datos cargados todavia. Sube un CSV o Excel de transacciones para empezar."

    history = history or []

    context = _build_context(df_categorized)
    prompt = _build_prompt(context, history, question.strip())

    return _call_gemini(prompt)