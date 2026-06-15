"""
Detección de anomalías para Finance Copilot.

Implementa dos detectores complementarios:

1. STATISTICAL: z-score por categoría.
   Detecta transacciones cuyo monto se aleja >2.5 desviaciones del promedio
   de SU categoría. Captura outliers de magnitud comparados a su grupo.

2. HEURISTIC: gastos grandes con baja información.
   Detecta transacciones con monto en el top 5% del dataset Y que caen en
   categoría 'Other' o tienen descripciones muy cortas/genéricas.
   Captura transacciones grandes sin explicación clara.

Cada anomalía recibe un score (high/medium/low) y una explicación en lenguaje
natural generada con templates Python (sin llamar a Gemini, para no quemar cuota).

Schema esperado del DataFrame de entrada: igual que metrics.py
(date, description, amount, month, type, abs_amount, category).

Schema del DataFrame de salida:
    - Todas las columnas del input
    - anomaly_score: 'high' | 'medium' | 'low'
    - anomaly_types: lista de detectores que la flaggearon
    - z_score: float (None si no aplica)
    - explanation: str con explicación legible
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

# Umbral de z-score para considerar una transacción como outlier estadístico.
# 2.5 = aprox top 1% de transacciones más raras de cada categoría.
Z_SCORE_THRESHOLD = 2.5

# Mínimo de transacciones que una categoría debe tener para que el z-score
# sea estadísticamente significativo. Con menos, la varianza es ruido.
MIN_CATEGORY_SIZE = 5

# Percentil de monto para considerar una transacción "grande" en el detector heurístico.
LARGE_AMOUNT_PERCENTILE = 95

# Si la descripción tiene menos de N palabras, se considera "vaga".
SHORT_DESCRIPTION_WORDS = 4

# Categorías que naturalmente capturan transacciones sin clasificar.
# Si una transacción grande cae acá, vale la pena flaggearla.
SUSPICIOUS_CATEGORIES = {"Other"}


# ---------------------------------------------------------------------------
# Detector 1: z-score por categoría
# ---------------------------------------------------------------------------

def _detect_statistical_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula z-score de cada transacción dentro de su categoría.

    Returns:
        DataFrame con columnas adicionales 'z_score' y 'is_stat_outlier'.
        z_score es NaN para transacciones en categorías con < MIN_CATEGORY_SIZE filas.
    """
    df = df.copy()
    df["z_score"] = np.nan

    # Por cada categoría con suficientes transacciones, calcular z-score
    for category, group in df.groupby("category"):
        if len(group) < MIN_CATEGORY_SIZE:
            continue

        mean = group["abs_amount"].mean()
        std = group["abs_amount"].std()

        # Si std=0, todas las transacciones tienen el mismo monto: no hay outliers
        if std == 0 or pd.isna(std):
            continue

        z_scores = (group["abs_amount"] - mean) / std
        df.loc[group.index, "z_score"] = z_scores

    df["is_stat_outlier"] = df["z_score"].abs() > Z_SCORE_THRESHOLD
    df["is_stat_outlier"] = df["is_stat_outlier"].fillna(False)

    return df


# ---------------------------------------------------------------------------
# Detector 2: heurístico (gastos grandes con baja info)
# ---------------------------------------------------------------------------

def _detect_heuristic_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detecta gastos grandes con descripciones vagas o categoría 'Other'.

    Returns:
        DataFrame con columna 'is_heuristic_outlier'.
    """
    df = df.copy()

    # Threshold de "monto grande": percentil 95 de transacciones de GASTO
    expenses = df[df["amount"] < 0]
    if expenses.empty:
        df["is_heuristic_outlier"] = False
        return df

    threshold = expenses["abs_amount"].quantile(LARGE_AMOUNT_PERCENTILE / 100)

    # Contar palabras en cada descripción
    word_counts = df["description"].str.split().str.len()

    # Reglas combinadas:
    # - Es un gasto (amount < 0)
    # - Monto absoluto en el top 5% de gastos
    # - Y (categoría es sospechosa O descripción muy corta)
    df["is_heuristic_outlier"] = (
        (df["amount"] < 0)
        & (df["abs_amount"] >= threshold)
        & (
            df["category"].isin(SUSPICIOUS_CATEGORIES)
            | (word_counts < SHORT_DESCRIPTION_WORDS)
        )
    )

    return df


# ---------------------------------------------------------------------------
# Score combinado y explainer
# ---------------------------------------------------------------------------

def _compute_anomaly_score(row: pd.Series) -> str:
    """
    Combina los dos detectores en un score final.

    high:   detectado por ambos detectores
    medium: detectado por z-score con |z| > 3.5 (muy extremo)
    medium: detectado solo por heurístico
    low:    detectado solo por z-score moderado
    """
    if row["is_stat_outlier"] and row["is_heuristic_outlier"]:
        return "high"
    if row["is_heuristic_outlier"]:
        return "medium"
    if row["is_stat_outlier"]:
        if pd.notna(row["z_score"]) and abs(row["z_score"]) > 3.5:
            return "medium"
        return "low"
    return "none"


def _anomaly_types(row: pd.Series) -> list[str]:
    """Lista los detectores que flaggearon esta transacción."""
    types = []
    if row["is_stat_outlier"]:
        types.append("statistical")
    if row["is_heuristic_outlier"]:
        types.append("heuristic")
    return types


def _build_explanation(row: pd.Series, category_stats: dict) -> str:
    """
    Genera una explicación en lenguaje natural para una anomalía.

    category_stats: dict {category: {'mean': X, 'min': Y, 'max': Z, 'count': N}}
    """
    parts = []
    category = row["category"]
    abs_amount = row["abs_amount"]

    # Parte 1: comparación estadística (si aplica)
    if row["is_stat_outlier"] and category in category_stats:
        stats = category_stats[category]
        mean = stats["mean"]
        ratio = abs_amount / mean if mean > 0 else float("inf")

        if ratio > 1:
            parts.append(
                f"Este gasto de ${abs_amount:,.0f} en {category} es "
                f"{ratio:.1f}x el promedio de la categoría (${mean:,.0f})."
            )
        else:
            parts.append(
                f"Este gasto de ${abs_amount:,.0f} en {category} está muy por debajo "
                f"del promedio típico (${mean:,.0f})."
            )

        parts.append(
            f"Las transacciones típicas de esta categoría están entre "
            f"${stats['min']:,.0f} y ${stats['max']:,.0f}."
        )

    # Parte 2: análisis heurístico (si aplica)
    if row["is_heuristic_outlier"]:
        if category in SUSPICIOUS_CATEGORIES:
            parts.append(
                f"Además, esta transacción no pudo clasificarse en ninguna categoría "
                f"específica (quedó en '{category}'), lo cual es inusual para un monto "
                f"de esta magnitud."
            )
        else:
            word_count = len(row["description"].split())
            parts.append(
                f"Además, la descripción es muy genérica ({word_count} palabras), "
                f"poco común para un gasto de esta magnitud."
            )

    # Fallback si por alguna razón ninguna parte se generó
    if not parts:
        parts.append(
            f"Esta transacción de ${abs_amount:,.0f} fue marcada como atípica."
        )

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Entry point público
# ---------------------------------------------------------------------------

def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detecta anomalías en un DataFrame de transacciones categorizadas.

    Args:
        df: DataFrame con schema canónico + columna 'category'.

    Returns:
        DataFrame solo con las transacciones flaggeadas, con columnas adicionales:
        - anomaly_score: 'high' | 'medium' | 'low'
        - anomaly_types: lista de detectores
        - z_score: float o NaN
        - explanation: str
        Ordenado por severidad (high → medium → low) y luego por monto absoluto.
    """
    if df.empty:
        return df.iloc[0:0].copy()

    # Correr los dos detectores
    df = _detect_statistical_outliers(df)
    df = _detect_heuristic_outliers(df)

    # Combinar scores
    df["anomaly_score"] = df.apply(_compute_anomaly_score, axis=1)
    df["anomaly_types"] = df.apply(_anomaly_types, axis=1)

    # Filtrar solo las anómalas
    anomalies = df[df["anomaly_score"] != "none"].copy()

    if anomalies.empty:
        return anomalies

    # Calcular stats por categoría para los explainers
    category_stats = {}
    for category, group in df.groupby("category"):
        if len(group) >= MIN_CATEGORY_SIZE:
            category_stats[category] = {
                "mean": float(group["abs_amount"].mean()),
                "min": float(group["abs_amount"].min()),
                "max": float(group["abs_amount"].max()),
                "count": int(len(group)),
            }

    # Generar explicaciones
    anomalies["explanation"] = anomalies.apply(
        lambda row: _build_explanation(row, category_stats), axis=1
    )

    # Ordenar por severidad y luego por monto
    severity_order = {"high": 0, "medium": 1, "low": 2}
    anomalies["_sort_key"] = anomalies["anomaly_score"].map(severity_order)
    anomalies = anomalies.sort_values(
        ["_sort_key", "abs_amount"], ascending=[True, False]
    ).drop(columns=["_sort_key"])

    # Limpiar columnas internas que no son parte del schema público
    anomalies = anomalies.drop(columns=["is_stat_outlier", "is_heuristic_outlier"])

    return anomalies.reset_index(drop=True)