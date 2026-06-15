"""
Métricas financieras para Finance Copilot.

Calcula los KPIs que alimentan el dashboard:
- Resumen general (ingresos, gastos, neto, balance, burn rate, runway)
- Top categorías de gasto
- Breakdown mensual por categoría
- Cashflow mensual (ingresos vs gastos vs neto por mes)

Diseño:
- Funciones puras: reciben DataFrame, retornan DataFrame o dict.
- Sin side effects ni dependencias externas. Apto para @st.cache_data.
- Asume que el DataFrame de entrada tiene el schema canónico de data_loader
  más la columna 'category' agregada por categorizer.

Schema esperado del DataFrame de entrada:
    - date         (datetime64)
    - description  (str)
    - amount       (float, signed)
    - month        (str, YYYY-MM)
    - type         (str, 'income' o 'expense')
    - abs_amount   (float)
    - category     (str, una de CATEGORIES)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Categorías que cuentan como ingreso (entran plata).
# Refunds técnicamente son devoluciones pero contablemente entran como ingreso.
INCOME_CATEGORIES = {"Revenue", "Refunds"}

# Para el cálculo de burn rate, cuántos meses hacia atrás considerar.
BURN_RATE_TRAILING_MONTHS = 3


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _last_n_months(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Filtra el DataFrame a los últimos N meses calendario."""
    unique_months = sorted(df["month"].unique())
    if not unique_months:
        return df.iloc[0:0]
    last_months = unique_months[-n:]
    return df[df["month"].isin(last_months)]


def _safe_divide(numerator: float, denominator: float) -> Optional[float]:
    """División que retorna None si el denominador es 0 o NaN."""
    if denominator is None or denominator == 0 or pd.isna(denominator):
        return None
    return numerator / denominator


# ---------------------------------------------------------------------------
# 1. Resumen general (el dict principal que alimenta el dashboard)
# ---------------------------------------------------------------------------

def compute_summary_metrics(
    df: pd.DataFrame,
    initial_balance: float = 0.0,
) -> dict:
    """
    Calcula el resumen de KPIs financieros del dataset.

    Args:
        df: DataFrame ya categorizado (output de categorizer).
        initial_balance: balance inicial de caja (default 0).
                         El balance actual será initial_balance + suma de amounts.

    Returns:
        Dict con todos los KPIs principales. Ver docstring del módulo para schema.
    """
    if df.empty:
        return _empty_summary()

    # Totales del período completo
    total_income = float(df.loc[df["amount"] > 0, "amount"].sum())
    total_expense = float(df.loc[df["amount"] < 0, "amount"].sum())  # negativo
    net_profit = total_income + total_expense  # total_expense ya es negativo
    current_balance = initial_balance + net_profit

    # Rango temporal
    start_date = df["date"].min()
    end_date = df["date"].max()
    months_covered = df["month"].nunique()

    # Promedios mensuales (sobre el período completo)
    monthly_avg_income = total_income / months_covered if months_covered else 0.0
    monthly_avg_expense = abs(total_expense) / months_covered if months_covered else 0.0

    # Burn rate trailing N meses
    recent = _last_n_months(df, BURN_RATE_TRAILING_MONTHS)
    recent_months = recent["month"].nunique() or 1

    recent_expenses = abs(recent.loc[recent["amount"] < 0, "amount"].sum())
    recent_income = recent.loc[recent["amount"] > 0, "amount"].sum()

    monthly_burn_rate = recent_expenses / recent_months
    monthly_recent_income = recent_income / recent_months
    net_monthly_burn = monthly_burn_rate - monthly_recent_income  # positivo si quema, negativo si genera

    # Runway: cuántos meses aguanta el balance actual asumiendo cero ingresos futuros.
    # Si el balance es negativo o el burn es 0, no aplica.
    if current_balance > 0 and monthly_burn_rate > 0:
        runway_months = current_balance / monthly_burn_rate
    else:
        runway_months = None

    # ¿Es rentable? Net positivo en los últimos 3 meses.
    # Envolvemos en bool() para garantizar tipo Python nativo (no numpy.bool_)
    is_profitable = bool(net_monthly_burn < 0)

    return {
        "total_income": total_income,
        "total_expense": total_expense,
        "net_profit": net_profit,
        "current_balance": current_balance,
        "transaction_count": len(df),
        "start_date": start_date,
        "end_date": end_date,
        "months_covered": months_covered,
        "monthly_avg_income": monthly_avg_income,
        "monthly_avg_expense": monthly_avg_expense,
        "monthly_burn_rate": monthly_burn_rate,
        "net_monthly_burn": net_monthly_burn,
        "runway_months": runway_months,
        "is_profitable": is_profitable,
    }


def _empty_summary() -> dict:
    """Summary vacío para edge case de DataFrame sin filas."""
    return {
        "total_income": 0.0,
        "total_expense": 0.0,
        "net_profit": 0.0,
        "current_balance": 0.0,
        "transaction_count": 0,
        "start_date": None,
        "end_date": None,
        "months_covered": 0,
        "monthly_avg_income": 0.0,
        "monthly_avg_expense": 0.0,
        "monthly_burn_rate": 0.0,
        "net_monthly_burn": 0.0,
        "runway_months": None,
        "is_profitable": False,
    }


# ---------------------------------------------------------------------------
# 2. Top categorías de gasto
# ---------------------------------------------------------------------------

def top_expense_categories(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Retorna las top N categorías de gasto, ordenadas por monto total absoluto.

    Excluye categorías de ingreso (Revenue, Refunds) y filtra solo amounts negativos
    por si acaso (defensive).

    Returns:
        DataFrame con columnas: category, total_amount, transaction_count, pct_of_expenses
    """
    if df.empty:
        return pd.DataFrame(columns=["category", "total_amount", "transaction_count", "pct_of_expenses"])

    # Solo gastos (amount negativo), y excluimos categorías de ingreso por si están mal taggeadas
    expenses = df[(df["amount"] < 0) & (~df["category"].isin(INCOME_CATEGORIES))].copy()

    if expenses.empty:
        return pd.DataFrame(columns=["category", "total_amount", "transaction_count", "pct_of_expenses"])

    expenses["abs_amount"] = expenses["amount"].abs()

    grouped = (
        expenses.groupby("category")
        .agg(
            total_amount=("abs_amount", "sum"),
            transaction_count=("amount", "count"),
        )
        .reset_index()
        .sort_values("total_amount", ascending=False)
    )

    total_expense = grouped["total_amount"].sum()
    grouped["pct_of_expenses"] = (grouped["total_amount"] / total_expense * 100).round(2)

    return grouped.head(n).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Cashflow mensual
# ---------------------------------------------------------------------------

def monthly_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ingresos, gastos y neto por mes.

    Returns:
        DataFrame con columnas: month, income, expense (negativo), net.
        Ordenado cronológicamente.
    """
    if df.empty:
        return pd.DataFrame(columns=["month", "income", "expense", "net"])

    # Separar income y expense usando el signo de amount (single source of truth)
    df_calc = df.copy()
    df_calc["income"] = df_calc["amount"].where(df_calc["amount"] > 0, 0)
    df_calc["expense"] = df_calc["amount"].where(df_calc["amount"] < 0, 0)

    monthly = (
        df_calc.groupby("month")
        .agg(income=("income", "sum"), expense=("expense", "sum"))
        .reset_index()
        .sort_values("month")
    )
    monthly["net"] = monthly["income"] + monthly["expense"]

    return monthly.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Breakdown mensual por categoría (pivot)
# ---------------------------------------------------------------------------

def monthly_breakdown_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot table de gastos por categoría y mes.

    Returns:
        DataFrame con filas=mes, columnas=categoría, valores=monto absoluto.
        Útil para gráficos de área apilada o líneas multi-serie.
        Solo incluye categorías de GASTO (no Revenue/Refunds).
    """
    if df.empty:
        return pd.DataFrame()

    # Solo gastos, excluyendo categorías de ingreso
    expenses = df[(df["amount"] < 0) & (~df["category"].isin(INCOME_CATEGORIES))].copy()

    if expenses.empty:
        return pd.DataFrame()

    expenses["abs_amount"] = expenses["amount"].abs()

    pivot = (
        expenses.pivot_table(
            index="month",
            columns="category",
            values="abs_amount",
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )

    return pivot


# ---------------------------------------------------------------------------
# 5. Helpers de presentación (útiles para Streamlit)
# ---------------------------------------------------------------------------

def format_clp(amount: Optional[float]) -> str:
    """Formatea un monto en CLP de forma legible. Maneja None y NaN."""
    if amount is None or pd.isna(amount):
        return "N/A"
    if abs(amount) >= 1_000_000:
        return f"${amount / 1_000_000:,.1f}M CLP"
    if abs(amount) >= 1_000:
        return f"${amount / 1_000:,.0f}K CLP"
    return f"${amount:,.0f} CLP"


def format_months(months: Optional[float]) -> str:
    """Formatea cantidad de meses de runway de forma legible."""
    if months is None or pd.isna(months):
        return "N/A"
    if months > 120:  # más de 10 años, prácticamente infinito
        return "10+ años"
    if months >= 12:
        years = months / 12
        return f"{years:.1f} años"
    return f"{months:.1f} meses"