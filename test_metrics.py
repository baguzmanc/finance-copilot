"""
Tests de core.metrics.

Estrategia:
1. Tests unitarios con DataFrames controlados (valores conocidos exactos).
2. Test de integración con el dataset real categorizado (sanity checks).

Uso:
    python test_metrics.py
"""

from pathlib import Path

import pandas as pd

from core.data_loader import load_transactions
from core.categorizer import categorize_transactions
from core.metrics import (
    compute_summary_metrics,
    top_expense_categories,
    monthly_cashflow,
    monthly_breakdown_by_category,
    format_clp,
    format_months,
)


def build_controlled_df() -> pd.DataFrame:
    """
    DataFrame controlado de 6 meses con valores conocidos para tests exactos.

    Cada mes tiene:
    - 1 ingreso de 1,000,000 (Revenue)
    - 1 gasto de 600,000 (varía la categoria)
    Neto mensual: 400,000
    Neto total 6 meses: 2,400,000
    """
    months = ["2025-05", "2025-06", "2025-07", "2025-08", "2025-09", "2025-10"]
    categories = ["Payroll", "Rent", "Software & SaaS", "Marketing", "Cloud Infrastructure", "Meals"]
    rows = []

    for i, m in enumerate(months):
        year, month = int(m[:4]), int(m[5:])
        # Ingreso
        rows.append({
            "date": pd.Timestamp(year, month, 5),
            "description": "Stripe Payout",
            "amount": 1_000_000.0,
            "month": m,
            "type": "income",
            "abs_amount": 1_000_000.0,
            "category": "Revenue",
        })
        # Gasto
        rows.append({
            "date": pd.Timestamp(year, month, 15),
            "description": f"Gasto {categories[i]}",
            "amount": -600_000.0,
            "month": m,
            "type": "expense",
            "abs_amount": 600_000.0,
            "category": categories[i],
        })

    return pd.DataFrame(rows)


def test_summary_controlled():
    """Valida cálculo de summary con valores exactos conocidos."""
    print("=" * 70)
    print("TEST UNITARIO: compute_summary_metrics")
    print("=" * 70)

    df = build_controlled_df()
    s = compute_summary_metrics(df, initial_balance=0)

    # Totales
    assert s["total_income"] == 6_000_000, f"total_income: {s['total_income']}"
    assert s["total_expense"] == -3_600_000, f"total_expense: {s['total_expense']}"
    assert s["net_profit"] == 2_400_000, f"net_profit: {s['net_profit']}"
    assert s["current_balance"] == 2_400_000, f"current_balance: {s['current_balance']}"
    print(f"  OK - Totales correctos (income=6M, expense=-3.6M, net=2.4M)")

    # Conteo y rango
    assert s["transaction_count"] == 12, f"transaction_count: {s['transaction_count']}"
    assert s["months_covered"] == 6, f"months_covered: {s['months_covered']}"
    print(f"  OK - 12 transacciones, 6 meses cubiertos")

    # Burn rate trailing 3 meses
    # Últimos 3 meses tienen 1.8M de gastos / 3 = 600K
    assert s["monthly_burn_rate"] == 600_000, f"burn_rate: {s['monthly_burn_rate']}"
    print(f"  OK - Burn rate trailing 3 meses = 600K")

    # Es rentable (ingresos > gastos en últimos 3 meses)
    assert s["is_profitable"] is True, f"is_profitable: {s['is_profitable']}"
    print(f"  OK - Detectado como rentable")

    # Runway con balance 2.4M / burn 600K = 4 meses
    assert s["runway_months"] == 4.0, f"runway_months: {s['runway_months']}"
    print(f"  OK - Runway = 4 meses (si los ingresos caen a cero)")


def test_initial_balance():
    """El balance inicial debe sumarse al neto del período."""
    print("\n" + "=" * 70)
    print("TEST: initial_balance")
    print("=" * 70)

    df = build_controlled_df()
    s = compute_summary_metrics(df, initial_balance=5_000_000)

    assert s["current_balance"] == 7_400_000, f"current_balance: {s['current_balance']}"
    print(f"  OK - Balance inicial 5M + neto 2.4M = 7.4M actual")


def test_top_categories_controlled():
    """Validar top categorías con dataset conocido."""
    print("\n" + "=" * 70)
    print("TEST: top_expense_categories")
    print("=" * 70)

    df = build_controlled_df()
    top = top_expense_categories(df, n=3)

    # Cada categoría tiene 1 gasto de 600K, así que todas son equivalentes
    assert len(top) == 3, f"Esperado 3 filas, obtuvo {len(top)}"
    assert (top["total_amount"] == 600_000).all(), "Cada categoría debe sumar 600K"
    assert (top["transaction_count"] == 1).all(), "Cada categoría debe tener 1 transacción"
    print(f"  OK - Top 3 categorías retornadas, cada una 600K")

    # No debe incluir Revenue
    assert "Revenue" not in top["category"].values, "Revenue no debe estar en gastos"
    print(f"  OK - Revenue excluido correctamente")


def test_monthly_cashflow_controlled():
    """Cashflow mensual debe tener 6 filas con valores conocidos."""
    print("\n" + "=" * 70)
    print("TEST: monthly_cashflow")
    print("=" * 70)

    df = build_controlled_df()
    cf = monthly_cashflow(df)

    assert len(cf) == 6, f"Esperado 6 meses, obtuvo {len(cf)}"
    assert (cf["income"] == 1_000_000).all(), "Cada mes debe tener income=1M"
    assert (cf["expense"] == -600_000).all(), "Cada mes debe tener expense=-600K"
    assert (cf["net"] == 400_000).all(), "Cada mes debe tener net=400K"
    print(f"  OK - 6 meses con income=1M, expense=-600K, net=400K cada uno")


def test_monthly_breakdown_controlled():
    """El pivot debe tener 6 meses x 6 categorías de gasto."""
    print("\n" + "=" * 70)
    print("TEST: monthly_breakdown_by_category")
    print("=" * 70)

    df = build_controlled_df()
    pivot = monthly_breakdown_by_category(df)

    assert len(pivot) == 6, f"Esperado 6 meses, obtuvo {len(pivot)}"
    assert "Revenue" not in pivot.columns, "Revenue no debe estar en columnas"
    # Solo 6 columnas (una por categoría de gasto)
    assert pivot.shape[1] == 6, f"Esperado 6 categorías, obtuvo {pivot.shape[1]}"
    print(f"  OK - Pivot 6x6 (meses x categorías de gasto)")


def test_format_helpers():
    """Formateadores deben manejar todos los edge cases."""
    print("\n" + "=" * 70)
    print("TEST: formatters")
    print("=" * 70)

    assert format_clp(1_500_000) == "$1.5M CLP"
    assert format_clp(45_000) == "$45K CLP"
    assert format_clp(500) == "$500 CLP"
    assert format_clp(None) == "N/A"
    print(f"  OK - format_clp")

    assert format_months(4.5) == "4.5 meses"
    assert format_months(24) == "2.0 años"
    assert format_months(150) == "10+ años"
    assert format_months(None) == "N/A"
    print(f"  OK - format_months")


def test_integration_with_real_data():
    """Test de integración con el dataset categorizado real."""
    print("\n" + "=" * 70)
    print("TEST DE INTEGRACION: dataset real categorizado")
    print("=" * 70)

    df = load_transactions(Path("data/sample_transactions.csv"))
    # use_cache=True asegura que no llama a Gemini (usa el cache del Día 2)
    df_cat = categorize_transactions(df, use_cache=True, verbose=False)

    s = compute_summary_metrics(df_cat, initial_balance=0)

    print(f"\n  Resumen del dataset real:")
    print(f"    Transacciones:        {s['transaction_count']}")
    print(f"    Período:              {s['start_date'].date()} a {s['end_date'].date()}")
    print(f"    Meses cubiertos:      {s['months_covered']}")
    print(f"    Ingresos totales:     {format_clp(s['total_income'])}")
    print(f"    Gastos totales:       {format_clp(s['total_expense'])}")
    print(f"    Neto del período:     {format_clp(s['net_profit'])}")
    print(f"    Balance actual:       {format_clp(s['current_balance'])}")
    print(f"    Burn rate mensual:    {format_clp(s['monthly_burn_rate'])}")
    print(f"    Net monthly burn:     {format_clp(s['net_monthly_burn'])}")
    print(f"    Rentable:             {s['is_profitable']}")
    print(f"    Runway (cero ingresos): {format_months(s['runway_months'])}")

    # Sanity checks: los números deben ser razonables
    assert s["transaction_count"] == 459, "Se esperaban 459 transacciones"
    assert s["months_covered"] == 6, "Se esperaban 6 meses"
    assert s["total_income"] > 0, "Income debe ser positivo"
    assert s["total_expense"] < 0, "Expense debe ser negativo"
    assert s["is_profitable"] is True, "El dataset sintético debe ser rentable"
    print(f"\n  OK - Sanity checks pasaron")

    # Top categorías
    print(f"\n  Top 5 categorías de gasto:")
    top5 = top_expense_categories(df_cat, n=5)
    for _, row in top5.iterrows():
        print(f"    {row['category']:25s} {format_clp(row['total_amount']):>15s} ({row['pct_of_expenses']:5.1f}%)")

    # Cashflow mensual
    print(f"\n  Cashflow mensual:")
    cf = monthly_cashflow(df_cat)
    for _, row in cf.iterrows():
        marker = "+" if row["net"] >= 0 else "-"
        print(f"    {row['month']}  income={format_clp(row['income']):>10s}  expense={format_clp(row['expense']):>12s}  net={marker}{format_clp(abs(row['net']))}")


if __name__ == "__main__":
    test_summary_controlled()
    test_initial_balance()
    test_top_categories_controlled()
    test_monthly_cashflow_controlled()
    test_monthly_breakdown_controlled()
    test_format_helpers()
    test_integration_with_real_data()

    print("\n" + "=" * 70)
    print("TODOS LOS TESTS DE METRICS PASARON")
    print("=" * 70)