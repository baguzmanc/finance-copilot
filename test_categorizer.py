"""
Test del categorizador.

Uso:
    python test_categorizer.py             # Solo smoke test (rápido)
    python test_categorizer.py --full      # Smoke + dataset completo
"""

import sys
from pathlib import Path

import pandas as pd

from core.categorizer import categorize_transactions, CATEGORIES
from core.data_loader import load_transactions


def smoke_test():
    """Test rápido con pocas transacciones para validar conectividad."""
    print("=" * 70)
    print("SMOKE TEST: 5 transacciones de ejemplo")
    print("=" * 70)

    df = pd.DataFrame([
        {"date": pd.Timestamp("2025-09-01"), "description": "Stripe Payout - Customer Subscription", "amount": 1_200_000},
        {"date": pd.Timestamp("2025-09-02"), "description": "AWS - Cargo mensual cuenta prod-main", "amount": -350_000},
        {"date": pd.Timestamp("2025-09-03"), "description": "Remuneración mensual - Juan Pérez", "amount": -2_100_000},
        {"date": pd.Timestamp("2025-09-04"), "description": "Uber Eats - Almuerzo equipo", "amount": -45_000},
        {"date": pd.Timestamp("2025-09-05"), "description": "F29 - Pago IVA mensual SII", "amount": -680_000},
    ])

    df_out = categorize_transactions(df, use_cache=False)

    print("\nResultados:")
    print(df_out[["description", "amount", "category"]].to_string())

    print("\nValidando categorias...")
    assert "category" in df_out.columns, "Falta columna 'category'"
    assert df_out["category"].notna().all(), "Hay categorias NaN"
    assert df_out["category"].isin(CATEGORIES).all(), "Hay categorias fuera del vocabulario"

    stripe_cat = df_out.iloc[0]["category"]
    aws_cat = df_out.iloc[1]["category"]
    payroll_cat = df_out.iloc[2]["category"]
    tax_cat = df_out.iloc[4]["category"]

    assert stripe_cat == "Revenue", f"Stripe deberia ser Revenue, fue: {stripe_cat}"
    assert aws_cat == "Cloud Infrastructure", f"AWS deberia ser Cloud Infrastructure, fue: {aws_cat}"
    assert payroll_cat == "Payroll", f"Remuneracion deberia ser Payroll, fue: {payroll_cat}"
    assert tax_cat == "Taxes", f"SII deberia ser Taxes, fue: {tax_cat}"

    print("OK - Smoke test paso. Gemini categoriza correctamente.")


def full_test():
    """Test completo con el dataset entero."""
    print("\n" + "=" * 70)
    print("TEST COMPLETO: dataset entero")
    print("=" * 70)

    df = load_transactions(Path("data/sample_transactions.csv"))
    print(f"Cargadas {len(df)} transacciones del CSV sintetico")

    df_out = categorize_transactions(df, use_cache=True)

    print("\nValidando...")
    assert len(df_out) == len(df), "Se perdieron filas"
    assert df_out["category"].notna().all(), "Hay categorias NaN"
    assert df_out["category"].isin(CATEGORIES).all(), "Categorias fuera del vocabulario"

    print("\nDistribucion de categorias:")
    counts = df_out["category"].value_counts()
    print(counts.to_string())

    print("\nSanity checks...")
    total = len(df_out)
    revenue_pct = (df_out["category"] == "Revenue").sum() / total * 100
    payroll_pct = (df_out["category"] == "Payroll").sum() / total * 100
    other_pct = (df_out["category"] == "Other").sum() / total * 100

    print(f"  Revenue: {revenue_pct:.1f}% (esperado: ~15-25%)")
    print(f"  Payroll: {payroll_pct:.1f}% (esperado: ~3-8%)")
    print(f"  Other:   {other_pct:.1f}% (esperado: < 10%, idealmente < 5%)")

    if other_pct > 15:
        print(f"  ADVERTENCIA: 'Other' demasiado alto ({other_pct:.1f}%). Revisar prompt.")
    else:
        print(f"  OK - 'Other' bajo, prompt funcionando bien.")

    print("\n" + "=" * 70)
    print("TODOS LOS TESTS PASARON")
    print("=" * 70)


if __name__ == "__main__":
    smoke_test()

    if "--full" in sys.argv:
        full_test()
    else:
        print("\nPara correr el test completo (procesa 459 transacciones):")
        print("    python test_categorizer.py --full")