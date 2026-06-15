"""
Test temporal del data loader.

Valida que load_transactions() funcione correctamente con el CSV sintético
que generamos. Este archivo se borra al final del proyecto.

Uso:
    python test_loader.py
"""

from pathlib import Path

import pandas as pd

from core.data_loader import load_transactions


def main():
    sample_path = Path("data/sample_transactions.csv")

    print("=" * 70)
    print("TEST: core.data_loader.load_transactions")
    print("=" * 70)

    # ----- Test 1: carga básica desde CSV -----
    print("\n[1] Cargando data/sample_transactions.csv...")
    df = load_transactions(sample_path)
    print(f"    OK - Filas cargadas: {len(df)}")
    print(f"    OK - Columnas: {list(df.columns)}")

    # ----- Test 2: schema correcto -----
    print("\n[2] Validando schema...")
    expected = {"date", "description", "amount", "month", "type", "abs_amount"}
    actual = set(df.columns)
    assert expected == actual, f"Columnas no coinciden. Esperado: {expected}, actual: {actual}"
    print(f"    OK - Schema correcto: {sorted(actual)}")

    # ----- Test 3: tipos correctos -----
    print("\n[3] Validando tipos de datos...")
    assert pd.api.types.is_datetime64_any_dtype(df["date"]), "date no es datetime"
    assert pd.api.types.is_numeric_dtype(df["amount"]), "amount no es numérico"
    assert pd.api.types.is_numeric_dtype(df["abs_amount"]), "abs_amount no es numérico"
    print("    OK - date es datetime, amount y abs_amount son numéricos")

    # ----- Test 4: type derivado correcto -----
    print("\n[4] Validando columna 'type'...")
    income_rows = df[df["type"] == "income"]
    expense_rows = df[df["type"] == "expense"]
    assert (income_rows["amount"] > 0).all(), "Hay 'income' con amount no positivo"
    assert (expense_rows["amount"] < 0).all(), "Hay 'expense' con amount no negativo"
    print(f"    OK - {len(income_rows)} income (todos positivos)")
    print(f"    OK - {len(expense_rows)} expense (todos negativos)")

    # ----- Test 5: ordenado por fecha -----
    print("\n[5] Validando orden por fecha...")
    assert df["date"].is_monotonic_increasing, "Las fechas no están ordenadas"
    print(f"    OK - Desde {df['date'].min().date()} hasta {df['date'].max().date()}")

    # ----- Test 6: month bien formado -----
    print("\n[6] Validando columna 'month'...")
    unique_months = sorted(df["month"].unique())
    print(f"    OK - Meses únicos: {unique_months}")
    assert all(len(m) == 7 and m[4] == "-" for m in unique_months), "Formato YYYY-MM incorrecto"

    # ----- Test 7: preview -----
    print("\n[7] Preview (primeras 5 filas):")
    print(df.head().to_string())

    print("\n[8] Preview (últimas 5 filas):")
    print(df.tail().to_string())

    # ----- Test 8: anomalías plantadas presentes -----
    print("\n[9] Verificando anomalias plantadas...")
    aws_anomaly = df[(df["description"].str.contains("AWS")) & (df["abs_amount"] >= 1_800_000)]
    transfer_anomaly = df[df["description"].str.contains("proveedor desconocido")]
    uber_anomaly = df[(df["description"].str.contains("Uber Eats")) & (df["abs_amount"] >= 400_000)]
    assert len(aws_anomaly) >= 1, "Anomalía AWS no encontrada"
    assert len(transfer_anomaly) >= 1, "Anomalía transferencia no encontrada"
    assert len(uber_anomaly) >= 1, "Anomalía Uber Eats no encontrada"
    print("    OK - 3 anomalias plantadas presentes en el dataset")

    print("\n" + "=" * 70)
    print("TODOS LOS TESTS PASARON")
    print("=" * 70)


if __name__ == "__main__":
    main()