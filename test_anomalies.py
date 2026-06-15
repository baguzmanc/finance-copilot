"""
Tests de core.anomalies.

Estrategia:
1. Test unitario con dataset controlado (1 outlier obvio en cada detector).
2. Test de integración: validar que las 3 anomalías plantadas en el Día 1
   son detectadas en el dataset real.

Uso:
    python test_anomalies.py
"""

from pathlib import Path

import pandas as pd

from core.data_loader import load_transactions
from core.categorizer import categorize_transactions
from core.anomalies import detect_anomalies


def build_controlled_df() -> pd.DataFrame:
    """
    Dataset controlado:
    - 10 transacciones normales de 'Meals' (entre 20K y 80K)
    - 1 outlier estadístico: Meals de 500K (debería flaggearse por z-score)
    - 1 outlier heurístico: 'Other' de 2M con descripción corta
    Total: 12 transacciones, 2 esperadas como anomalías.
    """
    import random
    random.seed(42)

    rows = []
    # 10 Meals normales
    for i in range(10):
        amount = -random.uniform(20_000, 80_000)
        rows.append({
            "date": pd.Timestamp(2025, 9, i + 1),
            "description": f"Almuerzo equipo {i+1}",
            "amount": amount,
            "month": "2025-09",
            "type": "expense",
            "abs_amount": abs(amount),
            "category": "Meals",
        })

    # 1 outlier estadístico (Meals demasiado caro)
    rows.append({
        "date": pd.Timestamp(2025, 9, 15),
        "description": "Almuerzo evento especial",
        "amount": -500_000,
        "month": "2025-09",
        "type": "expense",
        "abs_amount": 500_000,
        "category": "Meals",
    })

    # 1 outlier heurístico (Other grande, descripción vaga)
    rows.append({
        "date": pd.Timestamp(2025, 9, 20),
        "description": "Pago varios",
        "amount": -2_000_000,
        "month": "2025-09",
        "type": "expense",
        "abs_amount": 2_000_000,
        "category": "Other",
    })

    return pd.DataFrame(rows)


def test_controlled():
    """Validar detectores con dataset de ejemplo conocido."""
    print("=" * 70)
    print("TEST CONTROLADO: 12 transacciones, 2 anomalias esperadas")
    print("=" * 70)

    df = build_controlled_df()
    anomalies = detect_anomalies(df)

    print(f"\nDetectadas {len(anomalies)} anomalias")
    for _, row in anomalies.iterrows():
        print(f"  [{row['anomaly_score'].upper()}] {row['description']}: ${row['abs_amount']:,.0f}")
        print(f"      Tipos: {row['anomaly_types']}")
        print(f"      Z-score: {row['z_score']:.2f}" if pd.notna(row['z_score']) else "      Z-score: N/A")

    # Validaciones
    assert len(anomalies) >= 2, f"Se esperaban al menos 2 anomalias, se detectaron {len(anomalies)}"

    # Validar que el Meals de 500K fue detectado por z-score
    meals_outlier = anomalies[anomalies["description"] == "Almuerzo evento especial"]
    assert len(meals_outlier) == 1, "Meals outlier no detectado"
    assert "statistical" in meals_outlier.iloc[0]["anomaly_types"], \
        "Meals outlier deberia ser detectado por z-score"
    print("\n  OK - Outlier estadistico de Meals detectado")

    # Validar que el Other de 2M fue detectado por heurística
    other_outlier = anomalies[anomalies["description"] == "Pago varios"]
    assert len(other_outlier) == 1, "Other outlier no detectado"
    assert "heuristic" in other_outlier.iloc[0]["anomaly_types"], \
        "Other outlier deberia ser detectado por heuristica"
    print("  OK - Outlier heuristico de 'Other' detectado")


def test_real_dataset():
    """Validar que las 3 anomalias plantadas en el Dia 1 son detectadas."""
    print("\n" + "=" * 70)
    print("TEST DE INTEGRACION: dataset real con anomalias plantadas")
    print("=" * 70)

    df = load_transactions(Path("data/sample_transactions.csv"))
    df_cat = categorize_transactions(df, use_cache=True, verbose=False)
    anomalies = detect_anomalies(df_cat)

    print(f"\nDetectadas {len(anomalies)} anomalias en el dataset real")
    print("\nDetalle de cada anomalia:")
    print("-" * 70)

    for i, row in anomalies.iterrows():
        print(f"\n[{i+1}] {row['anomaly_score'].upper()} - {row['date'].date()}")
        print(f"    {row['description']}")
        print(f"    Monto: ${row['abs_amount']:,.0f} | Categoria: {row['category']}")
        if pd.notna(row['z_score']):
            print(f"    Z-score: {row['z_score']:.2f}")
        print(f"    Explicacion: {row['explanation']}")

    print("\n" + "-" * 70)

    # Validar que las 3 anomalias plantadas estan presentes
    print("\nValidando anomalias plantadas...")

    # Anomalia 1: AWS por -$1,850,000
    aws_anomaly = anomalies[
        anomalies["description"].str.contains("AWS")
        & (anomalies["abs_amount"] >= 1_800_000)
    ]
    assert len(aws_anomaly) >= 1, "Anomalia AWS no detectada"
    print(f"  OK - Anomalia AWS detectada ({aws_anomaly.iloc[0]['anomaly_score']})")

    # Anomalia 2: Transferencia proveedor desconocido por -$3,200,000
    transfer_anomaly = anomalies[
        anomalies["description"].str.contains("proveedor desconocido")
    ]
    assert len(transfer_anomaly) >= 1, "Anomalia transferencia no detectada"
    print(f"  OK - Anomalia transferencia detectada ({transfer_anomaly.iloc[0]['anomaly_score']})")

    # Anomalia 3: Uber Eats por -$485,000
    uber_anomaly = anomalies[
        anomalies["description"].str.contains("Uber Eats")
        & (anomalies["abs_amount"] >= 400_000)
    ]
    assert len(uber_anomaly) >= 1, "Anomalia Uber Eats no detectada"
    print(f"  OK - Anomalia Uber Eats detectada ({uber_anomaly.iloc[0]['anomaly_score']})")

    # Sanity check: no deberian detectarse demasiadas (eso indicaria muchos falsos positivos)
    pct_anomalies = len(anomalies) / len(df_cat) * 100
    print(f"\n  Tasa de anomalias: {pct_anomalies:.2f}% del dataset ({len(anomalies)}/{len(df_cat)})")
    if pct_anomalies > 5:
        print(f"  ADVERTENCIA: tasa alta de anomalias. Considerar subir umbrales.")
    else:
        print(f"  OK - Tasa razonable (<5%)")


if __name__ == "__main__":
    test_controlled()
    test_real_dataset()

    print("\n" + "=" * 70)
    print("TODOS LOS TESTS DE ANOMALIES PASARON")
    print("=" * 70)