"""
Test del CFO chat.

Uso:
    python test_chat.py
"""

from pathlib import Path

import pandas as pd

from core.data_loader import load_transactions
from core.categorizer import categorize_transactions
from core.chat import answer_question, _build_context


def test_context_building():
    """El contexto generado debe incluir las secciones clave."""
    print("=" * 70)
    print("TEST: construccion de contexto")
    print("=" * 70)

    df = load_transactions(Path("data/sample_transactions.csv"))
    df_cat = categorize_transactions(df, use_cache=True, verbose=False)
    context = _build_context(df_cat)

    assert "RESUMEN FINANCIERO" in context, "Falta seccion de resumen"
    assert "KPIs principales" in context, "Falta seccion de KPIs"
    assert "Top 5 categorias de gasto" in context, "Falta top categorias"
    assert "Cashflow mensual" in context, "Falta cashflow"
    assert "Anomalias detectadas" in context, "Falta anomalias"
    assert "Payroll" in context, "Top categorias deberia incluir Payroll"

    print(f"  OK - Contexto generado ({len(context)} caracteres, ~{len(context)//4} tokens)")
    print(f"  OK - Todas las secciones presentes")


def test_questions():
    """Preguntas representativas con validaciones sanas."""
    print("\n" + "=" * 70)
    print("TEST: preguntas representativas")
    print("=" * 70)

    df = load_transactions(Path("data/sample_transactions.csv"))
    df_cat = categorize_transactions(df, use_cache=True, verbose=False)

    questions_and_checks = [
        {
            "question": "¿Cuál es mi categoría de gasto más grande?",
            "must_contain_any": ["Payroll", "payroll"],
            "description": "debe mencionar Payroll (49.8% del gasto)",
        },
        {
            "question": "¿Tengo transacciones anómalas que debería revisar?",
            "must_contain_any": ["AWS", "Uber Eats", "proveedor desconocido", "anomalía", "anomalia", "atípica", "atipica"],
            "description": "debe mencionar alguna anomalia detectada",
        },
        {
            "question": "¿Mi PYME es rentable? ¿Cuánto neto generé en el período?",
            "must_contain_any": ["rentable", "36", "neto", "ingresos"],
            "description": "debe afirmar rentabilidad y mencionar el neto (~36M)",
        },
        {
            "question": "Si mañana cayeran mis ingresos a cero, ¿cuánto tiempo aguantaría con el balance actual?",
            "must_contain_any": ["meses", "runway", "balance", "2.1", "2"],
            "description": "debe responder sobre runway (~2.1 meses)",
        },
    ]

    for i, item in enumerate(questions_and_checks, 1):
        print(f"\n[{i}] Pregunta: {item['question']}")
        print(f"    Validacion: {item['description']}")

        response = answer_question(item["question"], df_cat, history=[])

        print(f"    Respuesta:")
        for line in response.split("\n"):
            print(f"      {line}")

        matched = any(
            term.lower() in response.lower()
            for term in item["must_contain_any"]
        )
        assert matched, (
            f"La respuesta no contiene ninguna de: {item['must_contain_any']}"
        )
        print(f"    OK - Validacion paso")


def test_history():
    """Validar que el historial multi-turno funciona."""
    print("\n" + "=" * 70)
    print("TEST: conversacion multi-turno")
    print("=" * 70)

    df = load_transactions(Path("data/sample_transactions.csv"))
    df_cat = categorize_transactions(df, use_cache=True, verbose=False)

    history = []

    q1 = "¿Cuál es mi gasto más grande?"
    print(f"\nTurno 1: {q1}")
    a1 = answer_question(q1, df_cat, history=history)
    print(f"  Respuesta: {a1[:150]}...")
    history.append({"question": q1, "answer": a1})

    q2 = "¿Y cómo se compara con marketing?"
    print(f"\nTurno 2: {q2}")
    a2 = answer_question(q2, df_cat, history=history)
    print(f"  Respuesta: {a2[:200]}...")

    assert "marketing" in a2.lower(), "Respuesta debe referirse a marketing"
    print(f"\n  OK - El modelo respondio coherentemente al follow-up")


def test_empty_dataframe():
    """Debe responder gracefully con DataFrame vacio."""
    print("\n" + "=" * 70)
    print("TEST: edge case (DataFrame vacio)")
    print("=" * 70)

    empty_df = pd.DataFrame(columns=["date", "description", "amount", "month", "type", "abs_amount", "category"])

    response = answer_question("¿Cuál es mi gasto más grande?", empty_df)
    print(f"  Respuesta: {response}")

    assert "no hay datos" in response.lower() or "sube un csv" in response.lower(), \
        "Debe pedir cargar datos cuando el DF esta vacio"
    print(f"  OK - Mensaje apropiado para DataFrame vacio")


if __name__ == "__main__":
    test_context_building()
    test_questions()
    test_history()
    test_empty_dataframe()

    print("\n" + "=" * 70)
    print("TODOS LOS TESTS DE CHAT PASARON")
    print("=" * 70)