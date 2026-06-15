"""
Generador de transacciones bancarias sintéticas para Finance Copilot.

Simula 6 meses de movimientos de una PYME tecnológica (tipo agencia o SaaS chico):
- Revenue recurrente (Stripe, Mercado Pago, transferencias de clientes)
- Gastos operativos típicos (AWS, Vercel, SaaS, nómina, arriendo, etc.)
- 3 anomalías plantadas intencionalmente para validar el detector

Output: data/sample_transactions.csv

Uso:
    python scripts/generate_sample_data.py
"""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

from faker import Faker

# Semilla fija para reproducibilidad. Mismo dataset siempre.
SEED = 42
random.seed(SEED)
fake = Faker("es_CL")
Faker.seed(SEED)

# ---------------------------------------------------------------------------
# Configuración del dataset
# ---------------------------------------------------------------------------

# Rango temporal: 6 meses hacia atrás desde una fecha fija
END_DATE = datetime(2025, 10, 31)
START_DATE = END_DATE - timedelta(days=180)

OUTPUT_PATH = Path(__file__).parent.parent / "data" / "sample_transactions.csv"


# ---------------------------------------------------------------------------
# Patrones de transacciones
# ---------------------------------------------------------------------------

INCOME_PATTERNS = [
    ("Stripe Payout - Customer Subscription", 800_000, 2_500_000, 4),
    ("Mercado Pago - Cliente {company}", 250_000, 1_200_000, 6),
    ("Transferencia recibida - {company} SpA", 500_000, 3_000_000, 3),
    ("Pago factura {invoice} - {company}", 400_000, 1_800_000, 5),
]

EXPENSE_PATTERNS = [
    # Nómina
    ("Remuneración mensual - {name}", 1_200_000, 2_800_000, 4),
    # Arriendo
    ("Arriendo oficina Las Condes", 850_000, 850_000, 1),
    # SaaS y cloud
    ("AWS - Cargo mensual cuenta {account}", 180_000, 420_000, 1),
    ("Vercel Pro - Hosting", 19_000, 19_000, 1),
    ("Google Workspace - Suscripción", 45_000, 45_000, 1),
    ("Notion Team - Plan anual prorrateado", 28_000, 28_000, 1),
    ("Slack - Plan Pro", 32_000, 32_000, 1),
    ("GitHub Team - Suscripción", 24_000, 24_000, 1),
    ("Figma - Plan Professional", 35_000, 35_000, 1),
    ("OpenAI API - Consumo mensual", 80_000, 250_000, 1),
    # Marketing
    ("Google Ads - Campaña {campaign}", 120_000, 480_000, 2),
    ("Meta Ads - Facebook/Instagram", 90_000, 380_000, 2),
    ("LinkedIn Ads - Lead generation", 150_000, 320_000, 1),
    # Servicios profesionales
    ("Honorarios contador - {company} Auditores", 380_000, 450_000, 1),
    ("Servicios legales - Estudio {company}", 280_000, 850_000, 1),
    # Utilities
    ("Enel - Cuenta de luz oficina", 65_000, 120_000, 1),
    ("Aguas Andinas - Cuenta de agua", 18_000, 32_000, 1),
    ("Movistar - Internet fibra empresarial", 55_000, 55_000, 1),
    # Comidas
    ("Uber Eats - Almuerzo equipo", 25_000, 85_000, 6),
    ("Restaurante {company} - Reunión cliente", 45_000, 180_000, 3),
    ("Café Altura - Coffee meeting", 8_000, 24_000, 4),
    # Transporte
    ("Uber - Traslado reunión", 4_500, 18_000, 8),
    ("Cabify - Traslado aeropuerto", 12_000, 35_000, 2),
    ("Copec - Combustible", 35_000, 65_000, 2),
    # Office supplies
    ("PC Factory - Compra insumos oficina", 28_000, 180_000, 1),
    # Travel
    ("LATAM Airlines - Vuelo Santiago-{city}", 180_000, 480_000, 1),
    ("Booking.com - Hotel viaje negocios", 120_000, 380_000, 1),
    # Bank fees
    ("Comisión mantención cuenta corriente", 12_500, 12_500, 1),
    ("Comisión transferencia internacional", 8_500, 25_000, 2),
    # Taxes
    ("F29 - Pago IVA mensual SII", 450_000, 1_200_000, 1),
    ("PPM - Pago provisional mensual", 180_000, 380_000, 1),
    # Refunds (positivo, devolución)
    ("Reembolso cliente - {company}", 80_000, 350_000, 1),
    # Loan
    ("Cuota crédito BancoEstado - Capital de trabajo", 380_000, 380_000, 1),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CITIES = ["Lima", "Buenos Aires", "Bogotá", "Ciudad de México", "Madrid"]
CAMPAIGNS = ["Q3 Brand", "Lead Gen LATAM", "Retargeting", "Black Friday"]
ACCOUNTS = ["prod-main", "staging-eu", "data-pipeline"]


def fill_template(template: str) -> str:
    """Reemplaza placeholders del template con datos sintéticos."""
    replacements = {
        "{company}": fake.company().split()[0],
        "{name}": fake.name(),
        "{invoice}": f"F-{random.randint(1000, 9999)}",
        "{account}": random.choice(ACCOUNTS),
        "{campaign}": random.choice(CAMPAIGNS),
        "{city}": random.choice(CITIES),
    }
    for placeholder, value in replacements.items():
        template = template.replace(placeholder, value)
    return template


def random_date_in_month(year: int, month: int) -> datetime:
    """Genera una fecha aleatoria dentro de un mes específico."""
    if month == 12:
        next_month = datetime(year + 1, 1, 1)
    else:
        next_month = datetime(year, month + 1, 1)
    first_day = datetime(year, month, 1)
    delta_days = (next_month - first_day).days - 1
    return first_day + timedelta(
        days=random.randint(0, delta_days),
        hours=random.randint(8, 20),
        minutes=random.randint(0, 59),
    )


# ---------------------------------------------------------------------------
# Generación principal
# ---------------------------------------------------------------------------

def generate_transactions() -> list[dict]:
    """Genera la lista completa de transacciones de los 6 meses."""
    transactions = []

    current = START_DATE.replace(day=1)
    while current <= END_DATE:
        year, month = current.year, current.month

        # Ingresos del mes
        for template, min_amt, max_amt, count in INCOME_PATTERNS:
            for _ in range(count):
                transactions.append({
                    "date": random_date_in_month(year, month),
                    "description": fill_template(template),
                    "amount": round(random.uniform(min_amt, max_amt), 0),
                })

        # Gastos del mes
        for template, min_amt, max_amt, count in EXPENSE_PATTERNS:
            for _ in range(count):
                amount = round(random.uniform(min_amt, max_amt), 0)
                if "Reembolso" in template:
                    transactions.append({
                        "date": random_date_in_month(year, month),
                        "description": fill_template(template),
                        "amount": amount,
                    })
                else:
                    transactions.append({
                        "date": random_date_in_month(year, month),
                        "description": fill_template(template),
                        "amount": -amount,
                    })

        # Avanzar al siguiente mes
        if month == 12:
            current = datetime(year + 1, 1, 1)
        else:
            current = datetime(year, month + 1, 1)

    # Anomalías plantadas
    anomalies = [
        {
            "date": datetime(2025, 8, 14, 11, 30),
            "description": "AWS - Cargo mensual cuenta prod-main",
            "amount": -1_850_000,  # 5x lo normal: fuga de costos cloud
        },
        {
            "date": datetime(2025, 9, 22, 15, 45),
            "description": "Transferencia saliente - Pago proveedor desconocido",
            "amount": -3_200_000,  # gasto grande con descripción vaga
        },
        {
            "date": datetime(2025, 10, 5, 9, 15),
            "description": "Uber Eats - Almuerzo equipo",
            "amount": -485_000,  # outlier en comidas
        },
    ]
    transactions.extend(anomalies)

    transactions.sort(key=lambda x: x["date"])
    return transactions


def write_csv(transactions: list[dict], output_path: Path) -> None:
    """Escribe las transacciones a un CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "description", "amount"])
        writer.writeheader()
        for tx in transactions:
            writer.writerow({
                "date": tx["date"].strftime("%Y-%m-%d %H:%M:%S"),
                "description": tx["description"],
                "amount": tx["amount"],
            })


def main():
    transactions = generate_transactions()
    write_csv(transactions, OUTPUT_PATH)
    print(f"OK - Generadas {len(transactions)} transacciones")
    print(f"OK - Archivo escrito en: {OUTPUT_PATH}")
    print(f"OK - Rango de fechas: {transactions[0]['date'].date()} a {transactions[-1]['date'].date()}")
    total_income = sum(t["amount"] for t in transactions if t["amount"] > 0)
    total_expense = sum(t["amount"] for t in transactions if t["amount"] < 0)
    print(f"OK - Ingresos totales: ${total_income:,.0f} CLP")
    print(f"OK - Gastos totales: ${total_expense:,.0f} CLP")
    print(f"OK - Neto: ${total_income + total_expense:,.0f} CLP")


if __name__ == "__main__":
    main()