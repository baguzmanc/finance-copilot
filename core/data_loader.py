"""
Data loader para Finance Copilot.

Responsabilidades:
1. Cargar CSV o Excel (.xlsx) de transacciones bancarias.
2. Detectar automáticamente los nombres de columnas (español/inglés).
3. Normalizar a un schema canónico: date, description, amount.
4. Validar tipos y limpiar datos sucios (montos como strings, fechas mal formateadas).
5. Agregar columnas derivadas que el resto de la app necesita.

Schema de salida garantizado:
    - date         (datetime64)
    - description  (str)
    - amount       (float, signed: positivo=ingreso, negativo=gasto)
    - month        (str, formato YYYY-MM)
    - type         (str, 'income' o 'expense')
    - abs_amount   (float, valor absoluto del monto)
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd


# ---------------------------------------------------------------------------
# Mapeo de nombres de columnas posibles → nombre canónico
# Tolerante a mayúsculas, espacios, acentos y variantes comunes.
# ---------------------------------------------------------------------------

COLUMN_ALIASES = {
    "date": [
        "date", "fecha", "fecha_movimiento", "fecha movimiento",
        "transaction_date", "transaction date", "fecha_transaccion",
        "fecha transaccion", "dia",
    ],
    "description": [
        "description", "descripcion", "desc",
        "detalle", "concepto", "glosa", "memo", "narrative",
        "transaction_description", "movimiento",
    ],
    "amount": [
        "amount", "monto", "importe", "valor", "cantidad",
        "transaction_amount", "amount_clp", "monto_clp",
        "cargo_abono", "debit_credit",
    ],
}


def _normalize_col_name(name: str) -> str:
    """Lowercase + strip + reemplaza acentos comunes para matching tolerante."""
    return (
        str(name)
        .strip()
        .lower()
        .replace("á", "a").replace("é", "e").replace("í", "i")
        .replace("ó", "o").replace("ú", "u").replace("ñ", "n")
    )


def _detect_column_mapping(df_columns: list[str]) -> dict[str, str]:
    """
    Dada la lista de columnas del DataFrame de entrada, retorna un dict
    que mapea {nombre_original: nombre_canonico} para las 3 columnas
    requeridas (date, description, amount).

    Lanza ValueError si alguna columna requerida no se encuentra.
    """
    normalized_to_original = {_normalize_col_name(c): c for c in df_columns}
    mapping = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        found = None
        for alias in aliases:
            if alias in normalized_to_original:
                found = normalized_to_original[alias]
                break
        if found is None:
            raise ValueError(
                f"No se encontró ninguna columna que mapee a '{canonical}'. "
                f"Columnas disponibles: {list(df_columns)}. "
                f"Alias esperados: {aliases}"
            )
        mapping[found] = canonical

    return mapping


def _parse_amount(value) -> float:
    """
    Convierte un monto a float, tolerando formatos sucios típicos de bancos:
    - Strings con $ y separadores: "$1.234.567,89" o "1,234,567.89"
    - Valores entre paréntesis (notación contable de negativos): "(1500)" -> -1500
    - Espacios extras
    """
    if pd.isna(value):
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)

    s = str(value).strip()

    # Notación contable: paréntesis = negativo
    is_negative = False
    if s.startswith("(") and s.endswith(")"):
        is_negative = True
        s = s[1:-1]

    # Eliminar símbolos de moneda y espacios
    s = s.replace("$", "").replace("CLP", "").replace("USD", "").replace(" ", "")

    # Detectar formato decimal: si tiene tanto ',' como '.', el último es decimal
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            # Formato europeo: 1.234.567,89
            s = s.replace(".", "").replace(",", ".")
        else:
            # Formato US: 1,234,567.89
            s = s.replace(",", "")
    elif "," in s:
        # Solo coma: asumimos decimal europeo si hay máximo 2 dígitos después
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) <= 2:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")

    try:
        value = float(s)
    except ValueError:
        return float("nan")

    return -value if is_negative else value


def _read_file(source) -> pd.DataFrame:
    """
    Lee el archivo de entrada. Soporta:
    - Path/str a archivo .csv o .xlsx
    - File-like object (lo que devuelve Streamlit st.file_uploader)
    """
    # Caso 1: file-like de Streamlit (tiene atributo 'name')
    if hasattr(source, "name"):
        filename = source.name.lower()
        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            return pd.read_excel(source)
        return pd.read_csv(source)

    # Caso 2: path
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {path}")

    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Formato no soportado: {suffix}. Use .csv o .xlsx")


def load_transactions(source) -> pd.DataFrame:
    """
    Carga y normaliza un archivo de transacciones.

    Args:
        source: Path a archivo CSV/Excel, o file-like object (Streamlit upload).

    Returns:
        DataFrame con schema canónico: date, description, amount, month, type, abs_amount.

    Raises:
        ValueError: si faltan columnas requeridas o el archivo está vacío.
        FileNotFoundError: si el path no existe.
    """
    df = _read_file(source)

    if df.empty:
        raise ValueError("El archivo está vacío o no tiene filas de datos.")

    # 1. Detectar y renombrar columnas
    mapping = _detect_column_mapping(df.columns.tolist())
    df = df.rename(columns=mapping)

    # 2. Quedarnos solo con las 3 columnas canónicas (descartamos extras)
    df = df[["date", "description", "amount"]].copy()

    # 3. Parsear fechas
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # 4. Limpiar descripciones
    df["description"] = df["description"].astype(str).str.strip()

    # 5. Parsear montos (tolerante a strings sucios)
    df["amount"] = df["amount"].apply(_parse_amount)

    # 6. Filtrar filas inválidas (fecha o monto nulos, descripción vacía)
    before = len(df)
    df = df.dropna(subset=["date", "amount"])
    df = df[df["description"].str.len() > 0]
    dropped = before - len(df)
    if dropped > 0:
        print(f"AVISO: Se descartaron {dropped} filas con datos invalidos.")

    if df.empty:
        raise ValueError("Después de limpiar, no quedan filas válidas.")

    # 7. Columnas derivadas que el resto de la app necesita
    df["month"] = df["date"].dt.strftime("%Y-%m")
    df["type"] = df["amount"].apply(lambda x: "income" if x > 0 else "expense")
    df["abs_amount"] = df["amount"].abs()

    # 8. Ordenar por fecha ascendente y resetear índice
    df = df.sort_values("date").reset_index(drop=True)

    return df