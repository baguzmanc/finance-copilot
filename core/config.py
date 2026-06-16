"""
Configuracion central de Finance Copilot.
Resuelve la API key de Gemini desde Streamlit secrets (nube) o .env (local).
"""

from __future__ import annotations

import os

from dotenv import load_dotenv


def get_api_key() -> str:
    """Obtiene la GOOGLE_API_KEY desde Streamlit secrets o desde .env."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        return api_key

    try:
        import streamlit as st
        if "GOOGLE_API_KEY" in st.secrets:
            return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass

    raise RuntimeError(
        "GOOGLE_API_KEY no encontrada. "
        "Configurala en .env (local) o en Streamlit secrets (nube)."
    )