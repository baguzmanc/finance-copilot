"""
Finance Copilot - Streamlit app principal.

Pipeline:
    CSV/Excel -> data_loader -> categorizer (Gemini) -> metrics + anomalies -> UI

5 tabs:
    Overview, Categories, Anomalies, Ask your CFO, Transactions

Ejecutar:
    streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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
from core.anomalies import detect_anomalies
from core.chat import answer_question


# ---------------------------------------------------------------------------
# Configuracion de pagina
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Finance Copilot",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta de colores coherente para toda la app
COLOR_SEQUENCE = px.colors.qualitative.Set2
SAMPLE_PATH = Path("data/sample_transactions.csv")


# ---------------------------------------------------------------------------
# Carga + categorizacion cacheada
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_and_categorize(source_id: str, _source) -> pd.DataFrame:
    """
    Carga y categoriza un dataset. Cacheado para no re-categorizar en cada
    interaccion (protege la cuota de Gemini).

    Args:
        source_id: identificador unico del dataset (nombre de archivo o 'sample').
                   Streamlit usa esto como clave de cache.
        _source: el archivo o path (prefijo _ para que Streamlit no lo hashee).
    """
    df = load_transactions(_source)
    df = categorize_transactions(df, use_cache=True, verbose=False)
    return df


@st.cache_data(show_spinner=False)
def compute_all_metrics(df: pd.DataFrame, initial_balance: float) -> dict:
    """Calcula todas las metricas. Cacheado por (df, initial_balance)."""
    return {
        "summary": compute_summary_metrics(df, initial_balance=initial_balance),
        "top_cats": top_expense_categories(df, n=10),
        "cashflow": monthly_cashflow(df),
        "breakdown": monthly_breakdown_by_category(df),
        "anomalies": detect_anomalies(df),
    }


# ---------------------------------------------------------------------------
# Sidebar: fuente de datos y configuracion
# ---------------------------------------------------------------------------

def render_sidebar():
    """Renderiza el sidebar y retorna (source_id, source, initial_balance)."""
    st.sidebar.title("💰 Finance Copilot")
    st.sidebar.caption("Análisis financiero con IA para PYMEs")
    st.sidebar.divider()

    st.sidebar.subheader("1. Fuente de datos")

    uploaded = st.sidebar.file_uploader(
        "Sube tu CSV o Excel de transacciones",
        type=["csv", "xlsx", "xls"],
        help="Columnas esperadas: fecha, descripción, monto (acepta varios nombres y formatos).",
    )

    use_sample = st.sidebar.checkbox(
        "Usar datos de ejemplo",
        value=(uploaded is None),
        help="Dataset sintético de una PYME tecnológica chilena (6 meses).",
    )

    st.sidebar.divider()
    st.sidebar.subheader("2. Configuración")

    initial_balance = st.sidebar.number_input(
        "Balance inicial de caja (CLP)",
        min_value=0,
        value=0,
        step=1_000_000,
        help="Saldo de caja al inicio del período. Afecta el cálculo de balance actual y runway.",
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Construido con Python, Streamlit y Google Gemini. "
        "Categorización, KPIs y detección de anomalías 100% automáticos."
    )

    # Resolver fuente
    if uploaded is not None and not use_sample:
        return uploaded.name, uploaded, float(initial_balance)
    return "sample", SAMPLE_PATH, float(initial_balance)


# ---------------------------------------------------------------------------
# Tab 1: Overview
# ---------------------------------------------------------------------------

def render_overview(metrics: dict):
    summary = metrics["summary"]
    cashflow = metrics["cashflow"]

    st.subheader("Resumen financiero")

    # KPI cards en 4 columnas
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ingresos totales", format_clp(summary["total_income"]))
    col2.metric("Gastos totales", format_clp(abs(summary["total_expense"])))
    col3.metric(
        "Neto del período",
        format_clp(summary["net_profit"]),
        delta="Rentable" if summary["is_profitable"] else "En pérdida",
    )
    col4.metric("Balance actual", format_clp(summary["current_balance"]))

    # Segunda fila de KPIs
    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Burn rate mensual", format_clp(summary["monthly_burn_rate"]))
    col6.metric(
        "Net burn mensual",
        format_clp(summary["net_monthly_burn"]),
        help="Negativo significa que la empresa genera caja neta cada mes.",
    )
    col7.metric(
        "Runway (si ingresos = 0)",
        format_months(summary["runway_months"]),
        help="Meses que aguanta el balance actual sin ingresos futuros.",
    )
    col8.metric("Transacciones", f"{summary['transaction_count']:,}")

    st.divider()

    # Grafico de cashflow mensual
    st.subheader("Flujo de caja mensual")
    if not cashflow.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=cashflow["month"], y=cashflow["income"],
            name="Ingresos", marker_color="#66c2a5",
        ))
        fig.add_trace(go.Bar(
            x=cashflow["month"], y=cashflow["expense"].abs() * -1,
            name="Gastos", marker_color="#fc8d62",
        ))
        fig.add_trace(go.Scatter(
            x=cashflow["month"], y=cashflow["net"],
            name="Neto", mode="lines+markers",
            line=dict(color="#8da0cb", width=3),
        ))
        fig.update_layout(
            barmode="relative",
            height=420,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 2: Categories
# ---------------------------------------------------------------------------

def render_categories(metrics: dict):
    top_cats = metrics["top_cats"]
    breakdown = metrics["breakdown"]

    st.subheader("Distribución de gastos por categoría")

    if top_cats.empty:
        st.info("No hay gastos para mostrar.")
        return

    col_left, col_right = st.columns([1, 1])

    # Donut de categorias
    with col_left:
        fig_donut = px.pie(
            top_cats, names="category", values="total_amount",
            hole=0.5, color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(height=420, showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig_donut, use_container_width=True)

    # Tabla de categorias
    with col_right:
        display = top_cats.copy()
        display["Monto"] = display["total_amount"].apply(format_clp)
        display["% del gasto"] = display["pct_of_expenses"].apply(lambda x: f"{x:.1f}%")
        display = display.rename(columns={
            "category": "Categoría",
            "transaction_count": "N° transacciones",
        })
        st.dataframe(
            display[["Categoría", "Monto", "% del gasto", "N° transacciones"]],
            use_container_width=True, hide_index=True,
        )

    st.divider()

    # Evolucion mensual por categoria (area apilada)
    st.subheader("Evolución mensual de gastos por categoría")
    if not breakdown.empty:
        fig_area = px.area(
            breakdown, x=breakdown.index, y=breakdown.columns.tolist(),
            color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_area.update_layout(
            height=420, hovermode="x unified",
            xaxis_title="Mes", yaxis_title="Gasto (CLP)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig_area, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 3: Anomalies
# ---------------------------------------------------------------------------

def render_anomalies(metrics: dict):
    anomalies = metrics["anomalies"]

    st.subheader("Detección de anomalías")
    st.caption(
        "Transacciones marcadas por análisis estadístico (z-score por categoría) "
        "o heurísticas de monto/descripción."
    )

    if anomalies.empty:
        st.success("No se detectaron anomalías en el período. ✓")
        return

    # Resumen por severidad
    high = (anomalies["anomaly_score"] == "high").sum()
    medium = (anomalies["anomaly_score"] == "medium").sum()
    low = (anomalies["anomaly_score"] == "low").sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 Alta", high)
    c2.metric("🟠 Media", medium)
    c3.metric("🟡 Baja", low)

    st.divider()

    # Colores por severidad
    badge = {"high": "🔴", "medium": "🟠", "low": "🟡"}

    for _, row in anomalies.iterrows():
        emoji = badge.get(row["anomaly_score"], "⚪")
        with st.container(border=True):
            top = f"{emoji} **{row['description']}** — {format_clp(row['abs_amount'])}"
            st.markdown(top)
            meta = f"{row['date'].date()} · Categoría: {row['category']}"
            if pd.notna(row["z_score"]):
                meta += f" · Z-score: {row['z_score']:.2f}"
            st.caption(meta)
            st.write(row["explanation"].replace("$", "\\$"))


# ---------------------------------------------------------------------------
# Tab 4: Ask your CFO
# ---------------------------------------------------------------------------

def render_chat(df: pd.DataFrame):
    st.subheader("Pregúntale a tu CFO")
    st.caption("Haz preguntas en lenguaje natural sobre tus finanzas. Respuestas con IA basadas en tus datos reales.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Preguntas sugeridas
    st.write("**Preguntas sugeridas:**")
    suggestions = [
        "¿Cuál es mi categoría de gasto más grande?",
        "¿Tengo transacciones anómalas que debería revisar?",
        "¿Cuánto tiempo aguanto si mis ingresos caen a cero?",
    ]
    cols = st.columns(len(suggestions))
    clicked_suggestion = None
    for col, sug in zip(cols, suggestions):
        if col.button(sug, use_container_width=True):
            clicked_suggestion = sug

    # Mostrar historial
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])

    # Input del usuario
    user_input = st.chat_input("Escribe tu pregunta...")

    question = clicked_suggestion or user_input

    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Analizando tus datos..."):
                answer = answer_question(question, df, history=st.session_state.chat_history)
            st.write(answer)
        st.session_state.chat_history.append({"question": question, "answer": answer})

    if st.session_state.chat_history:
        if st.button("Limpiar conversación"):
            st.session_state.chat_history = []
            st.rerun()


# ---------------------------------------------------------------------------
# Tab 5: Transactions
# ---------------------------------------------------------------------------

def render_transactions(df: pd.DataFrame):
    st.subheader("Todas las transacciones")

    # Filtros
    col1, col2 = st.columns(2)
    categories = ["Todas"] + sorted(df["category"].unique().tolist())
    selected_cat = col1.selectbox("Filtrar por categoría", categories)

    types = ["Todos", "income", "expense"]
    selected_type = col2.selectbox("Filtrar por tipo", types)

    filtered = df.copy()
    if selected_cat != "Todas":
        filtered = filtered[filtered["category"] == selected_cat]
    if selected_type != "Todos":
        filtered = filtered[filtered["type"] == selected_type]

    st.caption(f"Mostrando {len(filtered)} de {len(df)} transacciones")

    # Tabla
    display = filtered.copy()
    display["Fecha"] = display["date"].dt.strftime("%Y-%m-%d")
    display["Monto"] = display["amount"].apply(format_clp)
    display = display.rename(columns={
        "description": "Descripción",
        "category": "Categoría",
        "type": "Tipo",
    })
    st.dataframe(
        display[["Fecha", "Descripción", "Categoría", "Tipo", "Monto"]],
        use_container_width=True, hide_index=True, height=400,
    )

    # Descarga del CSV categorizado
    csv = filtered[["date", "description", "amount", "category", "type"]].to_csv(index=False)
    st.download_button(
        "📥 Descargar CSV categorizado",
        data=csv,
        file_name="transacciones_categorizadas.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    source_id, source, initial_balance = render_sidebar()

    # Header
    st.title("Finance Copilot 💰")
    st.markdown(
        "Sube un archivo de transacciones bancarias y obtén **categorización automática con IA**, "
        "**KPIs financieros**, **detección de anomalías** y un **chat tipo CFO** — todo en segundos."
    )
    st.divider()

    # Cargar + categorizar
    try:
        with st.spinner("Categorizando transacciones con IA (puede tomar ~1 min la primera vez)..."):
            df = load_and_categorize(source_id, source)
    except Exception as e:
        st.error(f"Error al cargar/categorizar los datos: {e}")
        st.stop()

    # Metricas
    metrics = compute_all_metrics(df, initial_balance)

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview",
        "🗂️ Categorías",
        "🚨 Anomalías",
        "💬 Ask your CFO",
        "📋 Transacciones",
    ])

    with tab1:
        render_overview(metrics)
    with tab2:
        render_categories(metrics)
    with tab3:
        render_anomalies(metrics)
    with tab4:
        render_chat(df)
    with tab5:
        render_transactions(df)


if __name__ == "__main__":
    main()