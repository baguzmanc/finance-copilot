"""
Finance Copilot - Streamlit app principal (tema institucional claro).

Pipeline:
    CSV/Excel -> data_loader -> categorizer (Gemini) -> metrics + anomalies -> UI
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


st.set_page_config(
    page_title="Finance Copilot",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta institucional tipo IPoM (desaturada, seria)
COLOR_SEQUENCE = [
    "#2E5C8A", "#8C3B3B", "#6E7B4F", "#B08A3E", "#5A7A8C",
    "#A8623C", "#7A6A8C", "#4F7A6B", "#8A8276", "#3E6B7A",
    "#9C5A6B", "#6B7A4F", "#B0763E", "#5A6E8C", "#7A5A4F",
]
INK = "#1F2A37"          # texto principal
GRID = "#E2E6EA"         # lineas de grilla suaves
SAMPLE_PATH = Path("data/sample_transactions.csv")


# ---------------------------------------------------------------------------
# CSS custom: tipografia + estetica institucional clara
# ---------------------------------------------------------------------------

def inject_custom_css():
    """Inyecta tipografia (Poppins + Fraunces) y ajustes visuales corporativos."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700&display=swap');

        /* Tipografia base */
        html, body, [class*="css"], [class*="st-"] {
            font-family: 'Poppins', sans-serif;
        }

        /* Titulos con serif editorial estilo Fintual */
        h1, h2, h3 {
            font-family: 'Fraunces', Georgia, serif;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: #F1F5F9;
        }

        h1 {
            font-weight: 700;
            font-size: 2.4rem;
            letter-spacing: -0.02em;
        }

        /* KPI cards: superficie elevada coherente con la paleta Slate */
        [data-testid="stMetric"] {
            background-color: #1E293B;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 20px 22px;
        }

        [data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            font-weight: 500;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.7rem;
            font-weight: 600;
            color: #F1F5F9;
        }

        [data-testid="stMetricDelta"] {
            font-size: 0.85rem;
        }

        /* Tabs mas limpios */
        button[data-baseweb="tab"] {
            font-weight: 500;
            font-size: 0.95rem;
        }

        /* Sidebar con separacion sutil */
        [data-testid="stSidebar"] {
            border-right: 1px solid #334155;
        }

        /* Contenedores con borde (anomalias) coherentes */
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 10px;
        }

        /* Espaciado superior */
        .block-container {
            padding-top: 2.5rem;
        }

        /* Botones */
        .stButton button {
            border-radius: 8px;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Carga + categorizacion cacheada
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_and_categorize(source_id: str, _source) -> pd.DataFrame:
    df = load_transactions(_source)
    df = categorize_transactions(df, use_cache=True, verbose=False)
    return df


@st.cache_data(show_spinner=False)
def compute_all_metrics(df: pd.DataFrame, initial_balance: float) -> dict:
    return {
        "summary": compute_summary_metrics(df, initial_balance=initial_balance),
        "top_cats": top_expense_categories(df, n=10),
        "cashflow": monthly_cashflow(df),
        "breakdown": monthly_breakdown_by_category(df),
        "anomalies": detect_anomalies(df),
    }


# ---------------------------------------------------------------------------
# Helper de layout para graficos (tema claro institucional)
# ---------------------------------------------------------------------------

def _institutional_layout(fig, height=420):
    fig.update_layout(
        height=height,
        margin=dict(t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Poppins, sans-serif", color=INK, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    st.sidebar.title("Finance Copilot")
    st.sidebar.caption("Análisis financiero con inteligencia artificial para PYMEs")
    st.sidebar.divider()

    st.sidebar.subheader("Fuente de datos")
    uploaded = st.sidebar.file_uploader(
        "Sube tu CSV o Excel de transacciones",
        type=["csv", "xlsx", "xls"],
        help="Columnas esperadas: fecha, descripción, monto.",
    )
    use_sample = st.sidebar.checkbox(
        "Usar datos de ejemplo",
        value=(uploaded is None),
        help="Dataset de demostración de una PYME tecnológica (6 meses).",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Configuración")
    initial_balance = st.sidebar.number_input(
        "Balance inicial de caja (CLP)",
        min_value=0, value=0, step=1_000_000,
        help="Saldo de caja al inicio del período.",
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Desarrollado con Python, Streamlit y Google Gemini. "
        "Categorización, KPIs y detección de anomalías automáticos."
    )

    if uploaded is not None and not use_sample:
        return uploaded.name, uploaded, float(initial_balance)
    return "sample", SAMPLE_PATH, float(initial_balance)


# ---------------------------------------------------------------------------
# Tab: Overview
# ---------------------------------------------------------------------------

def render_overview(metrics: dict):
    summary = metrics["summary"]
    cashflow = metrics["cashflow"]

    st.subheader("Resumen financiero")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ingresos totales", format_clp(summary["total_income"]))
    col2.metric("Gastos totales", format_clp(abs(summary["total_expense"])))
    col3.metric(
        "Neto del período",
        format_clp(summary["net_profit"]),
        delta="Rentable" if summary["is_profitable"] else "En pérdida",
    )
    col4.metric("Balance actual", format_clp(summary["current_balance"]))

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

    st.subheader("Flujo de caja mensual")
    if not cashflow.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=cashflow["month"], y=cashflow["income"],
            name="Ingresos", marker_color="#2E5C8A",
        ))
        fig.add_trace(go.Bar(
            x=cashflow["month"], y=cashflow["expense"].abs() * -1,
            name="Gastos", marker_color="#8C3B3B",
        ))
        fig.add_trace(go.Scatter(
            x=cashflow["month"], y=cashflow["net"],
            name="Neto", mode="lines+markers",
            line=dict(color="#B08A3E", width=3),
        ))
        fig.update_layout(barmode="relative", hovermode="x unified")
        st.plotly_chart(_institutional_layout(fig), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab: Categories
# ---------------------------------------------------------------------------

def render_categories(metrics: dict):
    top_cats = metrics["top_cats"]
    breakdown = metrics["breakdown"]

    st.subheader("Distribución de gastos por categoría")

    if top_cats.empty:
        st.info("No hay gastos para mostrar.")
        return

    col_left, col_right = st.columns([1, 1])

    with col_left:
        fig_donut = px.pie(
            top_cats, names="category", values="total_amount",
            hole=0.5, color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(
            height=420, showlegend=False, margin=dict(t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Poppins, sans-serif", color=INK),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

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

    st.subheader("Evolución mensual de gastos por categoría")
    if not breakdown.empty:
        fig_area = px.area(
            breakdown, x=breakdown.index, y=breakdown.columns.tolist(),
            color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_area.update_layout(xaxis_title="Mes", yaxis_title="Gasto (CLP)", hovermode="x unified")
        st.plotly_chart(_institutional_layout(fig_area), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab: Anomalies
# ---------------------------------------------------------------------------

def render_anomalies(metrics: dict):
    anomalies = metrics["anomalies"]

    st.subheader("Detección de anomalías")
    st.caption(
        "Transacciones marcadas por análisis estadístico (z-score por categoría) "
        "o heurísticas de monto y descripción."
    )

    if anomalies.empty:
        st.success("No se detectaron anomalías en el período.")
        return

    high = (anomalies["anomaly_score"] == "high").sum()
    medium = (anomalies["anomaly_score"] == "medium").sum()
    low = (anomalies["anomaly_score"] == "low").sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Severidad alta", high)
    c2.metric("Severidad media", medium)
    c3.metric("Severidad baja", low)

    st.divider()

    severity_color = {"high": "#8C3B3B", "medium": "#B08A3E", "low": "#6E7B4F"}
    severity_label = {"high": "ALTA", "medium": "MEDIA", "low": "BAJA"}

    for _, row in anomalies.iterrows():
        color = severity_color.get(row["anomaly_score"], "#5A6573")
        label = severity_label.get(row["anomaly_score"], "—")
        with st.container(border=True):
            header = (
                f"<span style='color:{color}; font-weight:600; font-size:0.75rem; "
                f"letter-spacing:0.05em;'>{label}</span>&nbsp;&nbsp;"
                f"<span style='font-weight:600; color:#1F2A37;'>{row['description']}</span>"
                f"&nbsp;—&nbsp;{format_clp(row['abs_amount'])}"
            )
            st.markdown(header, unsafe_allow_html=True)
            meta = f"{row['date'].date()} · Categoría: {row['category']}"
            if pd.notna(row["z_score"]):
                meta += f" · Z-score: {row['z_score']:.2f}"
            st.caption(meta)
            st.write(row["explanation"].replace("$", "\\$"))


# ---------------------------------------------------------------------------
# Tab: Ask your CFO
# ---------------------------------------------------------------------------

def render_chat(df: pd.DataFrame):
    st.subheader("Pregúntale a tu CFO")
    st.caption("Preguntas en lenguaje natural sobre tus finanzas, respondidas con IA a partir de tus datos reales.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.write("**Preguntas sugeridas**")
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

    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])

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
# Tab: Transactions
# ---------------------------------------------------------------------------

def render_transactions(df: pd.DataFrame):
    st.subheader("Todas las transacciones")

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

    csv = filtered[["date", "description", "amount", "category", "type"]].to_csv(index=False)
    st.download_button(
        "Descargar CSV categorizado",
        data=csv,
        file_name="transacciones_categorizadas.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    inject_custom_css()

    source_id, source, initial_balance = render_sidebar()

    st.title("Finance Copilot")
    st.markdown(
        "Sube un archivo de transacciones bancarias y obtén categorización automática con IA, "
        "KPIs financieros, detección de anomalías y un asistente financiero conversacional."
    )
    st.divider()

    try:
        with st.spinner("Procesando transacciones..."):
            df = load_and_categorize(source_id, source)
    except Exception as e:
        st.error(f"Error al cargar o categorizar los datos: {e}")
        st.stop()

    metrics = compute_all_metrics(df, initial_balance)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview", "Categorías", "Anomalías", "Ask your CFO", "Transacciones",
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