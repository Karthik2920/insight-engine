"""Insight Engine — Streamlit dashboard."""
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH when run from dashboard/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent.agent import ConversationSession, chat
from dashboard.components.charts import (
    forecast_chart,
    price_chart,
    render_agent_chart,
    sentiment_timeline,
)
from warehouse.db import query

st.set_page_config(
    page_title="Insight Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("📈 Insight Engine")
st.sidebar.caption("Real-time AI Analytics Platform")

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"]
selected_ticker = st.sidebar.selectbox("Ticker", TICKERS)
page = st.sidebar.radio("View", ["Overview", "Price & Anomalies", "Forecast", "Sentiment", "AI Analyst"])

st.sidebar.divider()
st.sidebar.markdown("[MLflow Experiments](http://localhost:5001)")
st.sidebar.markdown("[Prefect Pipelines](http://localhost:4200)")

# ── Session state ──────────────────────────────────────────────────────────────
if "agent_session" not in st.session_state:
    st.session_state.agent_session = ConversationSession()
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Pages ─────────────────────────────────────────────────────────────────────

if page == "Overview":
    st.title("Market Overview")

    col1, col2, col3, col4 = st.columns(4)

    total_rows = query("SELECT COUNT(*) AS n FROM stock_prices").iloc[0]["n"]
    news_count = query("SELECT COUNT(*) AS n FROM news_articles").iloc[0]["n"]
    reddit_count = query("SELECT COUNT(*) AS n FROM reddit_posts").iloc[0]["n"]
    anomaly_count = query("SELECT COUNT(*) AS n FROM anomaly_events WHERE is_anomaly=true").iloc[0]["n"]

    col1.metric("Price Records", f"{total_rows:,}")
    col2.metric("News Articles", f"{news_count:,}")
    col3.metric("Reddit Posts", f"{reddit_count:,}")
    col4.metric("Anomalies Detected", f"{anomaly_count:,}")

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Latest Anomalies")
        anom_df = query("""
            SELECT ticker, ts, anomaly_score, method
            FROM anomaly_events
            WHERE is_anomaly = true
            ORDER BY ts DESC
            LIMIT 10
        """)
        st.dataframe(anom_df, use_container_width=True)

    with col_b:
        st.subheader("Recent News Sentiment")
        sent_df = query("""
            SELECT sentiment_label, COUNT(*) AS count
            FROM news_articles
            WHERE sentiment_label IS NOT NULL
            GROUP BY sentiment_label
        """)
        if not sent_df.empty:
            import plotly.express as px
            fig = px.pie(sent_df, values="count", names="sentiment_label",
                         color="sentiment_label",
                         color_discrete_map={"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"})
            st.plotly_chart(fig, use_container_width=True)

elif page == "Price & Anomalies":
    st.title(f"{selected_ticker} — Price & Anomalies")
    fig = price_chart(selected_ticker)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Anomaly Events")
    anom_df = query("""
        SELECT ts, anomaly_score, method
        FROM anomaly_events
        WHERE ticker = ? AND is_anomaly = true
        ORDER BY ts DESC
        LIMIT 50
    """, [selected_ticker])
    st.dataframe(anom_df, use_container_width=True)

elif page == "Forecast":
    st.title(f"{selected_ticker} — 30-Day Forecast")
    fig = forecast_chart(selected_ticker)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast Data")
    fore_df = query(
        "SELECT * FROM forecasts WHERE ticker = ? ORDER BY forecast_date",
        [selected_ticker],
    )
    st.dataframe(fore_df, use_container_width=True)

elif page == "Sentiment":
    st.title("Market Sentiment")
    days = st.slider("Days", 7, 30, 14)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("News Sentiment")
        st.plotly_chart(sentiment_timeline("news", days), use_container_width=True)
    with col2:
        st.subheader("Reddit Sentiment")
        st.plotly_chart(sentiment_timeline("reddit", days), use_container_width=True)

    st.subheader("Top Positive News")
    pos_news = query("""
        SELECT title, source, sentiment_score, published_at
        FROM news_articles
        WHERE sentiment_label = 'positive'
        ORDER BY sentiment_score DESC
        LIMIT 10
    """)
    st.dataframe(pos_news, use_container_width=True)

elif page == "AI Analyst":
    st.title("AI Analyst")
    st.caption("Ask anything about your data — the agent writes SQL, generates charts, and explains anomalies.")

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for chart_json in msg.get("charts", []):
                render_agent_chart(chart_json)

    # Chat input
    if prompt := st.chat_input("Ask the analyst..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply, charts = chat(prompt, st.session_state.agent_session)
            st.markdown(reply)
            for chart_json in charts:
                render_agent_chart(chart_json)

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply,
            "charts": charts,
        })

    if st.sidebar.button("Clear conversation"):
        from agent.agent import ConversationSession
        st.session_state.agent_session = ConversationSession()
        st.session_state.messages = []
        st.rerun()
