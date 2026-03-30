"""Reusable Plotly chart components for the Streamlit dashboard."""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from warehouse.db import query


def price_chart(ticker: str) -> go.Figure:
    df = query(
        "SELECT ts, open, high, low, close, volume FROM stock_prices WHERE ticker = ? ORDER BY ts",
        [ticker],
    )
    if df.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["ts"],
        open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        name=ticker,
    ))

    # Overlay anomaly markers
    anomalies = query(
        "SELECT ts FROM anomaly_events WHERE ticker = ? AND is_anomaly = true",
        [ticker],
    )
    if not anomalies.empty:
        anom_prices = df[df["ts"].isin(anomalies["ts"])]["close"]
        anom_ts = df[df["ts"].isin(anomalies["ts"])]["ts"]
        fig.add_trace(go.Scatter(
            x=anom_ts, y=anom_prices,
            mode="markers",
            marker=dict(color="red", size=10, symbol="x"),
            name="Anomaly",
        ))

    fig.update_layout(title=f"{ticker} — Price & Anomalies", xaxis_rangeslider_visible=False)
    return fig


def forecast_chart(ticker: str) -> go.Figure:
    hist = query(
        "SELECT ts AS date, close FROM stock_prices WHERE ticker = ? ORDER BY ts",
        [ticker],
    )
    fore = query(
        "SELECT forecast_date AS date, predicted_close, lower_bound, upper_bound "
        "FROM forecasts WHERE ticker = ? ORDER BY forecast_date",
        [ticker],
    )
    if fore.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["close"], name="Historical", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=fore["date"], y=fore["predicted_close"], name="Forecast", line=dict(color="orange", dash="dash")))
    fig.add_trace(go.Scatter(
        x=pd.concat([fore["date"], fore["date"][::-1]]),
        y=pd.concat([fore["upper_bound"], fore["lower_bound"][::-1]]),
        fill="toself", fillcolor="rgba(255,165,0,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Confidence Band",
    ))
    fig.update_layout(title=f"{ticker} — 30-Day Forecast")
    return fig


def sentiment_timeline(source: str = "news", days: int = 14) -> go.Figure:
    table = "news_articles" if source == "news" else "reddit_posts"
    date_col = "published_at" if source == "news" else "created_utc"

    df = query(f"""
        SELECT DATE_TRUNC('day', {date_col}) AS day,
               sentiment_label,
               COUNT(*) AS count
        FROM {table}
        WHERE {date_col} >= NOW() - INTERVAL '{days} days'
          AND sentiment_label IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1
    """)
    if df.empty:
        return go.Figure()

    fig = px.bar(df, x="day", y="count", color="sentiment_label",
                 color_discrete_map={"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"},
                 title=f"Sentiment — {source.capitalize()} (last {days} days)",
                 barmode="stack")
    return fig


def render_agent_chart(chart_json: str):
    """Render a Plotly figure from JSON string (returned by agent tool calls)."""
    fig = go.Figure(json.loads(chart_json))
    st.plotly_chart(fig, use_container_width=True)
