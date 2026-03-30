"""Tool definitions and implementations for the Insight Engine agent."""
import json
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from warehouse.db import query

# ── Tool schemas (passed to Claude API) ──────────────────────────────────────

TOOL_SCHEMAS = [
    {
        "name": "run_sql",
        "description": (
            "Execute a read-only SQL query against the DuckDB warehouse. "
            "Available tables: stock_prices, news_articles, reddit_posts, "
            "anomaly_events, forecasts, agent_conversations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "A SELECT SQL statement. No mutations allowed.",
                }
            },
            "required": ["sql"],
        },
    },
    {
        "name": "plot_chart",
        "description": "Generate a Plotly chart from a SQL query result.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "SELECT query whose result will be plotted."},
                "chart_type": {
                    "type": "string",
                    "enum": ["line", "bar", "scatter", "histogram", "pie"],
                    "description": "Type of chart to render.",
                },
                "x": {"type": "string", "description": "Column name for the x-axis."},
                "y": {"type": "string", "description": "Column name for the y-axis."},
                "color": {"type": "string", "description": "Optional column for color grouping."},
                "title": {"type": "string", "description": "Chart title."},
            },
            "required": ["sql", "chart_type", "x", "y"],
        },
    },
    {
        "name": "get_anomalies",
        "description": "Retrieve recent anomaly events for one or all tickers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "Stock ticker (e.g. AAPL). Omit for all tickers.",
                },
                "limit": {"type": "integer", "description": "Max rows to return (default 20)."},
            },
            "required": [],
        },
    },
    {
        "name": "get_sentiment_summary",
        "description": "Get aggregated sentiment scores for news or Reddit by date range.",
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "enum": ["news", "reddit", "both"],
                    "description": "Data source to summarise.",
                },
                "days": {"type": "integer", "description": "Number of past days to include (default 7)."},
            },
            "required": [],
        },
    },
    {
        "name": "get_forecast",
        "description": "Retrieve the Prophet price forecast for a given ticker.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol."},
                "days": {"type": "integer", "description": "How many forecast days to return (default 30)."},
            },
            "required": ["ticker"],
        },
    },
]


# ── Tool implementations ──────────────────────────────────────────────────────

def run_sql(sql: str) -> dict:
    # Safety guard — allow only SELECT statements
    normalised = sql.strip().upper()
    if not normalised.startswith("SELECT") and not normalised.startswith("WITH"):
        return {"error": "Only SELECT queries are permitted."}
    try:
        df = query(sql)
        return {
            "columns": df.columns.tolist(),
            "rows": df.head(200).values.tolist(),
            "row_count": len(df),
        }
    except Exception as e:
        return {"error": str(e)}


def plot_chart(
    sql: str,
    chart_type: str,
    x: str,
    y: str,
    color: str | None = None,
    title: str = "",
) -> dict:
    try:
        df = query(sql)
        kwargs = dict(data_frame=df, x=x, y=y, title=title)
        if color and color in df.columns:
            kwargs["color"] = color

        chart_fn = {
            "line": px.line,
            "bar": px.bar,
            "scatter": px.scatter,
            "histogram": px.histogram,
            "pie": px.pie,
        }.get(chart_type, px.line)

        if chart_type == "pie":
            kwargs = dict(data_frame=df, values=y, names=x, title=title)

        fig = chart_fn(**kwargs)
        return {"chart_json": fig.to_json(), "row_count": len(df)}
    except Exception as e:
        return {"error": str(e)}


def get_anomalies(ticker: str | None = None, limit: int = 20) -> dict:
    sql = """
        SELECT a.ticker, a.ts, a.anomaly_score, a.method,
               s.close, s.volume
        FROM anomaly_events a
        LEFT JOIN stock_prices s ON a.ticker = s.ticker AND a.ts = s.ts
        WHERE a.is_anomaly = true
    """
    params: list = []
    if ticker:
        sql += " AND a.ticker = ?"
        params.append(ticker)
    sql += f" ORDER BY a.ts DESC LIMIT {int(limit)}"

    try:
        df = query(sql, params or None)
        return {"columns": df.columns.tolist(), "rows": df.values.tolist(), "row_count": len(df)}
    except Exception as e:
        return {"error": str(e)}


def get_sentiment_summary(source: str = "both", days: int = 7) -> dict:
    results = {}

    if source in ("news", "both"):
        df = query(f"""
            SELECT
                DATE_TRUNC('day', published_at) AS day,
                sentiment_label,
                COUNT(*) AS count,
                AVG(sentiment_score) AS avg_score
            FROM news_articles
            WHERE published_at >= NOW() - INTERVAL '{days} days'
              AND sentiment_label IS NOT NULL
            GROUP BY 1, 2
            ORDER BY 1
        """)
        results["news"] = {"columns": df.columns.tolist(), "rows": df.values.tolist()}

    if source in ("reddit", "both"):
        df = query(f"""
            SELECT
                DATE_TRUNC('day', created_utc) AS day,
                sentiment_label,
                COUNT(*) AS count,
                AVG(sentiment_score) AS avg_score
            FROM reddit_posts
            WHERE created_utc >= NOW() - INTERVAL '{days} days'
              AND sentiment_label IS NOT NULL
            GROUP BY 1, 2
            ORDER BY 1
        """)
        results["reddit"] = {"columns": df.columns.tolist(), "rows": df.values.tolist()}

    return results


def get_forecast(ticker: str, days: int = 30) -> dict:
    try:
        df = query(f"""
            SELECT forecast_date, predicted_close, lower_bound, upper_bound, model_version
            FROM forecasts
            WHERE ticker = ?
            ORDER BY forecast_date
            LIMIT {int(days)}
        """, [ticker])
        if df.empty:
            return {"error": f"No forecast data for {ticker}. Run the forecasting pipeline first."}
        return {"columns": df.columns.tolist(), "rows": df.values.tolist(), "row_count": len(df)}
    except Exception as e:
        return {"error": str(e)}


# ── Dispatcher ────────────────────────────────────────────────────────────────

TOOL_MAP = {
    "run_sql": run_sql,
    "plot_chart": plot_chart,
    "get_anomalies": get_anomalies,
    "get_sentiment_summary": get_sentiment_summary,
    "get_forecast": get_forecast,
}


def dispatch_tool(name: str, inputs: dict) -> str:
    fn = TOOL_MAP.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    result = fn(**inputs)
    return json.dumps(result, default=str)
