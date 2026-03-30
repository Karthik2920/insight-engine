# Insight Engine — Real-Time AI Analytics Platform

A full-stack data + ML + AI agent platform that ingests live financial and social data,
runs ML models (anomaly detection, NLP sentiment, time-series forecasting), and lets you
query everything through a conversational AI analyst.

## Architecture

```
[Yahoo Finance / NewsAPI / Reddit]
           │
           ▼
   [Prefect Pipeline]  ──────────────────────────────────────┐
           │                                                  │
           ▼                                                  │
   [DuckDB Warehouse]                                         │
    ├── stock_prices                                          │
    ├── news_articles                                         │
    ├── reddit_posts                                          │
    ├── anomaly_events                                        │
    └── forecasts                                             │
           │                                                  │
           ▼                                                  ▼
   [ML Models]                                    [MLflow + Evidently]
    ├── Isolation Forest (anomaly detection)       (tracking + drift)
    ├── FinBERT (sentiment analysis)
    └── Prophet (price forecasting)
           │
           ▼
   [Claude Agent — tool-calling]
    ├── run_sql
    ├── plot_chart
    ├── get_anomalies
    ├── get_sentiment_summary
    └── get_forecast
           │
           ▼
   [Streamlit Dashboard]
    ├── Overview
    ├── Price & Anomalies
    ├── Forecast
    ├── Sentiment
    └── AI Analyst (chat)
```

## Quick Start

### 1. Install dependencies
```bash
cd insight-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Fill in your API keys:
#   ANTHROPIC_API_KEY  → https://console.anthropic.com
#   NEWS_API_KEY       → https://newsapi.org (free tier)
#   REDDIT_CLIENT_ID / SECRET → https://www.reddit.com/prefs/apps
```

### 3. Run setup (initialises DB + first data load)
```bash
python setup.py
```

### 4. Start services
```bash
# Option A — Docker (recommended)
docker-compose up

# Option B — Manual
mlflow server --port 5001 &
prefect server start &
streamlit run dashboard/app.py
```

### 5. (Optional) Schedule the daily pipeline
```bash
python -c "from ingestion.pipeline import daily_pipeline; daily_pipeline.serve(cron='0 6 * * *')"
```

## Project Structure

```
insight-engine/
├── ingestion/          # Data ingesters (Finance, News, Reddit) + Prefect flows
├── warehouse/          # DuckDB schema, connection helpers, init script
├── models/             # ML models: anomaly detection, sentiment, forecasting
├── agent/              # Claude-powered tool-calling agent
├── dashboard/          # Streamlit app + chart components
├── mlops/              # MLflow tracking + Evidently drift monitoring
├── setup.py            # One-shot setup script
├── docker-compose.yml
└── requirements.txt
```

## Example Agent Queries

- *"What anomalies were detected for NVDA this week and what does the news say?"*
- *"Show me a chart of AAPL's closing price over the last 6 months"*
- *"Which stock had the most negative Reddit sentiment yesterday?"*
- *"What's the 30-day price forecast for TSLA?"*
- *"Compare sentiment trends for news vs Reddit over the last 2 weeks"*

## Tech Stack

| Layer | Technology |
|---|---|
| Data ingestion | yfinance, NewsAPI, PRAW (Reddit) |
| Orchestration | Prefect 3 |
| Warehouse | DuckDB |
| Anomaly detection | Scikit-learn Isolation Forest |
| Sentiment analysis | FinBERT (HuggingFace Transformers) |
| Forecasting | Prophet |
| Experiment tracking | MLflow |
| Drift monitoring | Evidently |
| AI agent | Claude claude-opus-4-6 (Anthropic) |
| Dashboard | Streamlit + Plotly |
| Deployment | Docker Compose |
