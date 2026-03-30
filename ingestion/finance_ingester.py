"""Ingest historical + live stock price data via yfinance → DuckDB."""
import uuid
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf
from loguru import logger

from warehouse.db import get_connection

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"]


def ingest_ticker(ticker: str, period: str = "1y", interval: str = "1d") -> int:
    """Download OHLCV for *ticker* and upsert into stock_prices. Returns row count."""
    logger.info(f"Fetching {ticker} ({period}, {interval})")
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if df.empty:
        logger.warning(f"No data for {ticker}")
        return 0

    df = df.reset_index()
    # yfinance >=1.x returns MultiIndex columns like (Price, Ticker); flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0].lower() for col in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df["ticker"] = ticker
    df = df.rename(columns={"date": "ts", "datetime": "ts"})
    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    rows = df[["ticker", "ts", "open", "high", "low", "close", "volume"]].dropna()

    with get_connection() as con:
        con.register("_prices_tmp", rows)
        con.execute("""
            INSERT OR REPLACE INTO stock_prices
            SELECT ticker, ts, open, high, low, close, volume
            FROM _prices_tmp
        """)
        con.commit()

    logger.success(f"Upserted {len(rows)} rows for {ticker}")
    return len(rows)


def ingest_all(tickers: list[str] = DEFAULT_TICKERS, period: str = "1y") -> dict[str, int]:
    return {t: ingest_ticker(t, period=period) for t in tickers}


if __name__ == "__main__":
    results = ingest_all()
    print(results)
