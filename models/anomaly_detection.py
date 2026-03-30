"""Isolation Forest anomaly detection on stock price returns."""
import uuid
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from warehouse.db import get_connection, query


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer rolling features from OHLCV data."""
    df = df.sort_values("ts").copy()
    df["return_1d"] = df["close"].pct_change()
    df["return_5d"] = df["close"].pct_change(5)
    df["volatility_10d"] = df["return_1d"].rolling(10).std()
    df["volume_zscore"] = (
        (df["volume"] - df["volume"].rolling(20).mean())
        / (df["volume"].rolling(20).std() + 1e-9)
    )
    df["price_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-9)
    return df.dropna()


def detect_for_ticker(ticker: str, contamination: float = 0.05) -> pd.DataFrame:
    df = query(
        "SELECT * FROM stock_prices WHERE ticker = ? ORDER BY ts",
        [ticker],
    )
    if len(df) < 30:
        logger.warning(f"Not enough data for {ticker}")
        return pd.DataFrame()

    features_df = _build_features(df)
    feature_cols = ["return_1d", "return_5d", "volatility_10d", "volume_zscore", "price_range"]
    X = features_df[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
    features_df = features_df.copy()
    features_df["anomaly_score"] = -model.fit_predict(X_scaled).astype(float)
    features_df["raw_score"] = model.score_samples(X_scaled)
    features_df["is_anomaly"] = features_df["anomaly_score"] > 0

    return features_df[["ts", "anomaly_score", "raw_score", "is_anomaly"]]


def run_anomaly_detection(tickers: list[str] | None = None) -> int:
    if tickers is None:
        tickers_df = query("SELECT DISTINCT ticker FROM stock_prices")
        tickers = tickers_df["ticker"].tolist()

    total = 0
    with mlflow.start_run(run_name="anomaly_detection"):
        mlflow.set_tag("model_type", "IsolationForest")

        for ticker in tickers:
            results = detect_for_ticker(ticker)
            if results.empty:
                continue

            n_anomalies = int(results["is_anomaly"].sum())
            mlflow.log_metric(f"{ticker}_anomalies", n_anomalies)

            with get_connection() as con:
                for _, row in results[results["is_anomaly"]].iterrows():
                    con.execute("""
                        INSERT OR REPLACE INTO anomaly_events
                            (id, ticker, ts, anomaly_score, is_anomaly, method)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, [
                        str(uuid.uuid4()), ticker,
                        row["ts"], float(row["raw_score"]),
                        True, "isolation_forest",
                    ])
                con.commit()

            total += n_anomalies
            logger.info(f"{ticker}: {n_anomalies} anomalies detected")

    logger.success(f"Anomaly detection complete — {total} total anomalies")
    return total


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_anomaly_detection()
