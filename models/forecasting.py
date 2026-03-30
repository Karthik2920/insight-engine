"""Holt-Winters Exponential Smoothing forecasting for stock closing prices."""
import uuid
from datetime import datetime, timedelta, timezone

import mlflow
import numpy as np
import pandas as pd
from loguru import logger
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from warehouse.db import get_connection, query

FORECAST_DAYS = 30


def forecast_ticker(ticker: str) -> pd.DataFrame | None:
    df = query(
        "SELECT ts, close FROM stock_prices WHERE ticker = ? ORDER BY ts",
        [ticker],
    )
    if len(df) < 60:
        logger.warning(f"Not enough history to forecast {ticker}")
        return None

    prices = df.set_index("ts")["close"].astype(float)
    prices.index = pd.to_datetime(prices.index, utc=True).tz_localize(None)
    prices = prices.resample("B").last().ffill()  # business-day frequency

    model = ExponentialSmoothing(
        prices,
        trend="add",
        seasonal="add",
        seasonal_periods=5,  # weekly seasonality on business days
        initialization_method="estimated",
    ).fit(optimized=True)

    forecast_values = model.forecast(FORECAST_DAYS)

    # Approximate confidence interval using residual std
    residuals = model.resid
    std = residuals.std()
    z = 1.96  # 95% CI

    last_date = prices.index[-1]
    future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=FORECAST_DAYS)

    result = pd.DataFrame({
        "ds": future_dates,
        "yhat": forecast_values.values,
        "yhat_lower": forecast_values.values - z * std,
        "yhat_upper": forecast_values.values + z * std,
        "ticker": ticker,
    })
    return result


def run_forecasting(tickers: list[str] | None = None) -> int:
    if tickers is None:
        tickers_df = query("SELECT DISTINCT ticker FROM stock_prices")
        tickers = tickers_df["ticker"].tolist()

    total = 0
    model_version = datetime.now(timezone.utc).strftime("%Y%m%d")

    with mlflow.start_run(run_name="forecasting_holt_winters"):
        mlflow.set_tag("model", "holt_winters")
        mlflow.log_param("forecast_days", FORECAST_DAYS)

        for ticker in tickers:
            forecast = forecast_ticker(ticker)
            if forecast is None or forecast.empty:
                continue

            with get_connection() as con:
                for _, row in forecast.iterrows():
                    con.execute("""
                        INSERT OR REPLACE INTO forecasts
                            (id, ticker, forecast_date, predicted_close,
                             lower_bound, upper_bound, model_version)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, [
                        str(uuid.uuid4()), ticker,
                        row["ds"].date(), float(row["yhat"]),
                        float(row["yhat_lower"]), float(row["yhat_upper"]),
                        model_version,
                    ])
                con.commit()

            total += len(forecast)
            mlflow.log_metric(f"{ticker}_forecast_rows", len(forecast))
            logger.info(f"{ticker}: {len(forecast)} forecast rows written")

    logger.success(f"Forecasting complete — {total} total rows")
    return total


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_forecasting()
