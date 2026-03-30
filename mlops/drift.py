"""Data and model drift monitoring using Evidently."""
from pathlib import Path

import pandas as pd
from loguru import logger

from warehouse.db import query

REPORTS_DIR = Path("./data/drift_reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def check_price_drift(ticker: str, reference_days: int = 30, current_days: int = 7) -> dict:
    """
    Compare statistical properties of recent vs historical price data.
    Returns a drift summary dict (and saves an HTML report).
    """
    try:
        from evidently import ColumnMapping
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        logger.warning("evidently not installed — skipping drift check")
        return {}

    df = query(
        "SELECT ts, close, volume, open, high, low FROM stock_prices WHERE ticker = ? ORDER BY ts",
        [ticker],
    )
    if len(df) < reference_days + current_days:
        logger.warning(f"Not enough data to check drift for {ticker}")
        return {}

    reference = df.iloc[-(reference_days + current_days) : -current_days].copy()
    current = df.iloc[-current_days:].copy()

    # Drop timestamp for drift analysis
    for frame in [reference, current]:
        frame.drop(columns=["ts"], inplace=True, errors="ignore")

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)

    report_path = REPORTS_DIR / f"{ticker}_drift.html"
    report.save_html(str(report_path))
    logger.info(f"Drift report saved: {report_path}")

    result = report.as_dict()
    drift_detected = result.get("metrics", [{}])[0].get("result", {}).get("dataset_drift", False)
    return {"ticker": ticker, "drift_detected": drift_detected, "report_path": str(report_path)}


def run_drift_monitoring(tickers: list[str] | None = None) -> list[dict]:
    if tickers is None:
        tickers_df = query("SELECT DISTINCT ticker FROM stock_prices")
        tickers = tickers_df["ticker"].tolist()

    results = [check_price_drift(t) for t in tickers]
    drifting = [r for r in results if r.get("drift_detected")]
    logger.info(f"Drift check complete — {len(drifting)}/{len(tickers)} tickers show drift")
    return results


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    print(run_drift_monitoring())
