"""One-shot setup: init DB schema and run the first ingestion + ML pass."""
import sys
from dotenv import load_dotenv

load_dotenv()


def main():
    print("=== Insight Engine Setup ===\n")

    print("[1/4] Initialising database schema...")
    from warehouse.init_db import init
    init()

    print("[2/4] Ingesting financial data (this may take ~1 min)...")
    from ingestion.finance_ingester import ingest_all
    results = ingest_all(period="1y")
    print(f"      Ingested: {results}")

    print("[3/4] Running anomaly detection...")
    from models.anomaly_detection import run_anomaly_detection
    n = run_anomaly_detection()
    print(f"      {n} anomalies detected")

    print("[4/4] Running price forecasting...")
    from models.forecasting import run_forecasting
    n = run_forecasting()
    print(f"      {n} forecast rows written")

    print("\n✓ Setup complete! Run: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
