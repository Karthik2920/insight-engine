"""Prefect pipeline — orchestrates all ingestion + model runs on a schedule."""
from prefect import flow, task
from prefect.schedules import CronSchedule
from loguru import logger


@task(name="ingest-finance", retries=2, retry_delay_seconds=30)
def task_ingest_finance():
    from ingestion.finance_ingester import ingest_all
    return ingest_all()


@task(name="ingest-news", retries=2, retry_delay_seconds=30)
def task_ingest_news():
    from ingestion.news_ingester import ingest_news
    return ingest_news()


@task(name="ingest-reddit", retries=2, retry_delay_seconds=30)
def task_ingest_reddit():
    from ingestion.reddit_ingester import ingest_all
    return ingest_all()


@task(name="run-anomaly-detection")
def task_anomaly_detection():
    from models.anomaly_detection import run_anomaly_detection
    return run_anomaly_detection()


@task(name="run-sentiment")
def task_sentiment():
    from models.sentiment import run_sentiment_analysis
    return run_sentiment_analysis()


@task(name="run-forecasting")
def task_forecasting():
    from models.forecasting import run_forecasting
    return run_forecasting()


@flow(name="insight-engine-daily", log_prints=True)
def daily_pipeline():
    """Full daily pipeline: ingest → ML models."""
    logger.info("Starting daily pipeline")

    # Ingestion (can run in parallel via Prefect task runners)
    finance_result = task_ingest_finance()
    news_result = task_ingest_news()
    reddit_result = task_ingest_reddit()

    logger.info(f"Finance: {finance_result}")
    logger.info(f"News: {news_result} articles")
    logger.info(f"Reddit: {reddit_result}")

    # ML — depends on fresh data
    task_anomaly_detection()
    task_sentiment()
    task_forecasting()

    logger.info("Daily pipeline complete")


if __name__ == "__main__":
    daily_pipeline()
