"""Ingest news articles via NewsAPI → DuckDB."""
import hashlib
import os
from datetime import datetime, timedelta, timezone

from loguru import logger
from newsapi import NewsApiClient

from warehouse.db import get_connection

DEFAULT_QUERIES = ["stock market", "AI technology", "economy", "Federal Reserve", "earnings"]


def _article_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()


def ingest_news(queries: list[str] = DEFAULT_QUERIES, days_back: int = 7) -> int:
    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        logger.error("NEWS_API_KEY not set — skipping news ingestion")
        return 0

    client = NewsApiClient(api_key=api_key)
    from_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
    total = 0

    with get_connection() as con:
        for q in queries:
            logger.info(f"Fetching news for query: '{q}'")
            try:
                resp = client.get_everything(
                    q=q,
                    from_param=from_date,
                    language="en",
                    sort_by="publishedAt",
                    page_size=100,
                )
            except Exception as e:
                logger.warning(f"NewsAPI error for '{q}': {e}")
                continue

            articles = resp.get("articles", [])
            for a in articles:
                url = a.get("url", "")
                if not url:
                    continue
                article_id = _article_id(url)
                published = a.get("publishedAt")
                con.execute("""
                    INSERT OR IGNORE INTO news_articles
                        (article_id, source, title, description, url, published_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, [
                    article_id,
                    a.get("source", {}).get("name"),
                    a.get("title", ""),
                    a.get("description", ""),
                    url,
                    published,
                ])
            con.commit()
            total += len(articles)
            logger.success(f"Inserted up to {len(articles)} articles for '{q}'")

    return total


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    print(f"Ingested {ingest_news()} articles")
