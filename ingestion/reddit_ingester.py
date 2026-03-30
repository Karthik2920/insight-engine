"""Ingest Reddit posts from finance/tech subreddits → DuckDB."""
import os
from datetime import datetime, timezone

import praw
from loguru import logger

from warehouse.db import get_connection

DEFAULT_SUBREDDITS = ["wallstreetbets", "investing", "stocks", "MachineLearning", "artificial"]


def get_reddit_client() -> praw.Reddit:
    return praw.Reddit(
        client_id=os.getenv("REDDIT_CLIENT_ID"),
        client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
        user_agent=os.getenv("REDDIT_USER_AGENT", "InsightEngine/1.0"),
    )


def ingest_subreddit(reddit: praw.Reddit, subreddit_name: str, limit: int = 100) -> int:
    logger.info(f"Fetching r/{subreddit_name} (top {limit})")
    subreddit = reddit.subreddit(subreddit_name)
    rows = []

    for post in subreddit.hot(limit=limit):
        rows.append((
            post.id,
            subreddit_name,
            post.title,
            post.selftext[:2000] if post.selftext else None,
            post.score,
            post.num_comments,
            datetime.fromtimestamp(post.created_utc, tz=timezone.utc),
        ))

    with get_connection() as con:
        for row in rows:
            con.execute("""
                INSERT OR IGNORE INTO reddit_posts
                    (post_id, subreddit, title, selftext, score, num_comments, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, list(row))
        con.commit()

    logger.success(f"Upserted {len(rows)} posts from r/{subreddit_name}")
    return len(rows)


def ingest_all(subreddits: list[str] = DEFAULT_SUBREDDITS, limit: int = 100) -> dict[str, int]:
    reddit = get_reddit_client()
    return {s: ingest_subreddit(reddit, s, limit) for s in subreddits}


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    print(ingest_all())
