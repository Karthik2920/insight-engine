"""FinBERT-based sentiment analysis on news + Reddit text."""
import os
from typing import Literal

import mlflow
import pandas as pd
import torch
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from warehouse.db import get_connection, query

MODEL_NAME = "ProsusAI/finbert"  # finance-domain BERT, ~440 MB
_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        logger.info(f"Loading {MODEL_NAME} ...")
        device = 0 if torch.cuda.is_available() else -1
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _pipeline = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
            truncation=True,
            max_length=512,
        )
        logger.success("FinBERT loaded")
    return _pipeline


def _score_to_label(label: str) -> Literal["positive", "negative", "neutral"]:
    mapping = {"positive": "positive", "negative": "negative", "neutral": "neutral"}
    return mapping.get(label.lower(), "neutral")


def _run_on_batch(texts: list[str], batch_size: int = 32) -> list[dict]:
    pipe = _get_pipeline()
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        out = pipe(batch)
        results.extend(out)
    return results


def run_sentiment_analysis() -> dict[str, int]:
    counts = {"news": 0, "reddit": 0}

    # ── News articles without sentiment ──────────────────────────────────────
    news_df = query("""
        SELECT article_id, title, description
        FROM news_articles
        WHERE sentiment_score IS NULL
        LIMIT 500
    """)

    if not news_df.empty:
        texts = (news_df["title"].fillna("") + " " + news_df["description"].fillna("")).tolist()
        preds = _run_on_batch(texts)

        with get_connection() as con:
            for i, row in news_df.iterrows():
                p = preds[i]
                con.execute("""
                    UPDATE news_articles
                    SET sentiment_score = ?, sentiment_label = ?
                    WHERE article_id = ?
                """, [p["score"], _score_to_label(p["label"]), row["article_id"]])
            con.commit()

        counts["news"] = len(news_df)
        logger.success(f"Scored {len(news_df)} news articles")

    # ── Reddit posts without sentiment ────────────────────────────────────────
    reddit_df = query("""
        SELECT post_id, title, selftext
        FROM reddit_posts
        WHERE sentiment_score IS NULL
        LIMIT 500
    """)

    if not reddit_df.empty:
        texts = (reddit_df["title"].fillna("") + " " + reddit_df["selftext"].fillna("")).tolist()
        preds = _run_on_batch(texts)

        with get_connection() as con:
            for i, row in reddit_df.iterrows():
                p = preds[i]
                con.execute("""
                    UPDATE reddit_posts
                    SET sentiment_score = ?, sentiment_label = ?
                    WHERE post_id = ?
                """, [p["score"], _score_to_label(p["label"]), row["post_id"]])
            con.commit()

        counts["reddit"] = len(reddit_df)
        logger.success(f"Scored {len(reddit_df)} Reddit posts")

    with mlflow.start_run(run_name="sentiment_analysis"):
        mlflow.log_metrics(counts)

    return counts


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    print(run_sentiment_analysis())
