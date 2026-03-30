-- ── Stock prices ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS stock_prices (
    ticker      VARCHAR NOT NULL,
    ts          TIMESTAMPTZ NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    volume      BIGINT,
    PRIMARY KEY (ticker, ts)
);

-- ── News articles ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS news_articles (
    article_id      VARCHAR PRIMARY KEY,
    source          VARCHAR,
    title           TEXT NOT NULL,
    description     TEXT,
    url             VARCHAR,
    published_at    TIMESTAMPTZ,
    fetched_at      TIMESTAMPTZ DEFAULT now(),
    sentiment_score DOUBLE,      -- filled by ML model
    sentiment_label VARCHAR      -- positive / negative / neutral
);

-- ── Reddit posts ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS reddit_posts (
    post_id         VARCHAR PRIMARY KEY,
    subreddit       VARCHAR,
    title           TEXT,
    selftext        TEXT,
    score           INTEGER,
    num_comments    INTEGER,
    created_utc     TIMESTAMPTZ,
    fetched_at      TIMESTAMPTZ DEFAULT now(),
    sentiment_score DOUBLE,
    sentiment_label VARCHAR
);

-- ── Anomaly events ───────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS anomaly_events (
    id              VARCHAR PRIMARY KEY,
    ticker          VARCHAR,
    ts              TIMESTAMPTZ,
    anomaly_score   DOUBLE,
    is_anomaly      BOOLEAN,
    method          VARCHAR,     -- e.g. 'isolation_forest'
    detected_at     TIMESTAMPTZ DEFAULT now()
);

-- ── Forecasts ────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS forecasts (
    id              VARCHAR PRIMARY KEY,
    ticker          VARCHAR,
    forecast_date   DATE,
    predicted_close DOUBLE,
    lower_bound     DOUBLE,
    upper_bound     DOUBLE,
    model_version   VARCHAR,
    created_at      TIMESTAMPTZ DEFAULT now()
);

-- ── Agent conversation log ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS agent_conversations (
    id              VARCHAR PRIMARY KEY,
    session_id      VARCHAR,
    role            VARCHAR,     -- 'user' | 'assistant'
    content         TEXT,
    tool_calls      JSON,
    ts              TIMESTAMPTZ DEFAULT now()
);
