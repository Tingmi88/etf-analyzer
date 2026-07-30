from db.connection import get_conn

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS funds (
    ticker         TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    issuer         TEXT,
    cik            TEXT,
    inception_date DATE,
    index_tracked  TEXT,
    is_active      BOOLEAN DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS fund_metrics (
    id         SERIAL PRIMARY KEY,
    ticker     TEXT REFERENCES funds(ticker),
    metric     TEXT NOT NULL,
    value      NUMERIC NOT NULL,
    unit       TEXT,
    as_of      DATE,
    source_url TEXT,
    UNIQUE (ticker, metric, as_of)
);

CREATE TABLE IF NOT EXISTS holdings (
    id            SERIAL PRIMARY KEY,
    ticker        TEXT REFERENCES funds(ticker),
    as_of         DATE NOT NULL,
    cusip         TEXT,
    security_name TEXT,
    weight_pct    NUMERIC,
    market_value  NUMERIC,
    shares        NUMERIC,
    asset_class   TEXT,
    UNIQUE (ticker, as_of, cusip)
);

CREATE TABLE IF NOT EXISTS documents (
    id          SERIAL PRIMARY KEY,
    ticker      TEXT REFERENCES funds(ticker),
    doc_type    TEXT,
    source_path TEXT NOT NULL,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id),
    ticker      TEXT NOT NULL,
    section     TEXT,
    page_start  INTEGER,
    page_end    INTEGER,
    text            TEXT NOT NULL,
    contextual_text TEXT,
    embedding       vector(768),
    bm25_tokens     TSVECTOR
);

CREATE INDEX IF NOT EXISTS chunks_ticker_idx ON chunks (ticker);
CREATE INDEX IF NOT EXISTS chunks_bm25_idx ON chunks USING GIN (bm25_tokens);
"""
# IVFFlat index on embedding is created AFTER data is inserted (requires rows to exist)
# See indexer.py build_ivfflat_index()


def migrate():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(_SCHEMA)
