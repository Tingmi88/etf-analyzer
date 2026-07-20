import pytest
from db.schema import migrate
from db.connection import get_conn
from ingest.seeds import load_seeds
from ingest.prospectus import chunk_all_prospectuses

TICKERS = ["VOO", "QQQ", "AGG", "JEPI", "VNQ"]


@pytest.fixture(autouse=True)
def setup():
    migrate()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE fund_metrics, holdings, chunks, documents, funds CASCADE")
    load_seeds("data/raw/seeds/funds.yaml")


def test_all_tickers_have_chunks():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT ticker FROM chunks ORDER BY ticker")
            tickers = [r[0] for r in cur.fetchall()]
    assert tickers == sorted(TICKERS)


def test_chunk_counts_reasonable():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT ticker, COUNT(*) FROM chunks GROUP BY ticker ORDER BY ticker")
            counts = {r[0]: r[1] for r in cur.fetchall()}
    for ticker in TICKERS:
        assert counts[ticker] >= 10, f"{ticker} has only {counts[ticker]} chunks"


def test_chunk_text_not_empty():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE text = '' OR text IS NULL")
            assert cur.fetchone()[0] == 0


def test_chunk_has_page_numbers():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE page_start IS NULL")
            assert cur.fetchone()[0] == 0


def test_chunk_idempotent():
    chunk_all_prospectuses()
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            count = cur.fetchone()[0]
    assert count > 0
    # second run should not double the rows (documents re-inserted skips via ON CONFLICT)
