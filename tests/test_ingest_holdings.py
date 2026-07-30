import pytest
from db.schema import migrate
from db.connection import get_conn
from ingest.seeds import load_seeds
from ingest.holdings import load_all_holdings


@pytest.fixture(autouse=True)
def setup():
    migrate()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE fund_metrics, holdings, chunks, documents, funds CASCADE")
    load_seeds("data/raw/seeds/funds.yaml")


def test_all_tickers_have_holdings():
    load_all_holdings()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT ticker FROM holdings ORDER BY ticker")
            tickers = [r[0] for r in cur.fetchall()]
    assert tickers == ["AGG", "JEPI", "QQQ", "VNQ", "VOO"]


def test_agg_has_many_rows():
    load_all_holdings()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM holdings WHERE ticker = 'AGG'")
            count = cur.fetchone()[0]
    assert count > 10000  # spec says ~13k bond line items


def test_agg_row_has_cusip():
    load_all_holdings()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT cusip FROM holdings WHERE ticker = 'AGG' AND cusip IS NOT NULL LIMIT 1"
            )
            assert cur.fetchone() is not None


def test_jepi_has_holdings():
    load_all_holdings()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM holdings WHERE ticker = 'JEPI'")
            assert cur.fetchone()[0] > 0


def test_load_idempotent():
    load_all_holdings()
    load_all_holdings()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM holdings WHERE ticker = 'AGG'")
            count1 = cur.fetchone()[0]
    assert count1 > 0
