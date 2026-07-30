import pytest
from db.schema import migrate
from db.connection import get_conn
from ingest.seeds import load_seeds

YAML_PATH = "data/raw/seeds/funds.yaml"


@pytest.fixture(autouse=True)
def fresh_schema():
    migrate()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE fund_metrics, holdings, chunks, documents, funds CASCADE")


def test_load_seeds_inserts_all_funds():
    load_seeds(YAML_PATH)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT ticker FROM funds ORDER BY ticker")
            tickers = [r[0] for r in cur.fetchall()]
    assert tickers == ["AGG", "JEPI", "QQQ", "VNQ", "VOO"]


def test_load_seeds_inserts_expense_ratios():
    load_seeds(YAML_PATH)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT ticker, value FROM fund_metrics WHERE metric = 'expense_ratio' ORDER BY ticker"
            )
            rows = {r[0]: float(r[1]) for r in cur.fetchall()}
    assert rows == {"AGG": 0.03, "JEPI": 0.35, "QQQ": 0.18, "VNQ": 0.13, "VOO": 0.03}


def test_load_seeds_idempotent():
    load_seeds(YAML_PATH)
    load_seeds(YAML_PATH)  # second call must not raise or duplicate
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM funds")
            assert cur.fetchone()[0] == 5
