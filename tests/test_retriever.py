import pytest
from retrieval.retriever import Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_retriever_returns_chunks(retriever):
    results = retriever.retrieve("expense ratio annual fee", "VOO", top_k=6)
    assert 1 <= len(results) <= 6


def test_retriever_result_schema(retriever):
    results = retriever.retrieve("investment strategy", "JEPI", top_k=3)
    for r in results:
        assert "id" in r and "text" in r and "rrf_score" in r


def test_retriever_ticker_filter(retriever):
    results = retriever.retrieve("bond duration credit", "AGG", top_k=6)
    with __import__("db.connection", fromlist=["get_conn"]).get_conn() as conn:
        with conn.cursor() as cur:
            ids = [r["id"] for r in results]
            cur.execute(
                "SELECT DISTINCT ticker FROM chunks WHERE id = ANY(%s)", (ids,)
            )
            tickers = {r[0] for r in cur.fetchall()}
    assert tickers == {"AGG"}
