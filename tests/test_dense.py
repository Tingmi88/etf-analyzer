import pytest
from db.connection import get_conn
from embed.embedder import BGEEmbedder
from retrieval.dense import search_dense


@pytest.fixture(scope="module")
def embedder():
    return BGEEmbedder()


def test_dense_returns_results(embedder):
    q_vec = embedder.embed_query("expense ratio fees")
    with get_conn() as conn:
        results = search_dense(conn, q_vec, ticker="VOO", top_k=5)
    assert len(results) == 5


def test_dense_result_schema(embedder):
    q_vec = embedder.embed_query("risk factors")
    with get_conn() as conn:
        results = search_dense(conn, q_vec, ticker="QQQ", top_k=3)
    for r in results:
        assert "id" in r and "text" in r and "score" in r


def test_dense_ticker_filter_enforced(embedder):
    q_vec = embedder.embed_query("expense ratio")
    with get_conn() as conn:
        results = search_dense(conn, q_vec, ticker="VOO", top_k=40)
    # all returned chunks must belong to VOO
    ids = [r["id"] for r in results]
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM chunks WHERE id = ANY(%s) AND ticker != 'VOO'",
                (ids,)
            )
            assert cur.fetchone()[0] == 0


def test_dense_scores_descending(embedder):
    q_vec = embedder.embed_query("index fund")
    with get_conn() as conn:
        results = search_dense(conn, q_vec, ticker="AGG", top_k=10)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
