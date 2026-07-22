import pytest
from db.connection import get_conn
from embed.embedder import BGEEmbedder
from retrieval.dense import search_dense


@pytest.fixture(scope="module")
def embedder():
    return BGEEmbedder()


def test_no_cross_fund_contamination(embedder):
    q_vec = embedder.embed_query("expense ratio management fee")
    with get_conn() as conn:
        results = search_dense(conn, q_vec, ticker="JEPI", top_k=40)
    chunk_ids = [r["id"] for r in results]
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT ticker FROM chunks WHERE id = ANY(%s)",
                (chunk_ids,)
            )
            tickers = {r[0] for r in cur.fetchall()}
    assert tickers == {"JEPI"}, f"Cross-fund contamination: {tickers}"


def test_empty_ticker_raises():
    from embed.embedder import BGEEmbedder
    emb = BGEEmbedder()
    q_vec = emb.embed_query("test")
    with get_conn() as conn:
        with pytest.raises(ValueError, match="ticker"):
            search_dense(conn, q_vec, ticker="", top_k=5)
