from db.connection import get_conn
from embed.embedder import BGEEmbedder
from retrieval.dense import search_dense
from retrieval.bm25 import BM25
from retrieval.rrf import reciprocal_rank_fusion
from retrieval.reranker import Reranker


class Retriever:
    def __init__(self, dense_top_k: int = 40, bm25_top_k: int = 40, rrf_k: int = 60):
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k
        self._embedder = BGEEmbedder()
        self._bm25 = BM25()
        self._reranker = Reranker()
        self._chunk_map: dict[int, str] = {}
        self._fit_bm25()

    def _fit_bm25(self) -> None:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id, text, ticker FROM chunks ORDER BY id")
                rows = cur.fetchall()
        ids = [r[0] for r in rows]
        texts = [r[1] for r in rows]
        tickers = [r[2] for r in rows]
        self._bm25.fit(texts, ids, tickers)
        self._chunk_map = {r[0]: r[1] for r in rows}

    def retrieve(self, question: str, ticker: str, top_k: int = 6) -> list[dict]:
        q_vec = self._embedder.embed_query(question)

        with get_conn() as conn:
            dense_results = search_dense(conn, q_vec, ticker=ticker, top_k=self.dense_top_k)
        dense_ids = [r["id"] for r in dense_results]

        bm25_results = self._bm25.search(question, ticker=ticker, top_k=self.bm25_top_k)
        bm25_ids = [r[0] for r in bm25_results]

        fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=self.rrf_k)

        candidates = [
            {"id": chunk_id, "text": self._chunk_map[chunk_id], "rrf_score": score}
            for chunk_id, score in fused
            if chunk_id in self._chunk_map
        ]

        return self._reranker.rerank(question, candidates, top_k=top_k)
