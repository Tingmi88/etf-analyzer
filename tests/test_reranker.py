import pytest
from retrieval.reranker import Reranker


@pytest.fixture(scope="module")
def reranker():
    return Reranker()


def test_reranker_reduces_to_top_k(reranker):
    chunks = [{"id": i, "text": f"text about fund expense ratio {i}"} for i in range(10)]
    result = reranker.rerank("expense ratio", chunks, top_k=3)
    assert len(result) == 3


def test_reranker_adds_score(reranker):
    chunks = [{"id": 1, "text": "VOO expense ratio is 0.03%"}]
    result = reranker.rerank("expense ratio", chunks, top_k=1)
    assert "rerank_score" in result[0]
    assert isinstance(result[0]["rerank_score"], float)


def test_reranker_scores_descending(reranker):
    chunks = [{"id": i, "text": f"chunk {i}"} for i in range(5)]
    result = reranker.rerank("expense ratio management fee", chunks, top_k=5)
    scores = [r["rerank_score"] for r in result]
    assert scores == sorted(scores, reverse=True)


def test_reranker_relevant_chunk_ranks_first(reranker):
    chunks = [
        {"id": 1, "text": "The sky is blue and cloudy today."},
        {"id": 2, "text": "VOO has an annual expense ratio of 0.03%."},
        {"id": 3, "text": "Real estate investment trusts pay dividends."},
    ]
    result = reranker.rerank("What is VOO's expense ratio?", chunks, top_k=3)
    assert result[0]["id"] == 2
