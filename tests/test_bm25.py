import pytest
from retrieval.bm25 import BM25


@pytest.fixture
def fitted_bm25():
    bm25 = BM25()
    texts = [
        "expense ratio management fee annual cost",
        "NASDAQ one hundred technology growth index fund",
        "bond fixed income duration credit risk",
        "expense ratio total annual fund operating",
    ]
    ids = [10, 20, 30, 40]
    tickers = ["VOO", "QQQ", "AGG", "VOO"]
    bm25.fit(texts, ids, tickers)
    return bm25


def test_bm25_returns_results(fitted_bm25):
    results = fitted_bm25.search("expense ratio", "VOO", top_k=5)
    assert len(results) > 0


def test_bm25_ticker_filter(fitted_bm25):
    results = fitted_bm25.search("expense ratio", "VOO", top_k=10)
    returned_ids = [r[0] for r in results]
    assert 30 not in returned_ids  # chunk 30 is AGG, not VOO


def test_bm25_exact_term_ranks_first(fitted_bm25):
    results = fitted_bm25.search("NASDAQ one hundred", "QQQ", top_k=5)
    assert results[0][0] == 20  # chunk 20 is the NASDAQ text


def test_bm25_scores_descending(fitted_bm25):
    results = fitted_bm25.search("expense ratio fund", "VOO", top_k=5)
    scores = [r[1] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_bm25_no_match_returns_empty(fitted_bm25):
    results = fitted_bm25.search("zzz nonexistent term xyz", "VOO", top_k=5)
    assert results == []
