from eval.metrics import recall_at_k, mrr


def test_recall_perfect():
    results = [[1, 2, 3], [4, 5, 6]]
    relevant = [{1}, {4}]
    assert recall_at_k(results, relevant, k=1) == 1.0
    assert recall_at_k(results, relevant, k=3) == 1.0


def test_recall_miss():
    results = [[1, 2, 3]]
    relevant = [{99}]
    assert recall_at_k(results, relevant, k=3) == 0.0


def test_recall_partial():
    results = [[10, 20, 30], [40, 50, 60]]
    relevant = [{10}, {99}]
    assert recall_at_k(results, relevant, k=3) == 0.5


def test_mrr_first_rank():
    results = [[7, 8, 9]]
    relevant = [{7}]
    assert mrr(results, relevant) == 1.0


def test_mrr_second_rank():
    results = [[7, 8, 9]]
    relevant = [{8}]
    assert abs(mrr(results, relevant) - 0.5) < 1e-9


def test_mrr_miss():
    results = [[1, 2, 3]]
    relevant = [{99}]
    assert mrr(results, relevant) == 0.0
