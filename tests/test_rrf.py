from retrieval.rrf import reciprocal_rank_fusion


def test_rrf_single_list():
    result = reciprocal_rank_fusion([[10, 20, 30]], k=60)
    ids = [r[0] for r in result]
    assert ids == [10, 20, 30]


def test_rrf_two_lists_agreement():
    # both lists rank 10 first → 10 should win
    result = reciprocal_rank_fusion([[10, 20], [10, 30]], k=60)
    assert result[0][0] == 10


def test_rrf_two_lists_disagreement():
    # list1: 10,20; list2: 20,10 — both get same RRF score, order deterministic
    result = reciprocal_rank_fusion([[10, 20], [20, 10]], k=60)
    assert {r[0] for r in result} == {10, 20}


def test_rrf_scores_descending():
    result = reciprocal_rank_fusion([[1, 2, 3], [1, 3, 2]], k=60)
    scores = [r[1] for r in result]
    assert scores == sorted(scores, reverse=True)


def test_rrf_k60_formula():
    # single doc at rank 1 in one list: score = 1/(60+1) = 1/61
    result = reciprocal_rank_fusion([[42]], k=60)
    assert abs(result[0][1] - 1 / 61) < 1e-9
