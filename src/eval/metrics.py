def recall_at_k(
    results: list[list[int]],
    relevant: list[set[int]],
    k: int,
) -> float:
    assert len(results) == len(relevant)
    if not results:
        return 0.0
    hits = sum(
        1 for res, rel in zip(results, relevant)
        if rel and bool(rel & set(res[:k]))
    )
    return hits / len(results)


def mrr(
    results: list[list[int]],
    relevant: list[set[int]],
) -> float:
    assert len(results) == len(relevant)
    if not results:
        return 0.0
    rr_sum = 0.0
    for res, rel in zip(results, relevant):
        if not rel:
            continue
        for rank, chunk_id in enumerate(res, start=1):
            if chunk_id in rel:
                rr_sum += 1.0 / rank
                break
    return rr_sum / len(results)
