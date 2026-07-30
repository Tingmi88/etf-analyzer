import json
import re
from db.connection import get_conn
from eval.metrics import recall_at_k, mrr

GOLDSET_PATH = "data/eval/goldset.json"


def _keyword_pattern(keyword: str) -> str:
    r"""Build a Postgres regex for one goldset keyword.

    Anchored at a word start (\y) rather than matched as a bare substring: an
    unanchored 'AGG' also matches 'EAGG' and 'AGGREGATE', which silently labelled
    other funds' chunks as relevant. Deliberately NOT anchored at the end, because
    keywords are stems -- the corpus contains 'Expenses1' (a footnote marker glued
    on during PDF extraction), which a full word match would miss.

    Phrase tokens are joined with \s+ since PDF text wraps mid-phrase, so a literal
    space fails to match 'unit investment\ntrust'.
    """
    return r"\y" + r"\s+".join(re.escape(tok) for tok in keyword.split())


def _find_relevant_chunks(conn, ticker: str, keywords: list[str]) -> set[int]:
    if not keywords:
        return set()
    with conn.cursor() as cur:
        query = (
            "SELECT id FROM chunks WHERE ticker = %s AND "
            + " AND ".join(["text ~* %s"] * len(keywords))
        )
        cur.execute(query, [ticker] + [_keyword_pattern(kw) for kw in keywords])
        return {r[0] for r in cur.fetchall()}


def run_eval(retrieve_fn, label: str) -> dict:
    with open(GOLDSET_PATH) as f:
        goldset = json.load(f)

    unstructured = [q for q in goldset if q["route"] == "unstructured"]

    all_results = []
    all_relevant = []

    with get_conn() as conn:
        for q in unstructured:
            ranked_ids = retrieve_fn(q["question"], q["ticker"])
            relevant = _find_relevant_chunks(conn, q["ticker"], q["expected_keywords"])
            all_results.append(ranked_ids)
            all_relevant.append(relevant)

    metrics = {
        "recall@1":  recall_at_k(all_results, all_relevant, k=1),
        "recall@3":  recall_at_k(all_results, all_relevant, k=3),
        "recall@5":  recall_at_k(all_results, all_relevant, k=5),
        "recall@10": recall_at_k(all_results, all_relevant, k=10),
        "mrr":       mrr(all_results, all_relevant),
    }

    print(f"\n=== Eval: {label} (n={len(unstructured)}) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")

    return metrics
