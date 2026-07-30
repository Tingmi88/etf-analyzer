import pytest
from retrieval.retriever import Retriever
from generation.generator import generate_answer
from eval.judge import grade_answer


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_generate_returns_answer_and_citations(retriever):
    chunks = retriever.retrieve("What is the expense ratio of VOO?", "VOO")
    result = generate_answer("What is the expense ratio of VOO?", "VOO", chunks)
    assert "answer" in result
    assert "citations" in result
    assert isinstance(result["answer"], str) and len(result["answer"]) > 10
    assert isinstance(result["citations"], list)


def test_generate_answer_contains_key_fact(retriever):
    chunks = retriever.retrieve("What is VOO expense ratio?", "VOO")
    result = generate_answer("What is VOO's expense ratio?", "VOO", chunks)
    assert "0.03" in result["answer"]


def test_citations_are_valid_chunk_ids(retriever):
    chunks = retriever.retrieve("investment strategy JEPI", "JEPI")
    chunk_ids = {c["id"] for c in chunks}
    result = generate_answer("What is JEPI's investment strategy?", "JEPI", chunks)
    for cited_id in result["citations"]:
        assert cited_id in chunk_ids, f"Cited chunk {cited_id} not in retrieved set"


def test_judge_scores_correct_answer():
    score = grade_answer(
        question="What is VOO's expense ratio?",
        expected="0.03%",
        actual="VOO has an expense ratio of 0.03% per year.",
    )
    assert score >= 1


def test_judge_scores_wrong_answer():
    score = grade_answer(
        question="What is VOO's expense ratio?",
        expected="0.03%",
        actual="VOO has an expense ratio of 1.5%.",
    )
    assert score == 0
