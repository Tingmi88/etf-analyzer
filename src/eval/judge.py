import os
import anthropic

_CLIENT = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

_SYSTEM = """You are a strict grader for ETF research answers.

Score:
2 = correct and complete
1 = partially correct (right concept, wrong detail or missing info)
0 = incorrect or hallucinated

Reply with a single digit: 0, 1, or 2."""


def grade_answer(question: str, expected: str, actual: str) -> int:
    prompt = f"Question: {question}\nExpected: {expected}\nActual: {actual}"
    msg = _CLIENT.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=5,
        system=_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        return int(msg.content[0].text.strip()[0])
    except (ValueError, IndexError):
        return 0
