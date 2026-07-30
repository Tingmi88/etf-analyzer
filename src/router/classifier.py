import os
import anthropic

_CLIENT = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

_SYSTEM = """You classify ETF research questions into one of three routes.

Routes:
- structured: answerable by SQL lookup of numeric facts (expense ratios, fees, inception dates, AUM, top holdings by weight)
- unstructured: requires reading prospectus text (strategy, risks, fund structure, investment objectives, descriptions)
- both: requires both SQL facts AND prospectus text

Reply with exactly one word: structured, unstructured, or both."""


def classify_query(question: str) -> str:
    msg = _CLIENT.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=10,
        system=_SYSTEM,
        messages=[{"role": "user", "content": question}],
    )
    route = msg.content[0].text.strip().lower()
    if route not in ("structured", "unstructured", "both"):
        return "unstructured"
    return route
