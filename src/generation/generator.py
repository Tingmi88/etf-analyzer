import os
import re
import anthropic

_CLIENT = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

_SYSTEM = """You are a precise ETF research assistant. Answer the question using ONLY the provided context chunks.

Rules:
1. Cite every factual claim with [CHUNK:<id>] immediately after the claim.
2. If the answer is not in the chunks, say "Not found in the provided context."
3. Do not hallucinate fund names, tickers, or numeric values.
4. Be concise."""


def generate_answer(question: str, ticker: str, chunks: list[dict]) -> dict:
    context = "\n\n".join(
        f"[CHUNK:{c['id']}] (ticker={ticker}, page={c.get('page_start', '?')})\n{c['text']}"
        for c in chunks
    )
    user_msg = f"Context:\n{context}\n\nQuestion: {question}"
    msg = _CLIENT.messages.create(
        model="claude-sonnet-5",
        max_tokens=512,
        # Grounded citation extraction — no reasoning needed. Sonnet 5 runs
        # adaptive thinking by default; disable it so thinking tokens don't
        # crowd out the answer within the 512-token budget.
        thinking={"type": "disabled"},
        system=_SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )
    answer = msg.content[0].text.strip()
    citations = [int(m) for m in re.findall(r"\[CHUNK:(\d+)\]", answer)]
    return {"answer": answer, "citations": citations}
