import os
import anthropic
from db.connection import get_conn
from embed.embedder import BGEEmbedder

_CLIENT = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

_SYSTEM = "You situate a passage within its source document. Reply with one brief sentence (<=40 words) of context. No preamble."

_DOC_SUMMARIES = {
    "VOO": "Vanguard S&P 500 ETF prospectus — passive index fund tracking the S&P 500.",
    "QQQ": "Invesco QQQ Trust prospectus — unit investment trust tracking the NASDAQ-100 Index.",
    "AGG": "iShares Core US Aggregate Bond ETF prospectus — broad US investment-grade bond index.",
    "JEPI": "JPMorgan Equity Premium Income ETF prospectus — actively managed equity income with options overlay.",
    "VNQ": "Vanguard Real Estate ETF prospectus — index fund tracking US real estate investment trusts.",
}


def _generate_context(doc_summary: str, chunk_text: str) -> str:
    prompt = f"Document: {doc_summary}\n\nPassage:\n{chunk_text[:500]}"
    msg = _CLIENT.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=80,
        system=_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


def build_contextual_embeddings(batch_size: int = 32) -> None:
    embedder = BGEEmbedder()

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, ticker, text FROM chunks
                WHERE contextual_text IS NULL
                ORDER BY id
            """)
            rows = cur.fetchall()

    print(f"Generating context for {len(rows)} chunks...")
    for i, (chunk_id, ticker, text) in enumerate(rows):
        summary = _DOC_SUMMARIES.get(ticker, f"{ticker} ETF prospectus.")
        context = _generate_context(summary, text)
        contextual_text = f"{context}\n\n{text}"

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE chunks SET contextual_text = %s WHERE id = %s",
                    (contextual_text, chunk_id),
                )
        if (i + 1) % 50 == 0:
            print(f"  context {i + 1}/{len(rows)}")

    print("Re-embedding with contextual text...")
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, contextual_text FROM chunks WHERE contextual_text IS NOT NULL ORDER BY id")
            to_embed = cur.fetchall()

    ids = [r[0] for r in to_embed]
    texts = [r[1] for r in to_embed]

    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i + batch_size]
        batch_texts = texts[i:i + batch_size]
        vecs = embedder.embed_passages(batch_texts)
        with get_conn() as conn:
            with conn.cursor() as cur:
                for chunk_id, vec in zip(batch_ids, vecs):
                    cur.execute(
                        "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                        (vec, chunk_id),
                    )
        print(f"  re-embedded {i + len(batch_ids)}/{len(ids)}")

    print("Rebuilding IVFFlat index...")
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DROP INDEX IF EXISTS chunks_embedding_idx")
            cur.execute("""
                CREATE INDEX chunks_embedding_idx
                ON chunks USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100)
            """)
    print("Done.")
