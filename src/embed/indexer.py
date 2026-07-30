from db.connection import get_conn
from embed.embedder import BGEEmbedder

BATCH_SIZE = 64


def embed_all_chunks(embedder: BGEEmbedder | None = None) -> None:
    if embedder is None:
        embedder = BGEEmbedder()

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id")
            rows = cur.fetchall()

    ids = [r[0] for r in rows]
    texts = [r[1] for r in rows]

    for i in range(0, len(ids), BATCH_SIZE):
        batch_ids = ids[i:i + BATCH_SIZE]
        batch_texts = texts[i:i + BATCH_SIZE]
        vecs = embedder.embed_passages(batch_texts)
        with get_conn() as conn:
            with conn.cursor() as cur:
                for chunk_id, vec in zip(batch_ids, vecs):
                    cur.execute(
                        "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                        (vec, chunk_id),
                    )
        print(f"  embedded {i + len(batch_ids)}/{len(ids)} chunks")


def build_ivfflat_index() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DROP INDEX IF EXISTS chunks_embedding_idx")
            cur.execute("""
                CREATE INDEX chunks_embedding_idx
                ON chunks USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100)
            """)
    print("IVFFlat index built.")
