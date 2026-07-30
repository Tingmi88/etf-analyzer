from psycopg2.extras import RealDictCursor


def search_dense(
    conn,
    query_embedding: list[float],
    ticker: str,
    top_k: int = 40,
) -> list[dict]:
    if not ticker:
        raise ValueError("ticker is required — retrieval without ticker filter is prohibited")
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""
            SELECT id, text,
                   1 - (embedding <=> %s::vector) AS score
            FROM chunks
            WHERE ticker = %s
              AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (query_embedding, ticker, query_embedding, top_k))
        return [dict(r) for r in cur.fetchall()]
