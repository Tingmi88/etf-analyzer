from db.connection import get_conn
from db.schema import migrate


def test_migrate_creates_tables():
    migrate()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'public'
            """)
            tables = {r[0] for r in cur.fetchall()}
    expected = {'funds', 'fund_metrics', 'holdings', 'documents', 'chunks'}
    assert expected.issubset(tables)


def test_vector_extension_active():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            assert cur.fetchone() is not None
