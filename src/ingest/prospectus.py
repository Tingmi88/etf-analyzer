import pdfplumber
from db.connection import get_conn

PROSPECTUS_MAP = {
    "VOO": "data/raw/prospectus/voo.pdf",
    "QQQ": "data/raw/prospectus/qqq.pdf",
    "AGG": "data/raw/prospectus/ishares.pdf",
    "JEPI": "data/raw/prospectus/jepi.pdf",
    "VNQ": "data/raw/prospectus/vnq.pdf",
}


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and stripped == stripped.upper() and len(stripped) <= 60


def _extract_section(text: str) -> str | None:
    for line in text.splitlines()[:5]:
        if _looks_like_heading(line):
            return line.strip()
    return None


def _get_or_create_document(cur, ticker: str, source_path: str) -> int:
    cur.execute(
        "SELECT id FROM documents WHERE ticker = %s AND source_path = %s",
        (ticker, source_path),
    )
    row = cur.fetchone()
    if row:
        return row[0]
    cur.execute(
        "INSERT INTO documents (ticker, doc_type, source_path) VALUES (%s, %s, %s) RETURNING id",
        (ticker, "prospectus", source_path),
    )
    return cur.fetchone()[0]


def chunk_prospectus(ticker: str, pdf_path: str) -> None:
    with pdfplumber.open(pdf_path) as pdf:
        pages = []
        for i, page in enumerate(pdf.pages, start=1):
            # x_tolerance=2: Vanguard/iShares PDFs encode word gaps as kerning
            # without space glyphs; default tolerance 3 misses them and
            # produces "wordgluedtogether" text.
            text = page.extract_text(x_tolerance=2) or ""
            text = text.strip()
            if not text:
                continue
            pages.append((i, text))

    with get_conn() as conn:
        with conn.cursor() as cur:
            doc_id = _get_or_create_document(cur, ticker, pdf_path)
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
            for page_num, text in pages:
                section = _extract_section(text)
                cur.execute("""
                    INSERT INTO chunks (document_id, ticker, section, page_start, page_end, text)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """, (doc_id, ticker, section, page_num, page_num, text))


def chunk_all_prospectuses() -> None:
    for ticker, path in PROSPECTUS_MAP.items():
        chunk_prospectus(ticker, path)
