import re
import pdfplumber
from db.connection import get_conn

PROSPECTUS_MAP = {
    "VOO": "data/raw/prospectus/voo.pdf",
    "QQQ": "data/raw/prospectus/qqq.pdf",
    "AGG": "data/raw/prospectus/ishares.pdf",
    "JEPI": "data/raw/prospectus/jepi.pdf",
    "VNQ": "data/raw/prospectus/vnq.pdf",
}

# Passage sizing. BGE bi-encoder and cross-encoder both cap at 512 tokens; a
# passage that exceeds that is silently truncated, so we pack well under it.
# Smaller passages also give the reranker a focused unit to score.
TARGET_TOKENS = 256
MAX_TOKENS = 400
OVERLAP_TOKENS = 40

# ---------------------------------------------------------------------------
# Fund attribution for the two COMBINED prospectuses.
#
# ishares.pdf holds 9 iShares bond funds; jepi.pdf holds 9 JPMorgan funds. Each
# combined PDF contains exactly ONE of our five targets (AGG / JEPI), so
# attribution reduces to "keep the target's pages, drop the rest." Signatures
# are matched against a whitespace-stripped, lowercased view of the page header
# so PDF line-wraps and kerning ("iSharesCoreU.S.Aggregate") don't defeat them.
#
# The masking trick in _detect_fund handles the trap that 'equitypremiumincome'
# is a substring of 'nasdaqequitypremiumincome' (JEPI vs JEPQ): non-target
# signatures are blanked out of the text BEFORE the target signature is tested.
# ---------------------------------------------------------------------------

COMBINED_SPECS = {
    "AGG": {
        "target": "AGG",
        "target_sigs": ["coreu.s.aggregatebond"],
        "nontarget_sigs": [
            "broadusdfloatingrateloan",
            "core5-10yearusdbond",
            "core10+yearusdbond",
            "esgadvanceduniversalusdbond",
            "esgawareu.s.aggregatebond",
            "intermediategovernment/creditbond",
            "government/creditbond",
            "totalusdfixedincomemarket",
        ],
        "shared_start": r"more (information |on )?about the funds",
    },
    "JEPI": {
        "target": "JEPI",
        "target_sigs": ["equitypremiumincome"],
        "nontarget_sigs": [
            "nasdaqequitypremiumincome",
            "activegrowth",
            "activevalue",
            "fundamentaldatasciencelargecore",
            "fundamentaldatasciencemidcore",
            "fundamentaldatasciencesmallcore",
            "u.s.researchenhancedlargecap",
            "u.s.researchenhancedequity",
            "u.s.techleaders",
        ],
        "shared_start": r"more about the funds",
    },
}

_HEADER_SCAN_CHARS = 600


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text[:_HEADER_SCAN_CHARS]).lower()


def _detect_fund(text: str, spec: dict) -> str | None:
    """Classify a page's header as the target fund, a non-target fund, or neither.

    Returns 'TARGET', 'OTHER', or None (no fund identity on the page).
    """
    norm = _norm(text)
    has_nontarget = any(s in norm for s in spec["nontarget_sigs"])
    masked = norm
    for s in spec["nontarget_sigs"]:
        masked = masked.replace(s, "#")
    has_target = any(s in masked for s in spec["target_sigs"])
    if has_target:
        return "TARGET"
    if has_nontarget:
        return "OTHER"
    return None


def _attribute_keep(page_texts: list[str], spec: dict) -> list[bool]:
    """For each page in order, decide whether to keep it for the target fund.

    Pages with an explicit target header are kept; pages with a non-target
    header are dropped; header-less pages inherit the last seen fund. Once the
    shared region begins ("More About the Funds"), header-less pages default to
    the target (shared boilerplate applies to it), while pages that still name a
    non-target fund (e.g. that fund's Financial Highlights) are dropped.
    """
    shared_re = re.compile(spec["shared_start"], re.I)
    keep, current, shared = [], None, False
    for text in page_texts:
        if shared_re.search(text[:200]):
            shared = True
        sig = _detect_fund(text, spec)
        if sig is not None:
            current = sig
        if shared:
            fund = sig if sig is not None else "TARGET"
        else:
            fund = current if current is not None else "TARGET"
        keep.append(fund != "OTHER")
    return keep


# ---------------------------------------------------------------------------
# Passage splitting.
# ---------------------------------------------------------------------------

_TOKENIZER = None


def _tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        # The BGE embedder's own tokenizer — chunk budgets are model-specific.
        _TOKENIZER = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
    return _TOKENIZER


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False))


def _split_to_budget(text: str) -> list[str]:
    """Guarantee every returned piece is <= MAX_TOKENS on the real string.

    decode(ids) is not the inverse of encode(text) — a 400-id window can
    re-tokenize to more than 400 tokens after decoding — so we verify each piece
    against the tokenizer and shrink the window until it actually fits.
    """
    if count_tokens(text) <= MAX_TOKENS:
        return [text]
    tok = _tokenizer()
    ids = tok.encode(text, add_special_tokens=False)
    pieces: list[str] = []
    i, window = 0, MAX_TOKENS
    while i < len(ids):
        piece = tok.decode(ids[i:i + window]).strip()
        if count_tokens(piece) > MAX_TOKENS and window > 50:
            window -= 40  # retry the same start with a smaller window
            continue
        if piece:
            pieces.append(piece)
        i += window
        window = MAX_TOKENS
    return pieces


def _tail_overlap(sentences: list[str]) -> tuple[list[str], int]:
    """Trailing sentences summing to <= OVERLAP_TOKENS, for cross-passage overlap."""
    if len(sentences) <= 1:
        return [], 0
    tail, total = [], 0
    for s in reversed(sentences):
        t = count_tokens(s)
        if total + t > OVERLAP_TOKENS and tail:
            break
        tail.insert(0, s)
        total += t
        if total >= OVERLAP_TOKENS:
            break
    # never carry the entire passage forward
    if len(tail) >= len(sentences):
        tail = tail[1:]
        total = count_tokens(" ".join(tail)) if tail else 0
    return tail, total


def _split_passages(text: str) -> list[str]:
    norm = " ".join(text.split())
    if not norm:
        return []
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", norm) if s]

    # Pack whole sentences up to TARGET_TOKENS, carrying a small overlap forward.
    passages: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for s in sentences:
        st = count_tokens(s)
        if cur and cur_tok + st > TARGET_TOKENS:
            passages.append(" ".join(cur))
            cur, cur_tok = _tail_overlap(cur)
        cur.append(s)
        cur_tok += st
    if cur:
        passages.append(" ".join(cur))

    # Final safety net: enforce MAX_TOKENS on the actual passage strings.
    out: list[str] = []
    for p in passages:
        out.extend(_split_to_budget(p))
    return [p for p in out if p.strip()]


# ---------------------------------------------------------------------------
# Section heading + document bookkeeping (unchanged behaviour).
# ---------------------------------------------------------------------------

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
        raw_pages = []
        for i, page in enumerate(pdf.pages, start=1):
            # x_tolerance=2: Vanguard/iShares PDFs encode word gaps as kerning
            # without space glyphs; default tolerance 3 misses them.
            text = (page.extract_text(x_tolerance=2) or "").strip()
            raw_pages.append((i, text))

    spec = COMBINED_SPECS.get(ticker)
    if spec is not None:
        keep_flags = _attribute_keep([t for _, t in raw_pages], spec)
    else:
        keep_flags = [True] * len(raw_pages)

    with get_conn() as conn:
        with conn.cursor() as cur:
            doc_id = _get_or_create_document(cur, ticker, pdf_path)
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
            for (page_num, text), keep in zip(raw_pages, keep_flags):
                if not keep or not text:
                    continue
                section = _extract_section(text)
                for passage in _split_passages(text):
                    if not passage.strip():
                        continue
                    cur.execute("""
                        INSERT INTO chunks (document_id, ticker, section, page_start, page_end, text)
                        VALUES (%s, %s, %s, %s, %s, %s)
                    """, (doc_id, ticker, section, page_num, page_num, passage))


def chunk_all_prospectuses() -> None:
    for ticker, path in PROSPECTUS_MAP.items():
        chunk_prospectus(ticker, path)
