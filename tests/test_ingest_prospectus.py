import pytest
from db.schema import migrate
from db.connection import get_conn
from ingest.seeds import load_seeds
from ingest.prospectus import (
    chunk_all_prospectuses,
    MAX_TOKENS,
    count_tokens,
    _detect_fund,
    _attribute_keep,
    COMBINED_SPECS,
)

TICKERS = ["VOO", "QQQ", "AGG", "JEPI", "VNQ"]


@pytest.fixture(autouse=True)
def setup():
    migrate()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE fund_metrics, holdings, chunks, documents, funds CASCADE")
    load_seeds("data/raw/seeds/funds.yaml")


# ---------------------------------------------------------------------------
# Pure-function attribution tests (no DB, no PDF) — the interesting logic.
# ---------------------------------------------------------------------------

def test_detect_target_ishares_header():
    spec = COMBINED_SPECS["AGG"]
    assert _detect_fund("® iSHARES CORE U.S. AGGREGATE BOND ETF AGG | NYSE Arca", spec) == "TARGET"


def test_detect_nontarget_ishares_header():
    spec = COMBINED_SPECS["AGG"]
    assert _detect_fund("® iSHARES ESG AWARE U.S. AGGREGATE BOND ETF EAGG | NYSE Arca", spec) == "OTHER"


def test_detect_target_jepi_header():
    spec = COMBINED_SPECS["JEPI"]
    assert _detect_fund("JPMorgan Equity Premium Income ETF Ticker: JEPI", spec) == "TARGET"


def test_detect_jepq_is_not_jepi():
    # The trap: 'Equity Premium Income' is a substring of 'Nasdaq Equity Premium
    # Income'. Masking the non-target signature first must prevent a false match.
    spec = COMBINED_SPECS["JEPI"]
    assert _detect_fund("JPMorgan Nasdaq Equity Premium Income ETF Ticker: JEPQ", spec) == "OTHER"


def test_attribute_inherits_and_drops():
    spec = COMBINED_SPECS["JEPI"]
    pages = [
        "JPMorgan Equity Premium Income ETF Ticker: JEPI performance.",  # target header
        "continuation prose with no fund header at all",                 # inherits target
        "JPMorgan Nasdaq Equity Premium Income ETF Ticker: JEPQ",        # non-target header
        "more continuation prose",                                       # inherits non-target
    ]
    assert _attribute_keep(pages, spec) == [True, True, False, False]


def test_attribute_shared_region_defaults_to_target():
    spec = COMBINED_SPECS["JEPI"]
    pages = [
        "JPMorgan Nasdaq Equity Premium Income ETF Ticker: JEPQ",  # non-target, current=OTHER
        "More About the Funds ADDITIONAL INFORMATION",             # shared region starts
        "generic risk glossary text applying to all funds",       # shared, no header -> target
    ]
    # first page dropped (non-target); shared pages kept despite following a non-target
    assert _attribute_keep(pages, spec) == [False, True, True]


# ---------------------------------------------------------------------------
# DB-level tests (require the real PDFs).
# ---------------------------------------------------------------------------

def test_all_tickers_have_chunks():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT ticker FROM chunks ORDER BY ticker")
            tickers = [r[0] for r in cur.fetchall()]
    assert tickers == sorted(TICKERS)


def test_no_chunk_exceeds_token_budget():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, text FROM chunks")
            rows = cur.fetchall()
    over = [(cid, count_tokens(text)) for cid, text in rows if count_tokens(text) > MAX_TOKENS]
    assert over == [], f"{len(over)} chunks exceed {MAX_TOKENS} tokens: {over[:5]}"


def test_pages_are_split_into_passages():
    # QQQ had 23 pages; passage-level chunking must produce more than that.
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE ticker = 'QQQ'")
            count = cur.fetchone()[0]
    assert count > 23, f"QQQ has only {count} chunks — pages were not split"


def test_agg_excludes_nontarget_fund_summaries():
    # No AGG chunk should be the summary header of a non-target iShares fund.
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT text FROM chunks WHERE ticker = 'AGG'")
            texts = [r[0] for r in cur.fetchall()]
    banned = [
        "ESG AWARE U.S. AGGREGATE BOND ETF EAGG",
        "BROAD USD FLOATING RATE LOAN ETF USLN",
        "GOVERNMENT/CREDIT BOND ETF GBF",
    ]
    for phrase in banned:
        hits = [t[:80] for t in texts if phrase in t]
        assert hits == [], f"non-target summary leaked into AGG: {phrase!r} -> {hits}"


def test_jepi_excludes_jepq_summary():
    # JEPQ's dedicated summary pages must be dropped. Shared pages that merely
    # co-mention JEPQ alongside JEPI are kept by design (shared -> target), so we
    # check only that no chunk *begins* with the JEPQ summary header.
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT text FROM chunks WHERE ticker = 'JEPI'")
            texts = [r[0] for r in cur.fetchall()]
    leaked = [t[:80] for t in texts if t.lstrip().startswith("JPMorgan Nasdaq Equity Premium Income ETF")]
    assert leaked == [], f"JEPQ summary leaked into JEPI: {leaked}"


def test_chunk_text_not_empty():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE text = '' OR text IS NULL")
            assert cur.fetchone()[0] == 0


def test_chunk_has_page_numbers():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE page_start IS NULL")
            assert cur.fetchone()[0] == 0


def test_chunk_idempotent():
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            first = cur.fetchone()[0]
    chunk_all_prospectuses()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            second = cur.fetchone()[0]
    assert first == second and first > 0
