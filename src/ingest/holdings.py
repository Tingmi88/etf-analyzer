import csv
import os
import re
from datetime import date, datetime

import pdfplumber

from db.connection import get_conn

HOLDINGS_DIR = "data/raw/holdings"


def _date_from_filename(path: str) -> date:
    m = re.search(r"(\d{6})", os.path.basename(path))
    if not m:
        raise ValueError(f"No 6-digit date in filename: {path}")
    return datetime.strptime(m.group(1), "%m%d%y").date()


def _clean_cusip(s: str | None) -> str | None:
    # Placeholder CUSIPs like "-"/"--" are junk, not identifiers; NULL is
    # exempt from the UNIQUE constraint, junk values are not.
    if not s:
        return None
    s = s.strip()
    return None if set(s) <= {"-"} else s


def _parse_pct(s: str) -> float | None:
    if not s:
        return None
    cleaned = s.replace("%", "").replace(",", "").replace("<", "").replace(">", "").strip()
    if not cleaned or set(cleaned) <= {"-"}:
        return None
    return float(cleaned)


def _parse_currency(s: str) -> float | None:
    if not s:
        return None
    cleaned = s.replace("$", "").replace(",", "").strip()
    if not cleaned or set(cleaned) <= {"-"}:
        return None
    return float(cleaned)


def _parse_number(s: str) -> float | None:
    if not s:
        return None
    cleaned = s.replace(",", "").replace("<", "").replace(">", "").strip()
    if not cleaned or set(cleaned) <= {"-"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_voo_vnq(path: str, etf_ticker: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        lines = f.readlines()

    as_of = None
    header_idx = None
    for i, line in enumerate(lines):
        m = re.search(r"as of (\d{2}/\d{2}/\d{4})", line, re.IGNORECASE)
        if m:
            as_of = datetime.strptime(m.group(1), "%m/%d/%Y").date()
        if "SEDOL" in line and "HOLDINGS" in line and header_idx is None:
            header_idx = i  # FIRST header = equity section; later sections
                            # (fixed income, cash) have different columns

    if as_of is None or header_idx is None:
        raise ValueError(f"Could not parse {path}: as_of={as_of}, header_idx={header_idx}")

    # section ends at the next repeated header or EOF
    end_idx = len(lines)
    for i in range(header_idx + 1, len(lines)):
        if "SEDOL" in lines[i] and "HOLDINGS" in lines[i]:
            end_idx = i
            break

    reader = csv.DictReader(lines[header_idx:end_idx])
    rows = []
    for r in reader:
        name = (r.get("HOLDINGS") or "").strip()
        if not name:
            continue
        rows.append({
            "ticker": etf_ticker,
            "as_of": as_of,
            "cusip": _clean_cusip(r.get("SEDOL")),  # SEDOL as proxy for dedup
            "security_name": name,
            "weight_pct": _parse_pct((r.get("% OF FUNDS*") or "")),
            "market_value": _parse_currency((r.get("MARKET VALUE*") or "")),
            "shares": _parse_number((r.get("SHARES") or "")),
            "asset_class": "Equity",
        })
    return rows


def _parse_agg(path: str) -> list[dict]:
    as_of = _date_from_filename(path)
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            name = (r.get("Name") or "").strip()
            if not name:
                continue
            rows.append({
                "ticker": "AGG",
                "as_of": as_of,
                "cusip": _clean_cusip(r.get("CUSIP")),
                "security_name": name,
                "weight_pct": _parse_number(r.get("Weight (%)", "")),
                "market_value": _parse_currency(r.get("Market Value", "")),
                "shares": _parse_number(r.get("Par Value", "")),
                "asset_class": (r.get("Asset Class") or "").strip() or None,
            })
    return rows


def _parse_qqq(path: str) -> list[dict]:
    as_of = _date_from_filename(path)
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            name = (r.get("Company") or "").strip()
            if not name:
                continue
            rows.append({
                "ticker": "QQQ",
                "as_of": as_of,
                "cusip": _clean_cusip(r.get("CUSIP")),
                "security_name": name,
                "weight_pct": _parse_pct((r.get("% TNA") or "")),
                "market_value": _parse_currency(r.get("Market value", "")),
                "shares": _parse_number(r.get("Share/ Par", "")),
                "asset_class": (r.get("Class of shares") or "").strip() or None,
            })
    return rows


# --- JEPI PDF -------------------------------------------------------------
# No ruling lines in the PDF, so pdfplumber's line-based table detection
# finds nothing and its "text" column strategy garbles names. The text layer
# is reliable though: each holding row is `Name<spaces>Shares<spaces>Value`.
# There is no CUSIP and no weight column in this document.
_JEPI_ROW = re.compile(r"^(.*?)\s+([\d,]+)\s+([\d,]+)$")
_JEPI_DATE = re.compile(r"AS OF ([A-Z]+ \d{1,2}, \d{4})")

_JEPI_SKIP_SUBSTRINGS = (
    "SCHEDULE", "AS OF", "INVESTMENTS", "JPMorgan Equity Premium",
    "(continued)", "See accompanying", "TOTAL",
)


def _parse_jepi_pdf(path: str) -> list[dict]:
    fallback_date = _date_from_filename(path)
    rows = []

    with pdfplumber.open(path) as pdf:
        pages_text = [(page.extract_text() or "") for page in pdf.pages]

    # date first: scan the whole document so no row is parsed before as_of
    # is known (page 0 has rows but no "AS OF" line)
    as_of = None
    for text in pages_text:
        m = _JEPI_DATE.search(text)
        if m:
            as_of = datetime.strptime(m.group(1), "%B %d, %Y").date()
            break

    for text in pages_text:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.endswith("%"):
                continue  # section/sector headers end in %
            if any(s in line for s in _JEPI_SKIP_SUBSTRINGS):
                continue
            m = _JEPI_ROW.match(line)
            if not m:
                continue
            name = m.group(1).strip().rstrip("*").strip()
            if not name or len(name) < 3:
                continue
            rows.append({
                "ticker": "JEPI",
                "as_of": as_of or fallback_date,
                "cusip": None,  # not present in this document
                "security_name": name,
                "weight_pct": None,  # not present in this document
                "market_value": _parse_number(m.group(3)),
                "shares": _parse_number(m.group(2)),
                "asset_class": "Equity",
            })
    return rows


# --- insert ---------------------------------------------------------------

def _insert_rows(rows: list[dict]) -> None:
    if not rows:
        return
    with get_conn() as conn:
        with conn.cursor() as cur:
            # DELETE-then-INSERT per (ticker, as_of) batch: idempotent even for
            # rows with NULL cusip, where UNIQUE/ON CONFLICT cannot match.
            batches = {(r["ticker"], r["as_of"]) for r in rows}
            for ticker, as_of in batches:
                cur.execute(
                    "DELETE FROM holdings WHERE ticker = %s AND as_of = %s",
                    (ticker, as_of),
                )
            for r in rows:
                cur.execute("""
                    INSERT INTO holdings
                        (ticker, as_of, cusip, security_name, weight_pct, market_value, shares, asset_class)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (ticker, as_of, cusip) DO NOTHING
                    -- same-CUSIP dupes within one filing (e.g. futures +
                    -- contra-leg in QQQ) keep the first row
                """, (
                    r["ticker"], r["as_of"], r["cusip"], r["security_name"],
                    r["weight_pct"], r["market_value"], r["shares"], r["asset_class"],
                ))


def load_all_holdings() -> None:
    voo_path = os.path.join(HOLDINGS_DIR, "voo_holdings_071426.csv")
    vnq_path = os.path.join(HOLDINGS_DIR, "vnq_holdings_071426.csv")
    agg_path = os.path.join(HOLDINGS_DIR, "agg_holdings_071426.csv")
    qqq_path = os.path.join(HOLDINGS_DIR, "qqq_trust,_series_1-Complete_Holdings_071426.csv")
    jepi_path = os.path.join(HOLDINGS_DIR, "jepi_holdings_071426.pdf")

    _insert_rows(_parse_voo_vnq(voo_path, "VOO"))
    _insert_rows(_parse_voo_vnq(vnq_path, "VNQ"))
    _insert_rows(_parse_agg(agg_path))
    _insert_rows(_parse_qqq(qqq_path))
    _insert_rows(_parse_jepi_pdf(jepi_path))
