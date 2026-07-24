import os
import anthropic
from db.connection import get_conn
from psycopg2.extras import RealDictCursor

_CLIENT = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

_ALLOWED_TABLES = {"fund_metrics", "funds", "holdings"}

_SCHEMA_SUMMARY = """
funds(ticker TEXT PK, name TEXT, issuer TEXT, inception_date DATE, index_tracked TEXT)
fund_metrics(ticker TEXT, metric TEXT, value NUMERIC, unit TEXT, as_of DATE)
  -- metric values: 'expense_ratio', 'management_fee', 'other_expenses', 'distribution_fee_12b1'
  -- tickers: VOO, QQQ, AGG, JEPI, VNQ
holdings(ticker TEXT, as_of DATE, cusip TEXT, security_name TEXT, weight_pct NUMERIC, market_value NUMERIC)
"""

_SYSTEM = f"""You write read-only PostgreSQL queries for ETF data.
Schema: {_SCHEMA_SUMMARY}
Rules:
- Only SELECT statements. No INSERT, UPDATE, DELETE, DROP, CREATE.
- Only query tables: fund_metrics, funds, holdings.
- Return ONLY the SQL, no explanation, no markdown.
"""


def _generate_sql(question: str, ticker: str | None) -> str:
    context = f"Fund filter: {ticker}" if ticker else "No fund filter (query all funds)"
    msg = _CLIENT.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        system=_SYSTEM,
        messages=[{"role": "user", "content": f"{context}\nQuestion: {question}"}],
    )
    sql = msg.content[0].text.strip()
    sql = sql.replace("```sql", "").replace("```", "").strip()
    return sql


def _is_safe(sql: str) -> bool:
    lower = sql.lower()
    if any(kw in lower for kw in ("insert", "update", "delete", "drop", "create", "alter", "truncate")):
        return False
    return True


def run_structured_query(question: str, ticker: str | None) -> str:
    sql = _generate_sql(question, ticker)
    if not _is_safe(sql):
        return f"[Router blocked unsafe SQL: {sql[:100]}]"
    try:
        with get_conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql)
                rows = cur.fetchall()
        if not rows:
            return "No results found."
        return "\n".join(str(dict(r)) for r in rows)
    except Exception as e:
        return f"[SQL error: {e}]"
