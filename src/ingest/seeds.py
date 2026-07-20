import yaml
from db.connection import get_conn


def load_seeds(yaml_path: str) -> None:
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    with get_conn() as conn:
        with conn.cursor() as cur:
            for ticker, fund in data["funds"].items():
                cur.execute("""
                    INSERT INTO funds (ticker, name, issuer, cik, inception_date, index_tracked, is_active)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (ticker) DO NOTHING
                """, (
                    fund["ticker"], fund["name"], fund.get("issuer"),
                    fund.get("cik"), fund.get("inception_date"),
                    fund.get("index_tracked"), fund.get("is_active", True),
                ))
                for metric in fund.get("metrics", []):
                    cur.execute("""
                        INSERT INTO fund_metrics (ticker, metric, value, unit, as_of, source_url)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (ticker, metric, as_of) DO NOTHING
                    """, (
                        ticker, metric["name"], metric["value"],
                        metric.get("unit"), metric.get("as_of"),
                        metric.get("source_url"),
                    ))
