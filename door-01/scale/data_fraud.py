"""Prepare TabFormer fraud data with causal history features.

Train: the last 10M transactions before 2019. Test: all 2019 frauds and
48k legitimate transactions, weighted to represent the full year.
"""

from __future__ import annotations

import json
import tarfile

import duckdb

from .common import DATA, POOL_ROWS, PROCESSED, RAW, download, log

TGZ_URL = "https://media.githubusercontent.com/media/IBM/TabFormer/main/data/credit_card/transactions.tgz"
CSV_NAME = "card_transaction.v1.csv"
TEST_FROM, TEST_TO = "2019-01-01", "2020-01-01"
TEST_LEGIT_ROWS = 48_000

FEATURES = [
    "amount", "use_chip", "mcc", "merchant_state", "zip", "merchant_id", "errors",
    "hour", "day_of_week", "user_id", "card",
    "secs_since_prev_txn", "txns_card_24h", "amount_vs_user_avg",
    "new_merchant_for_card", "new_city_for_user",
]
CATEGORICAL = ["use_chip", "mcc", "merchant_state", "errors", "user_id"]


def raw_csv():
    raw = RAW / "tabformer"
    csv = raw / CSV_NAME
    if not csv.exists():
        tgz = download(TGZ_URL, raw / "transactions.tgz")
        log("extracting card_transaction.v1.csv (2.3 GB)")
        with tarfile.open(tgz) as t:
            member = next(m for m in t.getmembers() if m.name.endswith(CSV_NAME))
            member.name = CSV_NAME
            t.extract(member, raw, filter="data")
    return csv


def _codes(con, table: str, col: str) -> None:
    """Build stable integer codes for a text column."""
    con.execute(f"""
        CREATE OR REPLACE TABLE map_{col} AS
        SELECT v, (row_number() OVER (ORDER BY v) - 1)::INT AS code
        FROM (SELECT DISTINCT {col} AS v FROM {table} WHERE {col} IS NOT NULL)
    """)


def prepare() -> None:
    csv = raw_csv()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    tmp = DATA / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{tmp}'; SET preserve_insertion_order=true")

    log("loading transactions")
    con.execute(f"""
        CREATE TABLE tx AS
        SELECT row_number() OVER () AS rid,
               "User" AS user_id, "Card" AS card,
               make_timestamp("Year", "Month", "Day",
                              CAST(split_part("Time", ':', 1) AS INT),
                              CAST(split_part("Time", ':', 2) AS INT), 0) AS ts,
               CAST(replace("Amount", '$', '') AS DOUBLE) AS amount,
               "Use Chip" AS use_chip_txt, "Merchant Name" AS merchant_txt,
               "Merchant City" AS city, "Merchant State" AS state_txt,
               "Zip" AS zip, "MCC" AS mcc_txt,
               coalesce("Errors?", 'none') AS errors_txt,
               CAST("Is Fraud?" = 'Yes' AS INT) AS is_fraud
        FROM read_csv('{csv}', header=true, types={{
            'Time': 'VARCHAR', 'Amount': 'VARCHAR', 'Merchant Name': 'BIGINT', 'Zip': 'DOUBLE',
            'MCC': 'VARCHAR', 'Errors?': 'VARCHAR', 'Is Fraud?': 'VARCHAR'}})
    """)
    for col in ["use_chip_txt", "mcc_txt", "state_txt", "errors_txt", "merchant_txt"]:
        _codes(con, "tx", col)

    log("computing causal per-card history features")
    con.execute("""
        CREATE TABLE feat AS
        SELECT tx.rid, tx.ts, tx.is_fraud,
               tx.amount, m1.code AS use_chip, m2.code AS mcc, m3.code AS merchant_state,
               tx.zip, m5.code AS merchant_id, m4.code AS errors,
               hour(tx.ts) AS hour, isodow(tx.ts) AS day_of_week,
               tx.user_id, tx.card,
               epoch(tx.ts) - lag(epoch(tx.ts)) OVER w_card AS secs_since_prev_txn,
               -- Exclude later transactions with the same minute timestamp.
               count(*) OVER (PARTITION BY tx.user_id, tx.card ORDER BY tx.ts
                              RANGE BETWEEN INTERVAL 1 DAY PRECEDING AND CURRENT ROW)
                 - (count(*) OVER (PARTITION BY tx.user_id, tx.card, tx.ts)
                    - row_number() OVER (PARTITION BY tx.user_id, tx.card, tx.ts ORDER BY tx.rid))
                 AS txns_card_24h,
               tx.amount / nullif(avg(abs(tx.amount)) OVER (
                   PARTITION BY tx.user_id ORDER BY tx.ts, tx.rid
                   ROWS BETWEEN 200 PRECEDING AND 1 PRECEDING), 0) AS amount_vs_user_avg,
               CAST(row_number() OVER (PARTITION BY tx.user_id, tx.card, tx.merchant_txt
                                       ORDER BY tx.ts, tx.rid) = 1 AS INT) AS new_merchant_for_card,
               CAST(row_number() OVER (PARTITION BY tx.user_id, tx.city
                                       ORDER BY tx.ts, tx.rid) = 1 AS INT) AS new_city_for_user
        FROM tx
        LEFT JOIN map_use_chip_txt m1 ON m1.v = tx.use_chip_txt
        LEFT JOIN map_mcc_txt m2 ON m2.v = tx.mcc_txt
        LEFT JOIN map_state_txt m3 ON m3.v = tx.state_txt
        LEFT JOIN map_errors_txt m4 ON m4.v = tx.errors_txt
        LEFT JOIN map_merchant_txt m5 ON m5.v = tx.merchant_txt
        WINDOW w_card AS (PARTITION BY tx.user_id, tx.card ORDER BY tx.ts, tx.rid)
    """)
    con.execute("DROP TABLE tx")

    log(f"writing training pool (the last {POOL_ROWS:,} transactions before {TEST_FROM}) and test set")
    con.execute(f"""
        CREATE TABLE pool AS
        SELECT * FROM feat WHERE ts < TIMESTAMP '{TEST_FROM}' ORDER BY ts DESC, rid DESC LIMIT {POOL_ROWS}
    """)
    con.execute(f"""
        COPY (SELECT * EXCLUDE (rid) FROM (SELECT * FROM pool ORDER BY ts, rid))
        TO '{PROCESSED / 'fraud_pool.parquet'}' (FORMAT parquet)
    """)
    n_legit = con.execute(f"""
        SELECT count(*) FROM feat
        WHERE ts >= TIMESTAMP '{TEST_FROM}' AND ts < TIMESTAMP '{TEST_TO}' AND is_fraud = 0
    """).fetchone()[0]
    keep = min(TEST_LEGIT_ROWS, n_legit)
    con.execute(f"""
        COPY (
            SELECT * EXCLUDE (rid), 1.0 AS weight FROM feat
            WHERE ts >= TIMESTAMP '{TEST_FROM}' AND ts < TIMESTAMP '{TEST_TO}' AND is_fraud = 1
            UNION ALL
            SELECT * EXCLUDE (rid), {n_legit / keep} AS weight FROM (
                SELECT * FROM feat
                WHERE ts >= TIMESTAMP '{TEST_FROM}' AND ts < TIMESTAMP '{TEST_TO}' AND is_fraud = 0
            ) USING SAMPLE reservoir({keep} ROWS) REPEATABLE (42)
            ORDER BY ts
        ) TO '{PROCESSED / 'fraud_test.parquet'}' (FORMAT parquet)
    """)
    n_pool, pool_fraud, t0, t1 = con.execute("SELECT count(*), sum(is_fraud), min(ts), max(ts) FROM pool").fetchone()
    n_pool, pool_fraud = int(n_pool), int(pool_fraud)
    test_fraud = int(con.execute(f"""
        SELECT sum(is_fraud) FROM feat WHERE ts >= TIMESTAMP '{TEST_FROM}' AND ts < TIMESTAMP '{TEST_TO}'
    """).fetchone()[0])
    meta = {
        "name": "fraud",
        "title": "Card fraud detection (IBM TabFormer)",
        "task": "classification",
        "target": "is_fraud",
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "weight_col": "weight",
        "segment_col": None,
        "pool_rows": n_pool,
        "pool_positives": pool_fraud,
        "pool_from": str(t0), "pool_to": str(t1),
        "test_rows": keep + test_fraud,
        "test_positives": test_fraud,
        "test_population": n_legit + test_fraud,
        "notes": f"pool = the last {n_pool:,} transactions before {TEST_FROM} ({t0:%b %Y} to {t1:%b %Y}, "
                 f"{pool_fraud:,} frauds); "
                 f"test = all {test_fraud:,} frauds of {TEST_FROM[:4]} + {keep:,} of its "
                 f"{n_legit:,} legitimate transactions (inverse-probability weighted)",
        "source": "https://github.com/IBM/TabFormer",
    }
    (PROCESSED / "fraud_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"fraud ready: {n_pool:,} pool rows ({pool_fraud:,} frauds), test {meta['test_rows']:,} rows")