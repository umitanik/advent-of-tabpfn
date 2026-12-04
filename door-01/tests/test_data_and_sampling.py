"""Check time splits, features, weights and nested samples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scale.common import POOL_ROWS, PROCESSED
from scale.experiment import sample, score

DATASETS = ["taxi", "fraud"]


def meta(name: str) -> dict:
    path = PROCESSED / f"{name}_meta.json"
    if not path.exists():
        pytest.skip(f"{name} not prepared yet (run the data step of notebooks/tabpfn4_scale_study.ipynb)")
    return json.loads(path.read_text())


def q(sql: str):
    return duckdb.sql(sql).fetchall()[0]


@pytest.mark.parametrize("name", DATASETS)
def test_pool_is_the_last_10m_rows_before_the_test_period(name):
    m = meta(name)
    pool, test = PROCESSED / f"{name}_pool.parquet", PROCESSED / f"{name}_test.parquet"
    n, pool_max = q(f"SELECT count(*), max(ts) FROM '{pool}'")
    (test_min,) = q(f"SELECT min(ts) FROM '{test}'")
    assert n == m["pool_rows"] == POOL_ROWS
    assert pool_max < test_min, "a training row is not earlier than every test row"


@pytest.mark.parametrize("name", DATASETS)
def test_pool_is_stored_in_time_order(name):
    meta(name)
    (unordered,) = q(f"""
        SELECT count(*) FROM (SELECT ts < lag(ts) OVER () AS back
                              FROM '{PROCESSED / f'{name}_pool.parquet'}') WHERE back""")
    assert unordered == 0


@pytest.mark.parametrize("name", DATASETS)
def test_features_are_known_at_decision_time(name):
    m = meta(name)
    after_the_fact = {"taxi": {"duration_min", "trip_distance", "fare_amount", "dropoff_ts"},
                      "fraud": {"is_fraud"}}[name]
    assert m["target"] not in m["features"]
    assert not after_the_fact & set(m["features"])
    assert set(m["categorical"]) <= set(m["features"])


def test_fraud_24h_count_only_sees_earlier_transactions():
    meta("fraud")
    (bad,) = q(f"""
        SELECT count(*) FROM (
            SELECT count(*) AS n, count(DISTINCT txns_card_24h) AS d
            FROM '{PROCESSED / 'fraud_pool.parquet'}' GROUP BY user_id, card, ts)
        WHERE n > 1 AND d < n""")
    assert bad == 0


def test_fraud_test_weights_reproduce_the_whole_year():
    m = meta("fraud")
    n, frauds, w_sum, w_fraud = q(f"""
        SELECT count(*), sum(is_fraud), sum(weight), max(weight) FILTER (WHERE is_fraud = 1)
        FROM '{PROCESSED / 'fraud_test.parquet'}'""")
    assert n == m["test_rows"] and frauds == m["test_positives"]
    assert w_sum == pytest.approx(m["test_population"])
    assert w_fraud == 1.0, "every fraud of the test year is kept, so its weight must be 1"


def test_samples_are_nested_unique_and_cover_the_pool():
    small, large = sample(POOL_ROWS, 100_000, seed=0), sample(POOL_ROWS, 1_000_000, seed=0)
    assert len(np.unique(large)) == len(large) == 1_000_000
    assert np.isin(small, large).all(), "the 100k sample must be part of the 1M sample"
    assert (np.diff(large) > 0).all(), "indices are returned in time order"
    assert np.array_equal(sample(POOL_ROWS, POOL_ROWS, seed=1), np.arange(POOL_ROWS))
    assert not np.array_equal(sample(POOL_ROWS, 1000, seed=0), sample(POOL_ROWS, 1000, seed=1))


def test_random_sample_spreads_over_the_whole_pool():
    idx = sample(POOL_ROWS, 100_000, seed=0)
    counts, _ = np.histogram(idx, bins=10, range=(0, POOL_ROWS))
    assert counts.min() > 9_000, "each tenth of the time range should hold about a tenth of the sample"


def test_scores():
    y = np.array([0, 0, 1, 1])
    assert score("classification", y, np.array([0.1, 0.2, 0.8, 0.9]), None, None)["pr_auc"] == 1.0
    y = np.r_[np.zeros(1000, int), 1, 1]
    p = np.r_[np.arange(1000) / 1000, 1.5, 0.9955]
    m = score("classification", y, p, None, None)
    assert m["recall_at_0_1pct_fpr"] == 0.5, "with 1 false alarm allowed only the first fraud is caught"
    assert m["recall_at_1pct_fpr"] == 1.0
    reg = score("regression", np.array([1.0, 2.0]), np.array([2.0, 4.0]), None, None)
    assert reg["rmse"] == pytest.approx(np.sqrt(2.5)) and reg["mae"] == pytest.approx(1.5)