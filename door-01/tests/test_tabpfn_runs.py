"""Run and budget checks without API calls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scale import experiment, models

FEATURES = ["a", "b", "zone"]


class FakeModel:
    """Stands in for TabPFNAPI: remembers what it was given, predicts the training mean."""

    built: list[dict] = []

    def __init__(self, name, task, features, categorical, seed, n_estimators, checkpoint=None):
        FakeModel.built.append(dict(name=name, seed=seed, n_estimators=n_estimators,
                                    cat_idx=[features.index(c) for c in categorical]))
        self.info = {"server_fit_s": 1.0}

    def fit(self, X, y):
        FakeModel.built[-1]["n_fit"] = len(X)
        self.mean = float(np.mean(y))

    def predict(self, X):
        return np.full(len(X), self.mean)


@pytest.fixture
def fake_world(tmp_path, monkeypatch):
    """A 1,000-row regression pool and a 50-row test set, an empty run log and a fake account."""
    rng = np.random.default_rng(0)
    Xp = pd.DataFrame(rng.random((1_000, 3)), columns=FEATURES).astype(np.float32)
    yp = rng.random(1_000)
    Xt = pd.DataFrame(rng.random((50, 3)), columns=FEATURES).astype(np.float32)
    yt = rng.random(50)
    meta = {"task": "regression", "features": FEATURES, "categorical": ["zone"]}
    (tmp_path / "toy_meta.json").write_text(json.dumps({**meta, "test_rows": len(yt)}))
    monkeypatch.setattr(experiment, "PROCESSED", tmp_path)
    monkeypatch.setattr(experiment, "load", lambda d: (meta, Xp, yp, Xt, yt, None, None))
    monkeypatch.setattr(experiment, "runs_file", lambda d: tmp_path / f"{d}.jsonl")
    monkeypatch.setattr(experiment, "checkpoint_path", lambda d, *key: tmp_path / "pending" / f"{d}_{key}.json")
    monkeypatch.setattr(experiment, "hardware", lambda: {"cpu": "test"})
    monkeypatch.setattr(models, "where_it_runs", lambda spec: "test")
    monkeypatch.setattr(models, "build", FakeModel)
    account = {"left": 100_000}

    def estimate(name, n_train, n_test, n_features, n_estimators=None):
        return 10 * n_train, "test_pricing"

    def credits_left():
        return account["left"]

    monkeypatch.setattr(models, "estimate_api_cost", estimate)
    monkeypatch.setattr(models, "credits_left", credits_left)
    FakeModel.built = []
    return tmp_path, account


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_api_run_is_recorded_with_its_settings_and_cost(fake_world):
    tmp, account = fake_world
    experiment.run("toy", [("tabpfn-v4", 1, 500, 0)])
    (r,) = rows(tmp / "toy.jsonl")
    assert r["status"] == "ok" and r["model"] == "tabpfn-v4" and r["n_estimators"] == 1
    assert r["n_train"] == 500 and r["quota_estimate"] == 5_000 and "rmse" in r["metrics"]
    assert FakeModel.built == [dict(name="tabpfn-v4", seed=0, n_estimators=1, cat_idx=[2], n_fit=500)]


def test_run_that_costs_more_than_is_left_is_never_sent(fake_world):
    tmp, account = fake_world
    account["left"] = 4_999
    experiment.run("toy", [("tabpfn-v4", 1, 100, 0), ("tabpfn-v4", 1, 500, 0), ("tabpfn-v4", 1, 200, 0)])
    assert [b["n_fit"] for b in FakeModel.built] == [100], "the loop stops at the first run it cannot pay for"
    assert [r["n_train"] for r in rows(tmp / "toy.jsonl")] == [100]


def test_finished_runs_are_skipped_and_estimators_count_as_a_setting(fake_world):
    tmp, _ = fake_world
    experiment.run("toy", [("tabpfn-v4", 1, 100, 0)])
    todo = experiment.plan("toy", ["tabpfn-v4"], [100], seeds=1, seeded_up_to=0, pool_rows=1_000, n_estimators=1)
    assert todo == []
    todo = experiment.plan("toy", ["tabpfn-v4"], [100], seeds=1, seeded_up_to=0, pool_rows=1_000, n_estimators=4)
    assert todo == [("tabpfn-v4", 4, 100, 0)]


def test_default_api_grid_stops_at_each_models_limit():
    todo = experiment.plan("nothing-ran", ["tabpfn-v4", "tabpfn-v3.5"], None, seeds=3,
                           seeded_up_to=300_000, pool_rows=10_000_000, n_estimators=1)
    v4 = sorted({n for m, _, n, _ in todo if m == "tabpfn-v4"})
    v35 = sorted({n for m, _, n, _ in todo if m == "tabpfn-v3.5"})
    assert v4 == [10_000, 100_000, 1_000_000, 10_000_000]
    assert v35 == [10_000, 100_000, 1_000_000]
    assert sum(1 for m, _, n, _ in todo if m == "tabpfn-v4" and n == 10_000) == 3
    assert sum(1 for m, _, n, _ in todo if m == "tabpfn-v4" and n == 10_000_000) == 1


@pytest.mark.parametrize("budget,left", [(4_999, 100_000), (5_000, 4_999)])
def test_batch_is_not_submitted_when_budget_or_balance_is_insufficient(fake_world, budget, left):
    tmp, account = fake_world
    account["left"] = left
    experiment.run_with_budget({"toy": [("tabpfn-v4", 1, 500, 0)]}, budget)
    assert FakeModel.built == []
    assert not (tmp / "toy.jsonl").exists()


def test_batch_is_not_submitted_when_cost_is_unknown(fake_world, monkeypatch):
    def unavailable(*args):
        raise ConnectionError("Cost service unavailable")

    monkeypatch.setattr(models, "estimate_api_cost", unavailable)
    experiment.run_with_budget({"toy": [("tabpfn-v4", 1, 500, 0)]}, 100_000)
    assert FakeModel.built == []


def test_batch_runs_when_budget_and_balance_cover_the_cost(fake_world):
    tmp, _ = fake_world
    experiment.run_with_budget({"toy": [("tabpfn-v4", 1, 500, 0)]}, 5_000)
    assert rows(tmp / "toy.jsonl")[0]["status"] == "ok"


def test_finished_run_keeps_its_test_predictions(fake_world):
    tmp, _ = fake_world
    experiment.run("toy", [("tabpfn-v4", 1, 500, 0)])
    (r,) = rows(tmp / "toy.jsonl")
    saved = np.load(tmp / r["predictions"])
    assert len(saved) == 50 and r["test_fingerprint"]
    assert r["metrics"]["rmse"] == pytest.approx(float(np.sqrt(np.mean((saved - experiment.load("toy")[4]) ** 2))))


def test_resumed_run_is_left_out_of_the_runtime_but_not_the_scores():
    from scale import report
    run = {"model": "tabpfn-v4", "n_train": 10_000_000, "n_estimators": 1, "where": "api"}
    df = pd.DataFrame([
        {**run, "seed": 0, "m.pr_auc": 0.92, "fit_s": 36.0, "predict_s": 323.0, "total_s": 359.0, "resumed_from": None},
        {**run, "seed": 1, "m.pr_auc": 0.95, "fit_s": 0.0, "predict_s": 0.5, "total_s": 0.5,
         "resumed_from": "predict_pending"},
    ])
    (s,) = report.summarise(df).to_dict("records")
    assert s["seeds"] == 2 and s["m.pr_auc"] == pytest.approx(0.935)
    assert (s["fit_s"], s["predict_s"], s["total_s"]) == (36.0, 323.0, 359.0)


def test_report_metrics_come_from_the_saved_predictions(fake_world, monkeypatch):
    tmp, _ = fake_world
    experiment.run("toy", [("tabpfn-v4", 1, 500, 0)])
    (r,) = rows(tmp / "toy.jsonl")
    meta, _, _, Xt, yt, _, _ = experiment.load("toy")
    monkeypatch.setattr(experiment, "test_set", lambda d: (meta, Xt, yt, None, None))
    old = {**r, "metrics": {"rmse": r["metrics"]["rmse"]}} 
    (new,) = experiment.rescore("toy", [old])
    assert new["metrics"] == r["metrics"], "a metric added later covers the earlier run without the API"
    stale = {**old, "test_fingerprint": "another test set"}
    assert experiment.rescore("toy", [stale]) == [stale], "predictions for another test set are never rescored"
    no_preds = {k: v for k, v in old.items() if k != "predictions"}
    assert experiment.rescore("toy", [no_preds]) == [no_preds]
