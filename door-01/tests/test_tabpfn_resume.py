"""Check saved-job resumption with a fake API that counts submissions."""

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
KEY = ("tabpfn-v4", 1, 500, 0)


class FitFailedError(RuntimeError):
    pass


class PredictFailedError(RuntimeError):
    pass


class Server:
    def __init__(self):
        self.fits = self.predictions = 0
        self.train_mean: dict[str, float] = {}
        self.pending_rows: dict[str, tuple[int, float]] = {}
        self.stop = {"fit": None, "predict": None}


SERVER = Server()


class FakeEstimator:
    def __init__(self, **params):
        self.params, self.model_id_, self._fit_pending, self._pending = params, None, False, None

    @classmethod
    def create_default_for_version(cls, version, **kw):
        return cls(model_path=f"{version}_default", **kw)

    def submit_fit(self, X, y):
        SERVER.fits += 1
        self.model_id_, self._fit_pending = f"fit{SERVER.fits}", True
        SERVER.train_mean[self.model_id_] = float(np.mean(y))

    def wait_for_fit(self):
        if SERVER.stop["fit"] is not None:
            err, SERVER.stop["fit"] = SERVER.stop["fit"], None
            if isinstance(err, FitFailedError):
                self.model_id_ = None
            raise err
        self._fit_pending = False

    def submit_predict(self, X, output_type):
        SERVER.predictions += 1
        pid = f"pred{SERVER.predictions}"
        SERVER.pending_rows[pid] = (len(X), SERVER.train_mean[self.model_id_])
        self._pending = {"fitted_test_set_id": pid, "output_type": output_type}

    def wait_for_predict(self):
        if SERVER.stop["predict"] is not None:
            err, SERVER.stop["predict"] = SERVER.stop["predict"], None
            if isinstance(err, PredictFailedError):
                self._pending = None
            raise err
        n, mean = SERVER.pending_rows[self._pending["fitted_test_set_id"]]
        self._pending = None
        return np.full(n, mean)

    def save_model(self, path=None):
        record = {"model_id": self.model_id_, "params": self.params,
                  "fit_status": "pending" if self._fit_pending else "completed",
                  "pending_prediction": self._pending}
        if path is not None:
            Path(path).write_text(json.dumps(record))
        return record

    @classmethod
    def load_model(cls, path):
        record = json.loads(Path(path).read_text())
        m = cls(**record["params"])
        m.model_id_, m._fit_pending = record["model_id"], record["fit_status"] == "pending"
        m._pending = record["pending_prediction"]
        return m

    def get_timings(self):
        return {"fit": {"fit_s": 1.0}, "predict": None}


@pytest.fixture
def world(tmp_path, monkeypatch):
    global SERVER
    SERVER = Server()
    rng = np.random.default_rng(0)
    Xp = pd.DataFrame(rng.random((1_000, 3)), columns=FEATURES).astype(np.float32)
    yp = rng.random(1_000)
    Xt = pd.DataFrame(rng.random((50, 3)), columns=FEATURES).astype(np.float32)
    yt = rng.random(50)
    meta = {"task": "regression", "features": FEATURES, "categorical": ["zone"]}
    monkeypatch.setattr(experiment, "load", lambda d: (meta, Xp, yp, Xt, yt, None, None))
    monkeypatch.setattr(experiment, "runs_file", lambda d: tmp_path / f"{d}.jsonl")
    monkeypatch.setattr(experiment, "checkpoint_path",
                        lambda d, name, est, n, seed: tmp_path / "pending" / f"{d}_{name}_{est}_{n}_{seed}.json")
    monkeypatch.setattr(experiment, "hardware", lambda: {"cpu": "test"})
    monkeypatch.setattr(models, "where_it_runs", lambda spec: "test")
    monkeypatch.setattr(models, "_client_class", lambda task: FakeEstimator)
    monkeypatch.setattr(models, "estimate_api_cost", lambda *a, **k: (1_000, "test_pricing"))
    monkeypatch.setattr(models, "credits_left", lambda: 1_000_000)
    return tmp_path


def history(tmp: Path) -> list[dict]:
    path = tmp / "toy.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def plan(**kw):
    return experiment.plan("toy", ["tabpfn-v4"], [500], seeds=1, seeded_up_to=0, pool_rows=1_000,
                           n_estimators=1, **kw)


def checkpoint(tmp: Path) -> Path:
    return experiment.checkpoint_path("toy", *KEY)


def test_a_clean_run_leaves_no_checkpoint(world):
    experiment.run("toy", [KEY])
    assert [r["status"] for r in history(world)] == ["ok"]
    assert (SERVER.fits, SERVER.predictions) == (1, 1)
    assert models.checkpoint_state(checkpoint(world)) == "new"


def test_timeout_while_waiting_for_the_prediction_is_resumed_without_paying_twice(world):
    SERVER.stop["predict"] = TimeoutError("poll timeout")
    experiment.run("toy", [KEY])
    assert history(world)[-1]["status"] == "interrupted"
    assert models.checkpoint_state(checkpoint(world)) == "predict_pending"
    assert plan() == [KEY], "a stopped wait is picked up again without RETRY_FAILED"
    experiment.run("toy", plan())
    assert history(world)[-1]["status"] == "ok" and history(world)[-1]["resumed_from"] == "predict_pending"
    assert (SERVER.fits, SERVER.predictions) == (1, 1)
    assert models.checkpoint_state(checkpoint(world)) == "new"


def test_ctrl_c_while_the_server_fits_keeps_that_fit(world):
    SERVER.stop["fit"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        experiment.run("toy", [KEY])
    assert history(world)[-1]["status"] == "interrupted"
    assert models.checkpoint_state(checkpoint(world)) == "fit_pending"
    experiment.run("toy", plan())
    assert history(world)[-1]["status"] == "ok"
    assert (SERVER.fits, SERVER.predictions) == (1, 1)


def test_crash_after_the_predictions_arrived_does_not_predict_again(world, monkeypatch):
    real_score = experiment.score
    monkeypatch.setattr(experiment, "score", lambda *a: (_ for _ in ()).throw(RuntimeError("bug in scoring")))
    with pytest.raises(RuntimeError):
        experiment.run("toy", [KEY])
    assert models.checkpoint_state(checkpoint(world)) == "predicted"
    monkeypatch.setattr(experiment, "score", real_score)
    experiment.run("toy", plan())
    assert history(world)[-1]["status"] == "ok"
    assert (SERVER.fits, SERVER.predictions) == (1, 1)


def test_failed_prediction_requires_explicit_retry_and_reuses_the_fit(world):
    SERVER.stop["predict"] = PredictFailedError("server error")
    experiment.run("toy", [KEY])
    assert history(world)[-1]["status"] == "error"
    assert plan() == [], "a failed API run is not tried again on its own"
    assert plan(retry_failed=True) == [KEY]
    experiment.run("toy", plan(retry_failed=True))
    assert history(world)[-1]["status"] == "ok" and history(world)[-1]["resumed_from"] == "fitted"
    assert (SERVER.fits, SERVER.predictions) == (1, 2), "the fit is reused; only the prediction is paid again"


def test_failed_fit_leaves_nothing_to_resume(world):
    SERVER.stop["fit"] = FitFailedError("fit failed")
    experiment.run("toy", [KEY])
    assert history(world)[-1]["status"] == "error"
    assert models.checkpoint_state(checkpoint(world)) == "new"
    assert plan() == []
    experiment.run("toy", plan(retry_failed=True))
    assert history(world)[-1]["status"] == "ok"
    assert (SERVER.fits, SERVER.predictions) == (2, 1)


def test_resumed_prediction_is_not_blocked_by_the_credit_check(world, monkeypatch):
    SERVER.stop["predict"] = TimeoutError("poll timeout")
    experiment.run("toy", [KEY])
    monkeypatch.setattr(models, "credits_left", lambda: 0)
    experiment.run("toy", plan())
    assert history(world)[-1]["status"] == "ok", "an already billed prediction only needs its result"
    assert SERVER.predictions == 1