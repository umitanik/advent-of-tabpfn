"""TabPFN API models, cost estimates and saved jobs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import hardware_label


@dataclass(frozen=True)
class Spec:
    version: str
    max_rows: int


MODELS = {
    "tabpfn-v4": Spec("v4", 10_000_000),
    "tabpfn-v3.5": Spec("v3.5", 1_000_000),
}


def where_it_runs(hw: dict) -> str:
    return "Prior Labs API (server GPU not disclosed); client: " + hardware_label(hw)


def _client_class(task: str):
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor

    return TabPFNClassifier if task == "classification" else TabPFNRegressor


def predictions_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(".preds.npy")


def checkpoint_state(checkpoint: Path | None) -> str:
    """Read the saved job state without contacting the API."""
    if checkpoint is None:
        return "new"
    if predictions_path(checkpoint).exists():
        return "predicted"
    if not checkpoint.exists():
        return "new"
    record = json.loads(checkpoint.read_text())
    if record.get("pending_prediction"):
        return "predict_pending"
    return "fit_pending" if record.get("fit_status") == "pending" else "fitted"


def drop_checkpoint(checkpoint: Path | None) -> None:
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)
        predictions_path(checkpoint).unlink(missing_ok=True)


class TabPFNAPI:
    """Save accepted job IDs before waiting, so interrupted waits can resume."""

    def __init__(self, task: str, version: str, cat_idx: list[int], seed: int, n_estimators: int | None,
                 checkpoint: Path | None = None):
        self.task, self.checkpoint = task, checkpoint
        self.resumed_from = checkpoint_state(checkpoint)
        self.info: dict = {}
        cls = _client_class(task)
        if self.resumed_from == "predicted":
            self.model = None
        elif self.resumed_from != "new":
            self.model = cls.load_model(checkpoint)
        else:
            extra = {} if n_estimators is None else {"n_estimators": n_estimators}
            self.model = cls.create_default_for_version(
                version, categorical_features_indices=cat_idx, random_state=seed, **extra,
            )

    def _save(self) -> None:
        if self.checkpoint is not None:
            self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            self.model.save_model(self.checkpoint)

    def _save_after_stop(self, error: BaseException) -> None:
        """Keep accepted jobs; discard a failed or expired fit."""
        if self.checkpoint is None or self.model is None:
            return
        fit_lost = type(error).__name__ in ("FitFailedError", "FittedModelNotFoundError", "RefitRequiredError")
        if fit_lost or getattr(self.model, "model_id_", None) is None:
            drop_checkpoint(self.checkpoint)
            return
        try:
            self._save()
        except Exception:
            pass

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        if self.resumed_from in ("fitted", "predict_pending", "predicted"):
            return
        try:
            if self.resumed_from != "fit_pending":
                self.model.submit_fit(X, y)
                self._save()
            self.model.wait_for_fit()
            self._save()
        except BaseException as e:
            self._save_after_stop(e)
            raise

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        saved = predictions_path(self.checkpoint) if self.checkpoint is not None else None
        if saved is not None and saved.exists():
            out = np.load(saved)
        else:
            try:
                if checkpoint_state(self.checkpoint) != "predict_pending":
                    self._submit_predict(X)
                    self._save()
                out = np.asarray(self.model.wait_for_predict())
            except BaseException as e:
                self._save_after_stop(e)
                raise
            if saved is not None:
                np.save(saved, out)
                self._save()
            self.info = self._server_timings()
        return out[:, 1] if self.task == "classification" else out

    def _submit_predict(self, X: pd.DataFrame) -> None:
        output_type = "probas" if self.task == "classification" else "mean"
        self.model.submit_predict(X, output_type=output_type)

    def _server_timings(self) -> dict:
        try:
            t = self.model.get_timings()
        except Exception:
            return {}
        out = {}
        for phase in ("fit", "predict"):
            for k, v in (t.get(phase) or {}).items():
                if isinstance(v, (int, float)):
                    out[f"server_{phase}_{k}"] = float(v)
        return out


def build(name: str, task: str, features: list[str], categorical: list[str], seed: int,
          n_estimators: int | None = None, checkpoint: Path | None = None):
    spec = MODELS[name]
    cat_idx = [features.index(c) for c in categorical]
    return TabPFNAPI(task, spec.version, cat_idx, seed, n_estimators, checkpoint)


def estimate_api_cost(name: str, n_train: int, n_test: int, n_features: int, n_estimators: int | None = None):
    """Estimate credits from table shapes without uploading data."""
    from tabpfn_client.cost import estimate_cost

    def shape_only(n: int) -> np.ndarray:
        return np.lib.stride_tricks.as_strided(np.zeros(1), shape=(n, n_features), strides=(0, 0))

    res = estimate_cost(shape_only(n_train), shape_only(n_test),
                        model_version=MODELS[name].version, n_estimators=n_estimators)
    return res.estimated_cost, res.pricing_version


def api_usage() -> dict:
    """Read account usage and reset time."""
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.config import get_access_token

    return ServiceClient.get_api_usage(get_access_token())


def credits_left() -> int | None:
    """Credits left this period, or None when the account has no limit."""
    u = api_usage()
    if int(u["usage_limit"]) == -1:
        return None
    return int(u["usage_limit"]) - int(u["current_usage"])