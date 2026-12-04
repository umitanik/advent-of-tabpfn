"""Sample training rows, run models and score a fixed test set."""

from __future__ import annotations

import hashlib
import json
import time
import traceback

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from . import models
from .common import PROCESSED, RUNS, append_jsonl, hardware, log, read_jsonl

SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
TAXI_BUCKETS = [(0, 100, "<100"), (100, 1_000, "100-1k"), (1_000, 10_000, "1k-10k"), (10_000, 10**12, ">=10k")]
PRIMARY = {"classification": "pr_auc", "regression": "rmse"}


def runs_file(dataset: str):
    return RUNS / f"{dataset}.jsonl"


def checkpoint_path(dataset: str, name: str, est: int | None, n: int, seed: int):
    return RUNS / "pending" / f"{dataset}__{name}__est{est}__n{n}__seed{seed}.json"


def predictions_path(dataset: str, name: str, est: int | None, n: int, seed: int):
    """Path to a completed run's test predictions."""
    return runs_file(dataset).parent / "preds" / f"{dataset}__{name}__est{est}__n{n}__seed{seed}.npy"


def test_set(name: str):
    """The fixed test set alone: meta, features, labels, weights, segments."""
    meta = json.loads((PROCESSED / f"{name}_meta.json").read_text())
    test = pd.read_parquet(PROCESSED / f"{name}_test.parquet")
    Xt = test[meta["features"]].astype(np.float32)
    yt = test[meta["target"]].to_numpy()
    yt = yt.astype(int) if meta["task"] == "classification" else yt.astype(np.float64)
    wt = test[meta["weight_col"]].astype(float).to_numpy() if meta["weight_col"] else None
    seg = test[meta["segment_col"]].to_numpy() if meta["segment_col"] else None
    return meta, Xt, yt, wt, seg


def fingerprint(yt: np.ndarray) -> str:
    """Identify the test labels and their order."""
    return hashlib.sha1(np.ascontiguousarray(yt).tobytes()).hexdigest()[:16]


def load(name: str):
    meta, Xt, yt, wt, seg = test_set(name)
    cols = meta["features"] + [meta["target"]]
    pool = pd.read_parquet(PROCESSED / f"{name}_pool.parquet", columns=cols)
    Xp = pool[meta["features"]].astype(np.float32)
    yp = pool[meta["target"]].to_numpy()
    del pool
    yp = yp.astype(int) if meta["task"] == "classification" else yp.astype(np.float64)
    return meta, Xp, yp, Xt, yt, wt, seg


def sample(pool_rows: int, n: int, seed: int) -> np.ndarray:
    """Nested random samples, returned in time order."""
    perm = np.random.default_rng(seed).permutation(pool_rows)
    return np.sort(perm[:min(n, pool_rows)])


def score(task: str, y: np.ndarray, p: np.ndarray, w: np.ndarray | None, seg: np.ndarray | None) -> dict:
    if task == "classification":
        fpr, tpr, _ = skm.roc_curve(y, p, sample_weight=w)
        return {
            "pr_auc": float(skm.average_precision_score(y, p, sample_weight=w)),
            "roc_auc": float(skm.roc_auc_score(y, p, sample_weight=w)),
            "recall_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
            "recall_at_0_1pct_fpr": float(np.interp(0.001, fpr, tpr)),
        }
    err = p - y
    out = {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(skm.r2_score(y, p)),
    }
    if seg is not None:
        for lo, hi, label in TAXI_BUCKETS:
            m = (seg >= lo) & (seg < hi)
            if m.any():
                out[f"rmse_pairs_{label}"] = float(np.sqrt(np.mean(err[m] ** 2)))
    return out


def rescore(dataset: str, rows: list[dict]) -> list[dict]:
    """Update metrics from saved predictions when the test labels match."""
    if not any(r.get("predictions") for r in rows):
        return rows
    meta, _, yt, wt, seg = test_set(dataset)
    current = fingerprint(yt)
    out = []
    for r in rows:
        path = runs_file(dataset).parent / r["predictions"] if r.get("predictions") else None
        if path is not None and path.exists() and r.get("test_fingerprint") == current:
            p = np.load(path)
            if len(p) == len(yt):
                m = score(meta["task"], yt, p, wt, seg)
                r = {**r, "metrics": m, "primary": m[PRIMARY[meta["task"]]]}
        out.append(r)
    return out


def run_key(r: dict) -> tuple:
    return (r["model"], r.get("n_estimators"), r["n_train"], r["seed"])


def plan(dataset: str, model_names: list[str], sizes: list[int] | None, seeds: int,
         seeded_up_to: int, pool_rows: int, n_estimators: int | None,
         retry_failed: bool = False) -> list[tuple]:
    """List unfinished runs; retry errors only when requested."""
    history = read_jsonl(runs_file(dataset))
    done = {run_key(r) for r in history if r.get("status") == "ok"}
    last = {run_key(r): r for r in history}
    todo, held = [], []
    for name in model_names:
        spec = models.MODELS[name]
        cap = min(spec.max_rows, pool_rows)
        for n in sorted({min(n, cap) for n in (sizes or SIZES)}):
            for seed in range(seeds if n <= seeded_up_to else 1):
                key = (name, n_estimators, n, seed)
                if key in done:
                    continue
                if not retry_failed and last.get(key, {}).get("status") == "error":
                    held.append(f"{name} n={n:,} seed={seed}: {last[key].get('error', '')[:120]}")
                    continue
                todo.append(key)
    if held:
        log(f"{dataset}: {len(held)} failed run(s) skipped; set RETRY_FAILED = True to retry:")
        for h in held:
            log(f"  {h}")
    return todo


def run_with_budget(todo: dict[str, list[tuple]], budget: int) -> None:
    """Check batch cost and account credits before starting any runs."""
    if not any(todo.values()):
        log("No pending runs.")
        return
    total = 0
    try:
        for dataset, runs in todo.items():
            if not runs:
                continue
            meta = json.loads((PROCESSED / f"{dataset}_meta.json").read_text())
            for name, est, n, seed in runs:
                state = models.checkpoint_state(checkpoint_path(dataset, name, est, n, seed))
                cost = 0
                if state not in ("predict_pending", "predicted"):
                    cost, _ = models.estimate_api_cost(name, n, meta["test_rows"], len(meta["features"]), est)
                total += cost
                log(f"{dataset}: {name}, {n:,} rows, seed {seed}: ~{cost:,} credits")
        log(f"Estimated batch cost: {total:,} credits; budget: {budget:,}.")
        if total > budget:
            log("Not started: estimated cost exceeds API_BUDGET.")
            return
        left = models.credits_left()
        if left is not None and total > left:
            log(f"Not started: only {left:,} credits remain.")
            return
    except Exception as e:
        log(f"Not started: cost or account check failed ({e}).")
        return
    for dataset, runs in todo.items():
        if runs:
            run(dataset, runs)


def run(dataset: str, todo: list[tuple]) -> None:
    if not todo:
        log(f"{dataset}: nothing to run")
        return
    meta, Xp, yp, Xt, yt, wt, seg = load(dataset)
    hw = hardware()
    out = runs_file(dataset)
    for i, (name, est, n, seed) in enumerate(todo, 1):
        idx = sample(len(yp), n, seed)
        X, y = Xp.iloc[idx], yp[idx]
        log(f"{dataset} [{i}/{len(todo)}] {name}{f' ({est} estimators)' if est else ''} n={len(idx):,} seed={seed}")
        row = {
            "dataset": dataset, "task": meta["task"], "model": name, "n_estimators": est,
            "n_train": int(len(idx)), "full_pool": bool(len(idx) == len(yp)), "seed": seed,
            "n_features": len(meta["features"]), "n_test": len(yt),
            "where": models.where_it_runs(hw),
            "hardware": hw, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if meta["task"] == "classification":
            row["n_train_positives"] = int(y.sum())
        ckpt = checkpoint_path(dataset, name, est, len(idx), seed)
        state = models.checkpoint_state(ckpt)
        left_before = None
        if state != "new":
            row["resumed_from"] = state
            log(f"  resuming: {state}")
        if state in ("predict_pending", "predicted"):
            try:
                left_before = models.credits_left()
            except Exception:
                pass
        else:
            try:
                cost, pricing = models.estimate_api_cost(name, len(idx), len(yt), len(meta["features"]), est)
                left_before = models.credits_left()
            except Exception as e:
                log(f"  STOP: could not check the API quota ({type(e).__name__}: {e}); nothing was sent")
                return
            row.update(quota_estimate=cost, quota_pricing=pricing)
            if left_before is not None and cost > left_before:
                log(f"  STOP: this run needs ~{cost:,} credits but {left_before:,} are left; nothing was sent")
                return
            log(f"  quota: ~{cost:,} credits for this run, {left_before:,} left before it"
                if left_before is not None else f"  quota: ~{cost:,} credits for this run")
        try:
            model = models.build(name, meta["task"], meta["features"], meta["categorical"], seed, est, ckpt)
            t0 = time.perf_counter()
            model.fit(X, y)
            t1 = time.perf_counter()
            pred = model.predict(Xt)
            t2 = time.perf_counter()
        except KeyboardInterrupt:
            row.update(status="interrupted", error="KeyboardInterrupt", checkpoint_state=models.checkpoint_state(ckpt))
            append_jsonl(out, row)
            log("  interrupted; rerun the notebook's run cell to continue")
            raise
        except Exception as e:
            after = models.checkpoint_state(ckpt)
            resumable = after in ("fit_pending", "predict_pending", "predicted")
            row.update(status="interrupted" if resumable else "error", error=f"{type(e).__name__}: {e}",
                       checkpoint_state=after, trace=traceback.format_exc(limit=3))
            if left_before is not None:
                try:
                    row["credits_used"] = left_before - models.credits_left()
                except Exception:
                    pass
            append_jsonl(out, row)
            if resumable:
                log(f"  Waiting stopped: {e}; rerun to resume the saved jobs")
            else:
                log(f"  FAILED: {e} (not retried automatically; see RETRY_FAILED)")
            continue
        if left_before is not None:
            try:
                row["credits_used"] = left_before - models.credits_left()
            except Exception:
                pass
        pred = np.asarray(pred)
        saved = predictions_path(dataset, name, est, len(idx), seed)
        saved.parent.mkdir(parents=True, exist_ok=True)
        np.save(saved, pred)
        row.update(predictions=str(saved.relative_to(out.parent)), test_fingerprint=fingerprint(yt))
        m = score(meta["task"], yt, pred, wt, seg)
        row.update(status="ok", metrics=m, primary=m[PRIMARY[meta["task"]]],
                   fit_s=round(t1 - t0, 3), predict_s=round(t2 - t1, 3), total_s=round(t2 - t0, 3),
                   info=getattr(model, "info", {}))
        append_jsonl(out, row)
        models.drop_checkpoint(ckpt)
        used = f"  credits used {row['credits_used']:,}" if "credits_used" in row else ""
        log(f"  {PRIMARY[meta['task']]}={row['primary']:.4f}  fit {row['fit_s']:.1f}s  "
            f"predict {row['predict_s']:.1f}s{used}")