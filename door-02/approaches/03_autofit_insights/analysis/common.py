"""Shared loading and helpers for the Approach 3 analysis.

Everything here runs locally: no TabPFN calls, no tokens.
Folds are the shared 2-fold split (folds/train_folds.csv, hash b9bc7633bf7c).
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # door-02
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

CAT = ["gender", "marital_status", "education_level", "department",
       "job_role", "work_mode", "uses_ai_tools_at_work"]


def load():
    tr = pd.read_csv(ROOT / "folds/train_folds.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    og = pd.read_csv(ROOT / "data/employee_attrition_hr_2026.csv")
    feats = [c for c in te.columns if c != "id"]
    y = (tr["attrition"] == "Yes").astype(int).to_numpy()
    yo = (og["attrition"] == "Yes").astype(int).to_numpy()
    return tr, te, og, feats, y, yo


def numeric(feats):
    return [f for f in feats if f not in CAT]


def raw_key(s, max_levels=400, q=50, ref=None):
    """Raw values when there are few levels, else quantile bins of `ref` (train)."""
    ref = s if ref is None else ref
    if ref.nunique() <= max_levels:
        return s.astype(str)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, q + 1)))
    return pd.Series(np.searchsorted(edges[1:-1], s, side="right"), index=s.index).astype(str)


def qbin(s, q=8, ref=None):
    """Quantile bins from `ref` (train); categoricals stay as they are."""
    if s.name in CAT or s.dtype == object or s.dtype == bool:
        return s.astype(str)
    ref = s if ref is None else ref
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, q + 1)))
    return pd.Series(np.searchsorted(edges[1:-1], s, side="right"), index=s.index).astype(str)


def oof_rate(key, y, fold, smooth=20.0):
    """Out-of-fold smoothed target rate per key, on the shared 2 folds."""
    key = pd.Series(np.asarray(key))
    out = np.empty(len(y))
    prior = y.mean()
    for k in np.unique(fold):
        trn, val = fold != k, fold == k
        g = pd.DataFrame({"k": key[trn].to_numpy(), "y": y[trn]}).groupby("k")["y"].agg(["sum", "count"])
        rate = (g["sum"] + smooth * prior) / (g["count"] + smooth)
        out[val] = key[val].map(rate).fillna(prior).to_numpy()
    return out


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))
