"""Shared scoring for every Door 02 approach: one split, one metric, one piece of code.

Each approach hands in an out-of-fold file (id, fold, pred) and a submission. This
checks both against the shared split and the competition format, and scores the
out-of-fold predictions with pooled ROC AUC of P(attrition = Yes), the way Autofit
scores its cross-validation.

Usage:
  uv run python scoring.py oof FILE          check an OOF file and print its ROC AUC
  uv run python scoring.py submission FILE   check a submission file
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "folds"))
from make_folds import FOLDS, META, split_hash  # noqa: E402

TRAIN = HERE / "data" / "train.csv"
SAMPLE = HERE / "data" / "sample_submission.csv"
TARGET = "attrition"


class CheckError(Exception):
    pass


def _probabilities(values: pd.Series, name: str) -> np.ndarray:
    p = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise CheckError(f"{name}: {int((~np.isfinite(p)).sum())} missing or non-numeric values")
    if p.min() < 0 or p.max() > 1:
        raise CheckError(f"{name}: values outside [0, 1] (min {p.min():.4f}, max {p.max():.4f})")
    return p


def _yes(values: pd.Series) -> np.ndarray:
    v = values.astype(str).str.strip().str.lower()
    mapped = v.map({"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0, "true": 1, "false": 0})
    if mapped.isna().any():
        raise CheckError(f"{TARGET}: unreadable labels such as {sorted(v[mapped.isna()].unique())[:3]}")
    return mapped.to_numpy(dtype=int)


def check_oof(path: Path) -> dict:
    meta = json.loads(META.read_text())
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    missing = [c for c in ("id", "fold", "pred") if c not in cols]
    if missing:
        raise CheckError(f"missing columns: {missing}")
    df = df.rename(columns={cols["id"]: "id", cols["fold"]: "fold", cols["pred"]: "pred"})

    if not df["id"].is_unique:
        raise CheckError("id is not unique")
    if len(df) != meta["rows"]:
        raise CheckError(f"{len(df):,} rows, expected {meta['rows']:,}")
    if split_hash(df["id"], df["fold"]) != meta["split_sha256"]:
        raise CheckError("the (id, fold) pairs do not match the shared split")

    truth = pd.read_csv(TRAIN, usecols=["id", TARGET]).merge(pd.read_csv(FOLDS), on="id")
    merged = truth.merge(df[["id", "pred"] + ([cols[TARGET]] if TARGET in cols else [])],
                         on="id", how="inner", suffixes=("", "_file"))
    if len(merged) != len(truth):
        raise CheckError("ids do not match train.csv")
    y = _yes(merged[TARGET])
    if TARGET in cols:
        file_col = cols[TARGET] if cols[TARGET] != TARGET else f"{TARGET}_file"
        if not (_yes(merged[file_col]) == y).all():
            raise CheckError(f"the file's {TARGET} column differs from train.csv")
    p = _probabilities(merged["pred"], "pred")

    per_fold = {int(k): round(float(roc_auc_score(y[merged["fold"] == k], p[merged["fold"] == k])), 6)
                for k in sorted(merged["fold"].unique())}
    return {
        "file": path.name,
        "rows": len(merged),
        "split_hash": meta["split_sha256"][:12],
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "roc_auc_per_fold": per_fold,
        "pred_mean": round(float(p.mean()), 5),
        "yes_rate": round(float(y.mean()), 5),
    }


def check_submission(path: Path) -> dict:
    sample = pd.read_csv(SAMPLE)
    df = pd.read_csv(path)
    if list(df.columns) != list(sample.columns):
        raise CheckError(f"columns {list(df.columns)}, expected {list(sample.columns)}")
    if len(df) != len(sample):
        raise CheckError(f"{len(df):,} rows, expected {len(sample):,}")
    if not df["id"].is_unique or set(df["id"]) != set(sample["id"]):
        raise CheckError("ids do not match sample_submission.csv")
    p = _probabilities(df[TARGET], TARGET)
    return {
        "file": path.name,
        "rows": len(df),
        "same_id_order": bool((df["id"].to_numpy() == sample["id"].to_numpy()).all()),
        "pred_min": round(float(p.min()), 5),
        "pred_mean": round(float(p.mean()), 5),
        "pred_max": round(float(p.max()), 5),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["oof", "submission"])
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        result = check_oof(args.file) if args.kind == "oof" else check_submission(args.file)
    except CheckError as e:
        sys.exit(f"FAILED {args.file.name}: {e}")
    print(json.dumps(result, indent=2))
