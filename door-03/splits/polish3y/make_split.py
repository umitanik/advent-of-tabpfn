"""Build the Polish Bankruptcy 3year split once: exact duplicates dropped, a locked test, repeated CV.

Source: UCI 365, 3year.arff. Each row is one firm's financial statement (64 ratios);
class 1 = bankrupt within the next 3 years. Rows are named by their 0-based position
in the arff data section (`row`), so the arff file's sha256 is pinned in the meta.

  dropped  exact duplicates (all 64 values and the label equal, NaN counted as equal).
           The first copy stays; the later copies are dropped, so no copy can sit in
           training while its twin is scored.
  locked   20% of the remaining rows, drawn per class so the bankrupt rate matches,
           opened once at the very end.
  dev      the other 80%. StratifiedKFold(5) by class, repeated with seeds 0, 1, 2
           (fold_s0, fold_s1, fold_s2). Method choice happens here only.

Writes into this folder:
  splits.csv   row, part (dev / locked / dropped), class, fold_s0..fold_s2 (-1 outside dev)
  meta.json    counts per part and fold, dropped rows with the row they duplicate, hashes, versions

Usage:
  uv run python splits/polish3y/make_split.py             build (refuses to overwrite)
  uv run python splits/polish3y/make_split.py --check F   check that F (row, part, fold_s*) has the same split
"""

import argparse
import hashlib
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.io import arff
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ARFF = HERE.parents[1] / "data" / "polish" / "3year.arff"
SPLITS = HERE / "splits.csv"
META = HERE / "meta.json"

LOCKED_SHARE = 0.20
LOCK_SEED = 42
N_FOLDS = 5
CV_SEEDS = (0, 1, 2)
FOLD_COLS = [f"fold_s{s}" for s in CV_SEEDS]


def split_hash(df: pd.DataFrame) -> str:
    """SHA-256 of (row, part, folds) sorted by row, independent of file format."""
    d = df[["row", "part", *FOLD_COLS]].sort_values("row")
    lines = d["row"].astype(str) + "," + d["part"].astype(str)
    for c in FOLD_COLS:
        lines = lines + "," + d[c].astype(int).astype(str)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load() -> pd.DataFrame:
    data, _ = arff.loadarff(ARFF)
    df = pd.DataFrame(data)
    df["class"] = df["class"].str.decode("utf-8").astype(int)
    return df


def build() -> None:
    existing = [p.name for p in (SPLITS, META) if p.exists()]
    if existing:
        sys.exit(f"Not overwriting {', '.join(existing)}: the split is made once. "
                 "Delete the files yourself to rebuild on purpose.")

    df = load()
    feats = [c for c in df.columns if c != "class"]
    y = df["class"]

    # Exact duplicates: drop later copies. Same features with different labels would be a
    # different problem (label noise), so stop if any exist.
    conflicts = df.groupby(feats, dropna=False)["class"].nunique().gt(1).sum()
    if conflicts:
        sys.exit(f"{conflicts} feature-identical groups carry different labels; decide how to handle them first.")
    dup = df.duplicated(keep="first")
    key = df[feats].fillna(np.inf).astype(str).agg("|".join, axis=1) + "|" + y.astype(str)
    first_of = key[~dup].reset_index().set_index(0)["index"]
    dropped = [{"row": int(r), "same_as": int(first_of[key[r]]), "class": int(y[r])} for r in df.index[dup]]

    keep = df.index[~dup]
    part = pd.Series("dropped", index=df.index)
    part[keep] = "dev"

    # Locked test: per class, round(20%) of its kept rows.
    rng = np.random.default_rng(LOCK_SEED)
    locked = []
    for c in sorted(y[keep].unique()):
        pool = keep[y[keep] == c].to_numpy()
        n = int(round(LOCKED_SHARE * len(pool)))
        locked += sorted(rng.choice(pool, size=n, replace=False).tolist())
    part[locked] = "locked"

    # Dev CV: 5 folds stratified by class, one assignment per seed.
    out = pd.DataFrame({"row": df.index, "part": part.to_numpy(), "class": y.to_numpy()})
    dev = out.index[out["part"] == "dev"]
    for seed, col in zip(CV_SEEDS, FOLD_COLS):
        out[col] = -1
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for k, (_, val) in enumerate(skf.split(np.zeros(len(dev)), out.loc[dev, "class"])):
            out.loc[dev[val], col] = k

    # Checks.
    assert out["row"].is_unique and len(out) == len(df)
    for col in FOLD_COLS:
        assert ((out["part"] == "dev") == (out[col] >= 0)).all(), col
    kept = out[out["part"] != "dropped"]
    assert not df.loc[kept["row"]].duplicated().any(), "a duplicate survived"

    def counts(d: pd.DataFrame) -> dict:
        return {"rows": len(d), "bankrupt": int(d["class"].sum()), "rate": round(float(d["class"].mean()), 4)}

    meta = {
        "created": date.today().isoformat(),
        "source": "UCI 365 Polish companies bankruptcy data, 3year.arff (label: bankrupt within 3 years)",
        "rows_in_file": len(df),
        "features": len(feats),
        "design": {
            "dropped": "exact duplicates (64 values + label, NaN equal); first copy kept",
            "locked": f"round({LOCKED_SHARE:.0%}) of kept rows per class, numpy default_rng({LOCK_SEED})",
            "dev": f"StratifiedKFold(n_splits={N_FOLDS}, shuffle=True, random_state=seed) over dev rows, "
                   f"stratified by class, seeds {list(CV_SEEDS)}",
        },
        "parts": {p: counts(out[out["part"] == p]) for p in ("dev", "locked", "dropped")},
        "kept": counts(kept),
        "dev_folds": {col: [counts(out[out[col] == k]) for k in range(N_FOLDS)] for col in FOLD_COLS},
        "dropped_rows": dropped,
        "split_sha256": split_hash(out),
        "arff_sha256": file_sha256(ARFF),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
    }
    # Write only once everything is computed, so a failed run leaves no partial split.
    out.to_csv(SPLITS, index=False)
    META.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("rows_in_file", "parts", "kept")}, indent=2))
    for col in FOLD_COLS:
        print(col, [(f["rows"], f["bankrupt"]) for f in meta["dev_folds"][col]])
    print("split hash", meta["split_sha256"][:12])


def check(path: Path) -> None:
    meta = json.loads(META.read_text())
    df = pd.read_csv(path)
    missing = [c for c in ("row", "part", *FOLD_COLS) if c not in df.columns]
    if missing:
        sys.exit(f"{path.name}: missing columns {missing}")
    got = split_hash(df)
    if len(df) != meta["rows_in_file"] or got != meta["split_sha256"]:
        sys.exit(f"MISMATCH {path.name}: {len(df):,} rows, split hash {got[:12]} "
                 f"(expected {meta['rows_in_file']:,} rows, {meta['split_sha256'][:12]})")
    if file_sha256(ARFF) != meta["arff_sha256"]:
        sys.exit(f"MISMATCH: {ARFF.name} is not the file the split was built on, so row numbers may not match.")
    print(f"OK {path.name}: {len(df):,} rows, split hash {got[:12]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", type=Path, metavar="FILE", help="CSV with row, part and fold_s* columns")
    args = parser.parse_args()
    check(args.check) if args.check else build()
