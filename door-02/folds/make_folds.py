"""Build the shared 2-fold split that every approach in Door 02 is scored on.

The split is made once and saved; nothing re-creates it. The saved files are the
source of truth: the seed only records how they were made, since another
scikit-learn version may split differently with the same seed.

Writes into this folder:
  folds.csv         id, fold            the split itself (shared on Kaggle)
  train_folds.csv   train.csv + fold    what Autofit and Approach 1 read locally
  folds_meta.json   rows and Yes rate per fold, versions, split hash

Usage:
  uv run python folds/make_folds.py              build (refuses to overwrite)
  uv run python folds/make_folds.py --check F    check that F has the same split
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
import sklearn
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "data" / "train.csv"
FOLDS = HERE / "folds.csv"
TRAIN_FOLDS = HERE / "train_folds.csv"
META = HERE / "folds_meta.json"

N_SPLITS = 2
SEED = 42
TARGET = "attrition"
POSITIVE = "Yes"


def split_hash(ids, folds) -> str:
    """SHA-256 of the (id, fold) pairs sorted by id, independent of file format."""
    pairs = pd.DataFrame({"id": np.asarray(ids, dtype=np.int64),
                          "fold": np.asarray(folds, dtype=np.int64)}).sort_values("id")
    text = "\n".join(f"{i},{f}" for i, f in zip(pairs["id"], pairs["fold"]))
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build() -> None:
    existing = [p.name for p in (FOLDS, TRAIN_FOLDS, META) if p.exists()]
    if existing:
        sys.exit(f"Not overwriting {', '.join(existing)}: the split is made once. "
                 "Delete the files yourself to rebuild on purpose.")

    train = pd.read_csv(TRAIN)
    if "fold" in {c.lower() for c in train.columns}:
        sys.exit("train.csv already has a fold column.")
    if not train["id"].is_unique:
        sys.exit("id is not unique in train.csv.")
    labels = set(train[TARGET].unique())
    if labels != {"Yes", "No"}:
        sys.exit(f"Unexpected {TARGET} values: {sorted(labels)}")

    y = (train[TARGET] == POSITIVE).to_numpy()
    fold = np.full(len(train), -1, dtype=np.int64)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for k, (_, val) in enumerate(skf.split(np.zeros(len(train)), y)):
        fold[val] = k
    assert (fold >= 0).all(), "every row must be validated exactly once"

    pd.DataFrame({"id": train["id"], "fold": fold}).to_csv(FOLDS, index=False)

    # Append the fold to train.csv line by line, so every other value keeps its exact text.
    ids = train["id"].to_numpy()
    with open(TRAIN, encoding="utf-8") as src, open(TRAIN_FOLDS, "w", encoding="utf-8") as dst:
        dst.write(src.readline().rstrip("\r\n") + ",fold\n")
        n = 0
        for line, i, f in zip(src, ids, fold):
            if int(line.split(",", 1)[0]) != i:
                sys.exit(f"Row {n}: id in the file does not match the parsed table.")
            dst.write(line.rstrip("\r\n") + f",{f}\n")
            n += 1
    if n != len(train):
        sys.exit(f"Wrote {n} rows, expected {len(train)}.")

    per_fold = [{"fold": k,
                 "rows": int((fold == k).sum()),
                 "yes": int(y[fold == k].sum()),
                 "yes_rate": round(float(y[fold == k].mean()), 5)} for k in range(N_SPLITS)]
    meta = {
        "created": date.today().isoformat(),
        "rows": len(train),
        "n_splits": N_SPLITS,
        "method": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}) on {TARGET} == {POSITIVE}",
        "yes_rate": round(float(y.mean()), 5),
        "folds": per_fold,
        "split_sha256": split_hash(ids, fold),
        "train_csv_sha256": file_sha256(TRAIN),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    META.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


def check(path: Path) -> None:
    meta = json.loads(META.read_text())
    cols = {c.lower(): c for c in pd.read_csv(path, nrows=0).columns}
    if "id" not in cols or "fold" not in cols:
        sys.exit(f"{path.name}: needs id and fold columns.")
    df = pd.read_csv(path, usecols=[cols["id"], cols["fold"]])
    got = split_hash(df[cols["id"]], df[cols["fold"]])
    if len(df) != meta["rows"] or got != meta["split_sha256"]:
        sys.exit(f"MISMATCH {path.name}: {len(df):,} rows, split hash {got[:12]} "
                 f"(expected {meta['rows']:,} rows, {meta['split_sha256'][:12]})")
    print(f"OK {path.name}: {len(df):,} rows, split hash {got[:12]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", type=Path, metavar="FILE", help="CSV with id and fold columns to check")
    args = parser.parse_args()
    check(args.check) if args.check else build()
