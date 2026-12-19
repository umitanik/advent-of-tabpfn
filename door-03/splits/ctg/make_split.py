"""Build the CTG split once: duplicates and label conflicts removed, a locked test, grouped CV.

Source: UCI 193 Cardiotocography, CTG.xls, sheet "Raw Data". Each row is one segment of
a fetal heart-rate recording (`FileName`); 2,126 segments come from 352 recordings, so
every split keeps all segments of one recording together. Target: NSP (1 normal,
2 suspect, 3 pathologic). Rows are named by their 0-based position among the sheet's
data rows (`row`), so the xls file's sha256 is pinned in the meta.

Features are the 21 standard UCI ones, with AC, FM, UC, DL, DS, DP as per-second rates
(count / (e - b)). Two rows count as duplicates when all 21 values are equal.

  conflict  duplicate groups whose copies carry different NSP labels: every copy is
            removed, since the true label cannot be known.
  dropped   the later copies of the other duplicate groups; the first copy stays.
  locked    fold 0 of a blocked random assignment of the kept recordings (seed 42),
            about 20% of the rows, opened once at the very end.
  dev       the rest, assigned again the same way with seeds 0, 1, 2 (fold_s0, fold_s1,
            fold_s2). Method choice happens here only.

Blocked random assignment: each recording gets the worst NSP among its segments. Within
each of these three groups, recordings are sorted by how many rows of that class they
hold (then by total rows, then by a random tie-break) and cut into blocks of 5; every
block gets a random permutation of the 5 folds. So each fold receives one of the five
heaviest pathologic recordings, one of the next five, and so on, while the seeds stay
independent. (scikit-learn's StratifiedGroupKFold was tried first: it places the largest
recordings in the same fold under every seed.)

Writes into this folder:
  splits.csv   row, recording, seg_file, part (dev / locked / dropped / conflict), nsp,
               fold_s0..fold_s2 (-1 outside dev)
  meta.json    features, counts per part and fold, removed rows, hashes, versions

Usage:
  uv run python splits/ctg/make_split.py             build (refuses to overwrite)
  uv run python splits/ctg/make_split.py --check F   check that F (row, part, fold_s*) has the same split
"""

import argparse
import hashlib
import json
import platform
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
XLS = HERE.parents[1] / "data" / "ctg" / "CTG.xls"
SPLITS = HERE / "splits.csv"
META = HERE / "meta.json"

FEATURES = ["LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV", "MLTV", "Width",
            "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency"]
RATES = ["AC", "FM", "UC", "DL", "DS", "DP"]  # per second: raw count / (e - b)
N_FOLDS = 5
LOCK_SEED = 42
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


def blocked_folds(rec: pd.DataFrame, seed: int) -> pd.Series:
    """Fold 0..N_FOLDS-1 per recording (rec: index recording, columns worst, n, n1, n2, n3)."""
    rng = np.random.default_rng(seed)
    fold = pd.Series(-1, index=rec.index)
    for w in (3, 2, 1):
        sub = rec[rec["worst"] == w].copy()
        sub["tie"] = rng.random(len(sub))
        order = sub.sort_values([f"n{w}", "n", "tie"], ascending=[False, False, True]).index
        for start in range(0, len(order), N_FOLDS):
            block = order[start:start + N_FOLDS]
            fold[block] = rng.permutation(N_FOLDS)[:len(block)]
    assert (fold >= 0).all()
    return fold


def recording_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per recording (sorted by name): rows, worst NSP, and rows of each NSP class."""
    return rows.groupby("recording").agg(
        n=("nsp", "size"), worst=("nsp", "max"),
        n1=("nsp", lambda v: int((v == 1).sum())), n2=("nsp", lambda v: int((v == 2).sum())),
        n3=("nsp", lambda v: int((v == 3).sum()))).sort_index()


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The sheet's data rows, and the 21 features computed from them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas warns that the xlrd engine is deprecated
        raw = pd.read_excel(XLS, sheet_name="Raw Data")
    raw = raw.dropna(subset=["FileName", "NSP"]).reset_index(drop=True)
    X = raw[FEATURES].astype(float).copy()
    duration = raw["e"] - raw["b"]
    for c in RATES:
        X[c] = raw[c] / duration
    return raw, X


def build() -> None:
    existing = [p.name for p in (SPLITS, META) if p.exists()]
    if existing:
        sys.exit(f"Not overwriting {', '.join(existing)}: the split is made once. "
                 "Delete the files yourself to rebuild on purpose.")

    raw, X = load()
    y = raw["NSP"].astype(int)
    rec = raw["FileName"].astype(str)

    # Duplicates: equal on all 21 features.
    key = X.astype(str).agg("|".join, axis=1)
    if (rec.groupby(key).transform("nunique") > 1).any():
        sys.exit("A duplicate group spans two recordings; the design assumes duplicates stay inside one.")
    conflict = y.groupby(key).transform("nunique") > 1
    later = key.duplicated(keep="first") & ~conflict
    first_of = pd.Series(raw.index[~key.duplicated(keep="first")], index=key[~key.duplicated(keep="first")])

    part = pd.Series("dev", index=raw.index)
    part[conflict] = "conflict"
    part[later] = "dropped"
    removed_conflict = [{"row": int(r), "recording": rec[r], "seg_file": str(raw.at[r, "SegFile"]),
                         "b": float(raw.at[r, "b"]), "e": float(raw.at[r, "e"]),
                         "nsp": int(y[r]), "class": int(raw.at[r, "CLASS"])} for r in raw.index[conflict]]
    removed_dup = [{"row": int(r), "same_as": int(first_of[key[r]]), "recording": rec[r], "nsp": int(y[r])}
                   for r in raw.index[later]]

    # Locked test: fold 0 of a blocked random assignment of all kept recordings.
    out = pd.DataFrame({"row": raw.index, "recording": rec.to_numpy(), "seg_file": raw["SegFile"].astype(str),
                        "part": part.to_numpy(), "nsp": y.to_numpy()})
    lock_fold = blocked_folds(recording_table(out[out["part"] == "dev"]), LOCK_SEED)
    locked_recs = lock_fold.index[lock_fold == 0]
    out.loc[(out["part"] == "dev") & out["recording"].isin(locked_recs), "part"] = "locked"

    # Dev CV: the same blocked random assignment over the dev recordings, one per seed.
    dev = out.index[out["part"] == "dev"]
    dev_recs = recording_table(out.loc[dev])
    for seed, col in zip(CV_SEEDS, FOLD_COLS):
        out[col] = -1
        out.loc[dev, col] = out.loc[dev, "recording"].map(blocked_folds(dev_recs, seed)).to_numpy()

    # Checks.
    assert out["row"].is_unique and len(out) == len(raw)
    in_use = out[out["part"].isin(["dev", "locked"])]
    assert in_use.groupby("recording")["part"].nunique().max() == 1, "a recording sits in both locked and dev"
    assert not key[in_use["row"]].duplicated().any(), "a duplicate survived"
    for col in FOLD_COLS:
        assert ((out["part"] == "dev") == (out[col] >= 0)).all(), col
        assert out[out["part"] == "dev"].groupby("recording")[col].nunique().max() == 1, f"{col}: recording split"

    def counts(d: pd.DataFrame) -> dict:
        nsp = d["nsp"].value_counts().reindex([1, 2, 3], fill_value=0)
        return {"rows": len(d), "recordings": int(d["recording"].nunique()),
                "nsp_1_2_3": [int(v) for v in nsp],
                "recordings_with_pathologic": int(d.loc[d["nsp"] == 3, "recording"].nunique())}

    meta = {
        "created": date.today().isoformat(),
        "source": "UCI 193 Cardiotocography, CTG.xls sheet 'Raw Data'; target NSP (1 normal, 2 suspect, 3 pathologic)",
        "rows_in_file": len(raw),
        "recordings_in_file": int(rec.nunique()),
        "features": {"names": FEATURES, "per_second_rates": RATES,
                     "note": "rates = raw count / (e - b); do not use CLASS, A..SUSP (label copies), "
                             "LBE (= LB), DR (always 0), b, e, Date"},
        "design": {
            "conflict": "duplicate groups (all 21 features equal) with different NSP: every copy removed",
            "dropped": "later copies of the other duplicate groups; first copy kept",
            "assignment": "blocked random assignment of recordings: within each worst-NSP group, recordings "
                          "sorted by rows of that class (then total rows, then a random tie-break) are cut into "
                          f"blocks of {N_FOLDS}; each block gets a random permutation of the folds "
                          "(numpy default_rng(seed))",
            "locked": f"fold 0 of the assignment over all kept recordings, seed {LOCK_SEED}",
            "dev": f"the assignment over the dev recordings, seeds {list(CV_SEEDS)}",
        },
        "parts": {p: counts(out[out["part"] == p]) for p in ("dev", "locked", "dropped", "conflict")},
        "kept": counts(in_use),
        "dev_folds": {col: [counts(out[out[col] == k]) for k in range(N_FOLDS)] for col in FOLD_COLS},
        "removed_conflict_rows": removed_conflict,
        "removed_duplicate_rows": removed_dup,
        "locked_recordings": sorted(out.loc[out["part"] == "locked", "recording"].unique().tolist()),
        "split_sha256": split_hash(out),
        "xls_sha256": file_sha256(XLS),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__},
    }
    # Write only once everything is computed, so a failed run leaves no partial split.
    out.to_csv(SPLITS, index=False)
    META.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("rows_in_file", "recordings_in_file", "parts", "kept")}, indent=2))
    for col in FOLD_COLS:
        print(col, [(f["rows"], f["recordings"], f["nsp_1_2_3"], f["recordings_with_pathologic"])
                    for f in meta["dev_folds"][col]])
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
    if file_sha256(XLS) != meta["xls_sha256"]:
        sys.exit(f"MISMATCH: {XLS.name} is not the file the split was built on, so row numbers may not match.")
    print(f"OK {path.name}: {len(df):,} rows, split hash {got[:12]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", type=Path, metavar="FILE", help="CSV with row, part and fold_s* columns")
    args = parser.parse_args()
    check(args.check) if args.check else build()
