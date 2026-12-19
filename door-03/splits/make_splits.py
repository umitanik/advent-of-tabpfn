"""Build the Door 03 split once: a locked test of unseen prompts plus repeated grouped CV.

The hidden Kaggle test uses prompts that are not in train.csv, so every split here
keeps all passages of one prompt together. The design:

  locked  30 prompts (540 passages, 30 per model), opened once at the very end.
          Chosen per topic in proportion to the topic's size, so the locked test
          has the same topic mix as the data. p002 (17 passages, no claude-fable-5)
          is never locked, so every model has exactly 30 locked passages.
  dev     the other 120 prompts. 5 folds by prompt, balanced by topic, repeated
          with 3 seeds (fold_s0, fold_s1, fold_s2). Method choice happens here only.

Topics come from clustering each prompt's passages (TF-IDF + k-means, 6 clusters).
The clustering reads only the text, never `model`, and serves only to balance the
split. The saved files are the source of truth: another scikit-learn version may
cluster or split differently with the same seeds.

Writes into this folder:
  prompts.csv        prompt_id, n_passages, topic, part, fold_s0..fold_s2
  splits.csv         id, prompt_id, part, fold_s0..fold_s2   (fold is -1 for locked rows)
  splits_meta.json   counts per part, fold and topic, topic terms, hashes, versions

Usage:
  uv run python splits/make_splits.py             build (refuses to overwrite)
  uv run python splits/make_splits.py --check F   check that F (id, part, fold_s*) has the same split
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
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "data" / "train.csv"
PROMPTS = HERE / "prompts.csv"
SPLITS = HERE / "splits.csv"
META = HERE / "splits_meta.json"

N_TOPICS = 6
TOPIC_SEED = 0
LOCKED_PROMPTS = 30
LOCK_SEED = 42
N_FOLDS = 5
CV_SEEDS = (0, 1, 2)
FOLD_COLS = [f"fold_s{s}" for s in CV_SEEDS]


def split_hash(df: pd.DataFrame) -> str:
    """SHA-256 of (id, part, folds) sorted by id, independent of file format."""
    d = df[["id", "part", *FOLD_COLS]].sort_values("id")
    lines = d["id"].astype(str) + "," + d["part"].astype(str)
    for c in FOLD_COLS:
        lines = lines + "," + d[c].astype(int).astype(str)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def topics(train: pd.DataFrame) -> tuple[pd.Series, dict]:
    """One document per prompt (all its passages joined), clustered into N_TOPICS."""
    docs = train.groupby("prompt_id")["text"].apply(" ".join).sort_index()
    vec = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.3, sublinear_tf=True)
    X = vec.fit_transform(docs.to_numpy())
    km = KMeans(n_clusters=N_TOPICS, n_init=20, random_state=TOPIC_SEED).fit(X)
    terms = np.array(vec.get_feature_names_out())
    top = {int(c): terms[np.argsort(km.cluster_centers_[c])[::-1][:10]].tolist()
           for c in range(N_TOPICS)}
    return pd.Series(km.labels_, index=docs.index, name="topic"), top


def locked_quota(sizes: pd.Series) -> pd.Series:
    """Largest-remainder share of LOCKED_PROMPTS per topic, proportional to topic size."""
    exact = sizes * LOCKED_PROMPTS / sizes.sum()
    quota = np.floor(exact).astype(int)
    rest = LOCKED_PROMPTS - quota.sum()
    order = (exact - quota).sort_values(ascending=False, kind="stable").index
    quota[order[:rest]] += 1
    return quota


def build() -> None:
    existing = [p.name for p in (PROMPTS, SPLITS, META) if p.exists()]
    if existing:
        sys.exit(f"Not overwriting {', '.join(existing)}: the split is made once. "
                 "Delete the files yourself to rebuild on purpose.")

    train = pd.read_csv(TRAIN)
    if not train["id"].is_unique:
        sys.exit("id is not unique in train.csv.")
    models = sorted(train["model"].unique())

    # Prompt table: size, completeness, topic.
    prompts = train.groupby("prompt_id").agg(n_passages=("id", "size"),
                                             n_models=("model", "nunique"))
    if (prompts["n_passages"] != prompts["n_models"]).any():
        sys.exit("Some prompt has two passages from the same model; the design assumes one.")
    prompts["complete"] = prompts["n_models"] == len(models)
    prompts["topic"], top_terms = topics(train)

    # Locked test: per topic, its share of 30 prompts, drawn from complete prompts only.
    quota = locked_quota(prompts.groupby("topic").size())
    rng = np.random.default_rng(LOCK_SEED)
    locked = []
    for t, q in quota.items():
        pool = prompts.index[(prompts["topic"] == t) & prompts["complete"]].sort_values()
        if len(pool) < q:
            sys.exit(f"Topic {t}: needs {q} locked prompts, has {len(pool)} complete ones.")
        locked += sorted(rng.choice(pool.to_numpy(), size=q, replace=False).tolist())
    prompts["part"] = np.where(prompts.index.isin(locked), "locked", "dev")

    # Dev CV: 5 folds by prompt, stratified by topic, one assignment per seed.
    dev = prompts[prompts["part"] == "dev"].sort_index()
    for seed, col in zip(CV_SEEDS, FOLD_COLS):
        prompts[col] = -1
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for k, (_, val) in enumerate(skf.split(np.zeros(len(dev)), dev["topic"])):
            prompts.loc[dev.index[val], col] = k

    # Row-level split.
    rows = train[["id", "prompt_id", "model"]].merge(
        prompts[["part", *FOLD_COLS]], left_on="prompt_id", right_index=True, how="left")
    assert rows["part"].notna().all(), "every row needs a part"
    for col in FOLD_COLS:
        assert ((rows["part"] == "locked") == (rows[col] == -1)).all(), col
        assert rows.loc[rows["part"] == "dev", col].between(0, N_FOLDS - 1).all(), col

    locked_rows = rows[rows["part"] == "locked"]
    per_model_locked = locked_rows["model"].value_counts().reindex(models, fill_value=0)
    assert len(locked) == LOCKED_PROMPTS
    assert per_model_locked.nunique() == 1, "every model must have the same number of locked passages"

    out_prompts = prompts.reset_index()[["prompt_id", "n_passages", "topic", "part", *FOLD_COLS]]
    out_splits = rows[["id", "prompt_id", "part", *FOLD_COLS]]

    def fold_summary(col: str) -> list[dict]:
        d = rows[rows["part"] == "dev"]
        out = []
        for k in range(N_FOLDS):
            f = d[d[col] == k]
            pm = f["model"].value_counts().reindex(models, fill_value=0)
            out.append({"fold": k, "prompts": int(f["prompt_id"].nunique()), "rows": len(f),
                        "per_model_min": int(pm.min()), "per_model_max": int(pm.max()),
                        "prompts_per_topic": {int(t): int(n) for t, n in
                                              prompts.loc[prompts[col] == k, "topic"]
                                              .value_counts().sort_index().items()}})
        return out

    meta = {
        "created": date.today().isoformat(),
        "rows": len(rows),
        "prompts": len(prompts),
        "models": len(models),
        "design": {
            "locked": f"{LOCKED_PROMPTS} complete prompts, per-topic share by largest remainder, "
                      f"drawn with numpy default_rng({LOCK_SEED})",
            "dev": f"StratifiedKFold(n_splits={N_FOLDS}, shuffle=True, random_state=seed) over dev "
                   f"prompts, stratified by topic, seeds {list(CV_SEEDS)}",
            "topics": f"TfidfVectorizer(stop_words='english', min_df=2, max_df=0.3, sublinear_tf=True) "
                      f"on each prompt's joined passages + KMeans(n_clusters={N_TOPICS}, n_init=20, "
                      f"random_state={TOPIC_SEED}); text only, labels never read",
        },
        "topics": {int(t): {"prompts": int((prompts["topic"] == t).sum()),
                            "locked": int(((prompts["topic"] == t) & (prompts["part"] == "locked")).sum()),
                            "top_terms": top_terms[int(t)]} for t in range(N_TOPICS)},
        "locked": {"prompts": LOCKED_PROMPTS, "rows": len(locked_rows),
                   "per_model": int(per_model_locked.iloc[0]), "prompt_ids": sorted(locked)},
        "dev": {"prompts": int((prompts["part"] == "dev").sum()),
                "rows": int((rows["part"] == "dev").sum()),
                "folds": {col: fold_summary(col) for col in FOLD_COLS}},
        "split_sha256": split_hash(out_splits),
        "train_csv_sha256": file_sha256(TRAIN),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    # Write only once everything is computed, so a failed run leaves no partial split.
    out_prompts.to_csv(PROMPTS, index=False)
    out_splits.to_csv(SPLITS, index=False)
    META.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("rows", "prompts", "topics", "split_sha256")}, indent=2))
    print(f"locked: {meta['locked']['prompts']} prompts, {meta['locked']['rows']} rows, "
          f"{meta['locked']['per_model']} per model")
    for col in FOLD_COLS:
        print(col, [(f["prompts"], f["rows"], f["per_model_min"], f["per_model_max"])
                    for f in meta["dev"]["folds"][col]])


def check(path: Path) -> None:
    meta = json.loads(META.read_text())
    df = pd.read_csv(path)
    missing = [c for c in ("id", "part", *FOLD_COLS) if c not in df.columns]
    if missing:
        sys.exit(f"{path.name}: missing columns {missing}")
    got = split_hash(df)
    if len(df) != meta["rows"] or got != meta["split_sha256"]:
        sys.exit(f"MISMATCH {path.name}: {len(df):,} rows, split hash {got[:12]} "
                 f"(expected {meta['rows']:,} rows, {meta['split_sha256'][:12]})")
    print(f"OK {path.name}: {len(df):,} rows, split hash {got[:12]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", type=Path, metavar="FILE", help="CSV with id, part and fold_s* columns")
    args = parser.parse_args()
    check(args.check) if args.check else build()
