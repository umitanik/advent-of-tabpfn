"""Normal EDA: overview, single-column signal and shape, categories.

Outputs (out/):
  overview.csv     dtype, levels and ranges in train / test / original
  univariate.csv   per column: AUC of the raw value, out-of-fold AUC of its
                   per-value attrition rate, shape of the rate over deciles
  shapes.csv       attrition rate per decile (numeric) in train and original
  categories.csv   per category value: rows and attrition rate, train and original
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import CAT, OUT, load, numeric, oof_rate, raw_key

tr, te, og, feats, y, yo = load()
fold = tr["fold"].to_numpy()
num = numeric(feats)

# --- overview
rows = []
for f in feats:
    r = {"feature": f, "kind": "categorical" if f in CAT else "numeric",
         "levels_train": tr[f].nunique(), "levels_test": te[f].nunique(),
         "levels_original": og[f].nunique(),
         "missing_train": int(tr[f].isna().sum()), "missing_test": int(te[f].isna().sum())}
    if f in num:
        for name, d in (("train", tr), ("test", te), ("original", og)):
            r[f"min_{name}"], r[f"max_{name}"] = d[f].min(), d[f].max()
        r["share_non_integer_train"] = float((tr[f] % 1 != 0).mean())
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "overview.csv", index=False)

# --- single-column signal
uni, shapes = [], []
for f in feats:
    r = {"feature": f}
    if f in num:
        a = roc_auc_score(y, tr[f])
        r["auc_raw"] = max(a, 1 - a)
        r["direction"] = "higher -> more attrition" if a >= 0.5 else "higher -> less attrition"
    r["auc_value_rate_oof"] = roc_auc_score(y, oof_rate(raw_key(tr[f]), y, fold))
    if f in num:
        edges = np.unique(np.quantile(tr[f], np.linspace(0, 1, 11)))
        b_tr = np.searchsorted(edges[1:-1], tr[f], side="right")
        b_og = np.searchsorted(edges[1:-1], og[f], side="right")
        g = pd.DataFrame({"b": b_tr, "y": y}).groupby("b")["y"].agg(["mean", "count"])
        go = pd.DataFrame({"b": b_og, "y": yo}).groupby("b")["y"].agg(["mean", "count"])
        for b in g.index:
            lo = edges[b]
            hi = edges[b + 1] if b + 1 < len(edges) else edges[-1]
            shapes.append({"feature": f, "bin": int(b), "from": lo, "to": hi,
                           "rows_train": int(g.loc[b, "count"]), "rate_train": g.loc[b, "mean"],
                           "rows_original": int(go["count"].get(b, 0)),
                           "rate_original": go["mean"].get(b, np.nan)})
        rho = spearmanr(g.index, g["mean"]).statistic if len(g) > 2 else np.nan
        d = np.diff(g["mean"].to_numpy())
        d = d[np.abs(d) > 0.005]
        r["deciles"] = len(g)
        r["decile_rate_min"], r["decile_rate_max"] = g["mean"].min(), g["mean"].max()
        r["decile_spearman"] = rho
        r["decile_direction_changes"] = int((np.sign(d[1:]) != np.sign(d[:-1])).sum()) if len(d) > 1 else 0
    uni.append(r)
uni = pd.DataFrame(uni).sort_values("auc_value_rate_oof", ascending=False)
uni["nonmonotone_gain"] = uni["auc_value_rate_oof"] - uni["auc_raw"]
uni.to_csv(OUT / "univariate.csv", index=False)
pd.DataFrame(shapes).to_csv(OUT / "shapes.csv", index=False)

# --- categories
cats = []
for f in CAT:
    g = pd.DataFrame({"v": tr[f].astype(str), "y": y}).groupby("v")["y"].agg(["mean", "count"])
    go = pd.DataFrame({"v": og[f].astype(str), "y": yo}).groupby("v")["y"].agg(["mean", "count"])
    gt = te[f].astype(str).value_counts()
    for v in g.index:
        cats.append({"feature": f, "value": v, "rows_train": int(g.loc[v, "count"]),
                     "rate_train": g.loc[v, "mean"], "rows_test": int(gt.get(v, 0)),
                     "rows_original": int(go["count"].get(v, 0)),
                     "rate_original": go["mean"].get(v, np.nan)})
pd.DataFrame(cats).to_csv(OUT / "categories.csv", index=False)

pd.set_option("display.width", 200)
print(f"train {len(tr):,} rows, attrition {y.mean():.4f}; original {len(og):,}, attrition {yo.mean():.4f}; test {len(te):,}")
print(uni[["feature", "auc_raw", "auc_value_rate_oof", "nonmonotone_gain", "decile_spearman",
           "decile_direction_changes", "decile_rate_min", "decile_rate_max"]].round(4).to_string(index=False))
