"""Where plain TabPFN (Approach 2's baseline, 001_baseline) leaves signal.

Uses Approach 2's saved out-of-fold predictions on the shared 2 folds. A
correction is always fit on one fold's rows and scored on the other fold's
rows, so no row's label is used to score itself.

Outputs (out/):
  baseline_calibration.csv  per column bin: rows, actual rate, mean prediction
  baseline_correction.csv   per column: pooled AUC after a per-bin offset on
                            top of the baseline's logit, fit on the other fold
  baseline_pair_correction.csv  the same for the top column pairs (a3)
  baseline_residual.json    tree model on [baseline logit + all columns]
  worst_errors.csv          what the most confidently wrong rows share
  deney2_members.csv        Approach 2's other experiments vs the baseline
"""
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import CAT, OUT, ROOT, load, logit, numeric, qbin, raw_key

tr, te, og, feats, y, yo = load()
fold = tr["fold"].to_numpy()
num = numeric(feats)
EXP = ROOT / "approaches/02_autofit_plain/experiments"


def oof(name):
    idx = np.load(EXP / name / "oof_indices.npy")
    pr = np.load(EXP / name / "oof_probas.npy")[0][:, 1]
    p = np.full(len(tr), np.nan)
    p[idx] = pr
    return p


p = oof("001_baseline")
z = logit(p)
base_auc = roc_auc_score(y, p)
print("baseline OOF AUC", round(base_auc, 6))

# --- calibration per bin
cal = []
for f in feats:
    key = raw_key(tr[f], max_levels=30, q=10)
    g = pd.DataFrame({"k": key, "y": y, "p": p}).groupby("k").agg(rows=("y", "size"), rate=("y", "mean"), pred=("p", "mean"))
    g["diff"] = g["rate"] - g["pred"]
    g["z"] = g["diff"] / np.sqrt(g["pred"] * (1 - g["pred"]) / g["rows"])
    for k, r in g.iterrows():
        cal.append({"feature": f, "bin": k, **r.to_dict()})
cal = pd.DataFrame(cal)
cal.to_csv(OUT / "baseline_calibration.csv", index=False)


def corrected_auc(key):
    """Per-bin offset on the baseline logit, fit on one fold, applied to the other."""
    codes = pd.factorize(pd.Series(np.asarray(key)))[0]
    oh = sparse.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)))
    X = sparse.hstack([sparse.csr_matrix(z[:, None]), oh]).tocsr()
    q = np.empty(len(y))
    for k in (0, 1):
        A, V = fold != k, fold == k
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[A], y[A])
        q[V] = lr.predict_proba(X[V])[:, 1]
    return roc_auc_score(y, q), q


# reference: the offset model with no column (only recalibrates the logit)
_, q0 = corrected_auc(np.zeros(len(y), dtype=int))
ref_auc = roc_auc_score(y, q0)
rows = []
for f in feats:
    a, _ = corrected_auc(raw_key(tr[f], max_levels=400, q=50))
    rows.append({"feature": f, "auc_corrected": a, "gain_vs_baseline": a - base_auc})
corr = pd.DataFrame(rows).sort_values("gain_vs_baseline", ascending=False)
corr.to_csv(OUT / "baseline_correction.csv", index=False)
print("recalibration only:", round(ref_auc, 6))
print(corr.head(12).round(6).to_string(index=False), flush=True)

# --- pairs: the 15 strongest pairs from a3
pairs = pd.read_csv(OUT / "pairs.csv").head(15)
prow = []
for _, r in pairs.iterrows():
    k = qbin(tr[r.f1], q=8).to_numpy() + "|" + qbin(tr[r.f2], q=8).to_numpy()
    a, _ = corrected_auc(k)
    prow.append({"f1": r.f1, "f2": r.f2, "auc_corrected": a, "gain_vs_baseline": a - base_auc})
pd.DataFrame(prow).sort_values("gain_vs_baseline", ascending=False).to_csv(OUT / "baseline_pair_correction.csv", index=False)
print(pd.DataFrame(prow).sort_values("gain_vs_baseline", ascending=False).round(6).to_string(index=False), flush=True)

# --- residual ceiling: trees on [baseline logit + all columns], cross-fit
X = tr[feats].copy()
for c in CAT:
    X[c] = pd.Categorical(X[c].astype(str))
X["baseline_logit"] = z
res = {"baseline_oof_auc": base_auc, "recalibration_only_auc": ref_auc}
for name, kw in {"trees_on_baseline_plus_columns": dict(learning_rate=0.05, max_iter=2000),
                 "trees_on_baseline_plus_columns_depth2": dict(max_depth=2, learning_rate=0.1, max_iter=2000)}.items():
    q = np.empty(len(y))
    for k in (0, 1):
        A, V = fold != k, fold == k
        m = HistGradientBoostingClassifier(categorical_features="from_dtype", early_stopping=True,
                                           validation_fraction=0.1, n_iter_no_change=50, random_state=0, **kw)
        m.fit(X[A], y[A])
        q[V] = m.predict_proba(X[V])[:, 1]
    res[name] = {"oof_auc": roc_auc_score(y, q),
                 "fold_auc": [roc_auc_score(y[fold == k], q[fold == k]) for k in (0, 1)]}
    print(name, res[name], flush=True)
hgb_free = np.load(OUT / "oof_hgb_free_31_leaves.npy")
res["trees_alone_oof_auc"] = roc_auc_score(y, hgb_free)
res["spearman_trees_vs_baseline"] = spearmanr(hgb_free, p).statistic
for w in (0.2, 0.3, 0.5):
    from scipy.stats import rankdata
    b = (1 - w) * rankdata(p) + w * rankdata(hgb_free)
    res[f"rank_blend_baseline_trees_w{w}"] = roc_auc_score(y, b)
(OUT / "baseline_residual.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2), flush=True)

# --- most confidently wrong rows
ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
top = ll >= np.quantile(ll, 0.99)
miss = top & (y == 1)   # leavers given a low chance
alarm = top & (y == 0)  # stayers given a high chance
w = []
for f in num:
    sd = tr[f].std()
    w.append({"feature": f, "kind": "numeric",
              "missed_leavers_vs_all_leavers_sd": (tr[f][miss].mean() - tr[f][y == 1].mean()) / sd,
              "false_alarms_vs_all_stayers_sd": (tr[f][alarm].mean() - tr[f][y == 0].mean()) / sd})
for f in CAT:
    s = tr[f].astype(str)
    for v in s.unique():
        a = (s[miss] == v).mean() / max((s[y == 1] == v).mean(), 1e-9)
        b = (s[alarm] == v).mean() / max((s[y == 0] == v).mean(), 1e-9)
        w.append({"feature": f"{f}={v}", "kind": "category",
                  "missed_leavers_vs_all_leavers_ratio": a, "false_alarms_vs_all_stayers_ratio": b})
w = pd.DataFrame(w)
w.to_csv(OUT / "worst_errors.csv", index=False)
print(f"worst 1%: {top.sum()} rows, {miss.sum()} missed leavers (mean pred {p[miss].mean():.3f}), "
      f"{alarm.sum()} false alarms (mean pred {p[alarm].mean():.3f})")
print(w[w.kind == "numeric"].round(3).sort_values("missed_leavers_vs_all_leavers_sd").to_string(index=False))

# --- Approach 2's other experiments vs the baseline
mem = []
for e in ["003_orig_value_te_fixed", "004_value_freq", "005_hr_ratios"]:
    q = oof(e)
    mem.append({"experiment": e, "oof_auc": roc_auc_score(y, q),
                "spearman_with_baseline": spearmanr(q, p).statistic,
                "mean_abs_diff": float(np.abs(q - p).mean()),
                "auc_mean_with_baseline": roc_auc_score(y, (q + p) / 2)})
pd.DataFrame(mem).to_csv(OUT / "deney2_members.csv", index=False)
print(pd.DataFrame(mem).round(6).to_string(index=False))
