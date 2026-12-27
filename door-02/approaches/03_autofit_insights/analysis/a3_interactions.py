"""Interactions: do pairs of columns carry more than their parts?

Outputs (out/):
  pairs.csv        every column pair: AUC of an additive model of the two
                   (8 bins each) vs their joint 8x8 table, out of fold
  additivity.json  gradient-boosted trees limited to 1 split per tree
                   (additive), depth 2 (pairs) and unlimited, out of fold
  corr_shift.csv   numeric column pairs whose correlation differs most
                   between train and original
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common import CAT, OUT, load, logit, numeric, qbin

tr, te, og, feats, y, yo = load()
fold = tr["fold"].to_numpy()
num = numeric(feats)
prior = y.mean()

codes = {f: pd.factorize(qbin(tr[f], q=8))[0] for f in feats}


def rates(c, mask, smooth=20.0):
    s = np.bincount(c[mask], weights=y[mask], minlength=c.max() + 1)
    n = np.bincount(c[mask], minlength=c.max() + 1)
    return (s + smooth * prior) / (n + smooth)


rows = []
for f1, f2 in combinations(feats, 2):
    c1, c2 = codes[f1], codes[f2]
    c12 = c1 * (c2.max() + 1) + c2
    r = {"f1": f1, "f2": f2}
    aa, a2, la, l2 = [], [], [], []
    for k in (0, 1):
        A, V = fold != k, fold == k
        r1, r2, r12 = rates(c1, A), rates(c2, A), rates(c12, A)
        XA = np.c_[logit(r1[c1[A]]), logit(r2[c2[A]])]
        XV = np.c_[logit(r1[c1[V]]), logit(r2[c2[V]])]
        lr = LogisticRegression(C=1e4).fit(XA, y[A])
        p_add = lr.predict_proba(XV)[:, 1]
        p_2d = r12[c12[V]]
        aa.append(roc_auc_score(y[V], p_add)); a2.append(roc_auc_score(y[V], p_2d))
        la.append(log_loss(y[V], p_add)); l2.append(log_loss(y[V], p_2d))
    r["auc_additive"], r["auc_joint"] = np.mean(aa), np.mean(a2)
    r["auc_gain"] = r["auc_joint"] - r["auc_additive"]
    r["logloss_gain"] = np.mean(la) - np.mean(l2)
    rows.append(r)
pairs = pd.DataFrame(rows).sort_values("logloss_gain", ascending=False)
pairs.to_csv(OUT / "pairs.csv", index=False)

# trees: additive vs pairwise vs free
def frame(d):
    X = d[feats].copy()
    for c in CAT:
        X[c] = pd.Categorical(X[c].astype(str), categories=sorted(tr[c].astype(str).unique()))
    return X


X = frame(tr)
add = {}
for name, kw in {"stumps_additive": dict(max_depth=1, learning_rate=0.3, max_iter=3000),
                 "depth2_pairs": dict(max_depth=2, learning_rate=0.2, max_iter=3000),
                 "free_31_leaves": dict(learning_rate=0.1, max_iter=3000)}.items():
    p = np.empty(len(y))
    iters = []
    for k in (0, 1):
        A, V = fold != k, fold == k
        m = HistGradientBoostingClassifier(categorical_features="from_dtype", early_stopping=True,
                                           validation_fraction=0.1, n_iter_no_change=50,
                                           random_state=0, **kw)
        m.fit(X[A], y[A])
        p[V] = m.predict_proba(X[V])[:, 1]
        iters.append(int(m.n_iter_))
    add[name] = {"oof_auc": roc_auc_score(y, p), "iterations": iters,
                 "fold_auc": [roc_auc_score(y[fold == k], p[fold == k]) for k in (0, 1)]}
    np.save(OUT / f"oof_hgb_{name}.npy", p)
    print(name, add[name], flush=True)
(OUT / "additivity.json").write_text(json.dumps(add, indent=2))

# correlation shift train vs original
ct, co = tr[num].corr(), og[num].corr()
cs = [{"f1": a, "f2": b, "corr_train": ct.loc[a, b], "corr_original": co.loc[a, b],
       "diff": ct.loc[a, b] - co.loc[a, b]} for a, b in combinations(num, 2)]
cs = pd.DataFrame(cs).assign(absdiff=lambda d: d["diff"].abs()).sort_values("absdiff", ascending=False)
cs.to_csv(OUT / "corr_shift.csv", index=False)

pd.set_option("display.width", 200)
print(pairs.head(20).round(5).to_string(index=False))
print("pairs with auc_gain > 0.001:", int((pairs.auc_gain > 0.001).sum()), "of", len(pairs))
print(cs.head(12).round(3).to_string(index=False))
