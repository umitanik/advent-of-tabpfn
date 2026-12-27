"""Traces of the synthetic generator: train vs test vs original.

Outputs (out/):
  synthetic.json         adversarial AUCs, caps, logical inconsistencies
  adversarial_cols.csv   per column: how well it alone tells train from original
  value_rate_agreement.csv  per column: does a value's attrition rate in
                         original match its rate in train (weighted corr, slope)
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import CAT, OUT, load, numeric, oof_rate, qbin

tr, te, og, feats, y, yo = load()
num = numeric(feats)
res = {}


def as_model_frame(d):
    X = d[feats].copy()
    for c in CAT:
        X[c] = pd.Categorical(X[c].astype(str), categories=sorted(tr[c].astype(str).unique()))
    return X


def adversarial(a, b, seed=0):
    X = pd.concat([as_model_frame(a), as_model_frame(b)], ignore_index=True)
    s = np.r_[np.zeros(len(a)), np.ones(len(b))]
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                       categorical_features="from_dtype", random_state=seed)
    p = cross_val_predict(m, X, s, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return roc_auc_score(s, p)


rng = np.random.default_rng(0)
tr_s = tr.iloc[rng.choice(len(tr), 200_000, replace=False)]
te_s = te.iloc[rng.choice(len(te), 200_000, replace=False)]
res["adversarial_auc_train_vs_test"] = adversarial(tr_s, te_s)
tr_5k = tr.iloc[rng.choice(len(tr), 50_000, replace=False)]
res["adversarial_auc_train_vs_original"] = adversarial(tr_5k, og)

# per column: train (50k sample) vs original, value-rate AUC out of fold
both = pd.concat([tr_5k[feats], og[feats]], ignore_index=True)
src = np.r_[np.zeros(len(tr_5k)), np.ones(len(og))].astype(int)
f5 = np.r_[np.arange(len(tr_5k)) % 2, np.arange(len(og)) % 2]
adv = []
for f in feats:
    key = qbin(both[f], q=20, ref=tr[f]) if f in num and tr[f].nunique() > 400 else both[f].astype(str)
    adv.append({"feature": f, "auc_train_vs_original": roc_auc_score(src, oof_rate(key, src, f5, smooth=5))})
pd.DataFrame(adv).sort_values("auc_train_vs_original", ascending=False).to_csv(OUT / "adversarial_cols.csv", index=False)

# per-value attrition rate: original vs train
agree = []
for f in feats:
    if f in num and tr[f].nunique() > 400:
        kt, ko = qbin(tr[f], q=20), qbin(og[f], q=20, ref=tr[f])
    elif f in num and tr[f].nunique() > 40:
        kt, ko = qbin(tr[f], q=20), qbin(og[f], q=20, ref=tr[f])
    else:
        kt, ko = tr[f].astype(str), og[f].astype(str)
    gt = pd.DataFrame({"k": kt.to_numpy(), "y": y}).groupby("k")["y"].mean()
    go = pd.DataFrame({"k": ko.to_numpy(), "y": yo}).groupby("k")["y"].agg(["mean", "count"])
    go = go[go["count"] >= 30]
    j = go.join(gt.rename("rate_train"), how="inner")
    if len(j) < 3:
        continue
    w = j["count"].to_numpy()
    a, b = j["mean"].to_numpy(), j["rate_train"].to_numpy()
    am, bm = np.average(a, weights=w), np.average(b, weights=w)
    cov = np.average((a - am) * (b - bm), weights=w)
    corr = cov / np.sqrt(np.average((a - am) ** 2, weights=w) * np.average((b - bm) ** 2, weights=w))
    slope = cov / np.average((a - am) ** 2, weights=w)  # train rate per unit of original rate
    agree.append({"feature": f, "groups": len(j), "weighted_corr": corr,
                  "slope_train_on_original": slope,
                  "spread_original": np.sqrt(np.average((a - am) ** 2, weights=w)),
                  "spread_train": np.sqrt(np.average((b - bm) ** 2, weights=w))})
pd.DataFrame(agree).sort_values("weighted_corr").to_csv(OUT / "value_rate_agreement.csv", index=False)

# caps: train max below original max
caps = {}
for f in num:
    if og[f].max() > tr[f].max() and (og[f] > tr[f].max()).mean() > 0.001:
        at = tr[f] == tr[f].max()
        caps[f] = {"train_max": float(tr[f].max()), "test_max": float(te[f].max()),
                   "original_max": float(og[f].max()),
                   "original_share_above_train_max": float((og[f] > tr[f].max()).mean()),
                   "train_share_at_max": float(at.mean()), "test_share_at_max": float((te[f] == te[f].max()).mean()),
                   "original_share_at_or_above": float((og[f] >= tr[f].max()).mean()),
                   "rate_at_max": float(y[at].mean()), "rate_below_max": float(y[~at].mean()),
                   "original_rate_at_or_above": float(yo[og[f] >= tr[f].max()].mean())}
res["caps"] = caps

# logical inconsistencies
rules = {
    "years_at_company > total_working_years": lambda d: d.years_at_company > d.total_working_years,
    "years_since_promotion > years_at_company": lambda d: d.years_since_promotion > d.years_at_company,
    "total_working_years > age - 16": lambda d: d.total_working_years > d.age - 16,
}
inc = {}
for name, rule in rules.items():
    mt, mte, mo = rule(tr), rule(te), rule(og)
    inc[name] = {"train_share": float(mt.mean()), "test_share": float(mte.mean()),
                 "original_share": float(mo.mean()),
                 "rate_train_if_true": float(y[mt].mean()) if mt.any() else None,
                 "rate_train_if_false": float(y[~mt].mean()),
                 "rate_original_if_true": float(yo[mo].mean()) if mo.any() else None}
res["inconsistencies"] = inc

# exact value overlap
res["train_rows_equal_to_an_original_row"] = int(tr[feats].astype(str).agg("|".join, axis=1)
                                                 .isin(set(og[feats].astype(str).agg("|".join, axis=1))).sum())

(OUT / "synthetic.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
pd.set_option("display.width", 200)
print(pd.read_csv(OUT / "adversarial_cols.csv").round(4).head(10).to_string(index=False))
print(pd.read_csv(OUT / "value_rate_agreement.csv").round(4).to_string(index=False))
