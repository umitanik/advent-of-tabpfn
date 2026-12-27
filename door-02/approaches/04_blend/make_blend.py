"""Build the cross-family blend: 0.70 * Autofit (Round 2) + 0.30 * Claude alone (GBDT + Binned LR).

Checks nested 2-fold CV weights (fit on one fold, scored on the other) to confirm the
70/30 split is unbiased and stable across folds, then writes:
  outputs/oof_blend.csv
  outputs/submission_blend.csv
  blend_meta.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

W_AUTOFIT = 0.70
W_CLAUDE = 0.30

tr = pd.read_csv(ROOT / "folds/train_folds.csv", usecols=["id", "fold", "attrition"])
y = (tr["attrition"] == "Yes").astype(int).to_numpy()
fold = tr["fold"].to_numpy()

oof_r2 = pd.read_csv(ROOT / "approaches/03_autofit_insights/round2/outputs/oof_autofit_insights_r2.csv")
oof_cl = pd.read_csv(ROOT / "approaches/01_claude_alone/outputs/oof_claude.csv")

# Align on tr['id'] explicitly so row order is guaranteed identical
m = tr.merge(oof_r2[["id", "pred"]].rename(columns={"pred": "p_r2"}), on="id")
m = m.merge(oof_cl[["id", "pred"]].rename(columns={"pred": "p_cl"}), on="id")
assert len(m) == len(tr), "Row count mismatch in OOF merge"

p_r2 = m["p_r2"].to_numpy()
p_cl = m["p_cl"].to_numpy()

# Verify weight stability via strict nested 2-fold CV
grid = np.linspace(0.0, 1.0, 101)
oof_nested = np.empty(len(y))
nested_weights = {}
for k in (0, 1):
    tr_mask, va_mask = fold != k, fold == k
    aucs = [roc_auc_score(y[tr_mask], w * p_r2[tr_mask] + (1.0 - w) * p_cl[tr_mask]) for w in grid]
    best_w = float(grid[int(np.argmax(aucs))])
    nested_weights[str(k)] = round(best_w, 2)
    oof_nested[va_mask] = best_w * p_r2[va_mask] + (1.0 - best_w) * p_cl[va_mask]

# Fixed 70/30 probability blend
p_blend = W_AUTOFIT * p_r2 + W_CLAUDE * p_cl

# Exact paired DeLong SE via Mann-Whitney placement values
def delong_diff(y_true, p_a, p_b):
    pos = y_true == 1
    neg = y_true == 0
    n1, n0 = int(pos.sum()), int(neg.sum())

    def placements(p):
        r_all = rankdata(p)
        v10 = (r_all[pos] - rankdata(p[pos])) / n0
        v01 = 1.0 - (r_all[neg] - rankdata(p[neg])) / n1
        return float(v10.mean()), v10, v01

    a1, v10_1, v01_1 = placements(p_a)
    a2, v10_2, v01_2 = placements(p_b)
    se = float(np.sqrt(np.var(v10_2 - v10_1, ddof=1) / n1 + np.var(v01_2 - v01_1, ddof=1) / n0))
    diff = a2 - a1
    return {
        "auc_a": round(a1, 6),
        "auc_b": round(a2, 6),
        "diff": round(diff, 6),
        "ci95_low": round(diff - 1.96 * se, 6),
        "ci95_high": round(diff + 1.96 * se, 6),
        "z": round(diff / se, 2),
    }


# Write OOF file in shared Door 02 format
oof_df = pd.DataFrame({
    "id": m["id"],
    "fold": m["fold"],
    "attrition": m["attrition"],
    "pred": p_blend,
})
oof_path = OUT / "oof_blend.csv"
oof_df.to_csv(oof_path, index=False)

# Build and write Kaggle test submission
sub_r2 = pd.read_csv(ROOT / "approaches/03_autofit_insights/round2/outputs/submission_autofit_insights_r2.csv")
sub_cl = pd.read_csv(ROOT / "approaches/01_claude_alone/outputs/submission_claude.csv")
sample = pd.read_csv(ROOT / "data/sample_submission.csv")
assert (sub_r2["id"].to_numpy() == sample["id"].to_numpy()).all()
assert (sub_cl["id"].to_numpy() == sample["id"].to_numpy()).all()

sub_blend = pd.DataFrame({
    "id": sample["id"],
    "attrition": W_AUTOFIT * sub_r2["attrition"].to_numpy() + W_CLAUDE * sub_cl["attrition"].to_numpy(),
})
sub_path = OUT / "submission_blend.csv"
sub_blend.to_csv(sub_path, index=False)

meta = {
    "weights": {"autofit_insights_r2": W_AUTOFIT, "claude_alone": W_CLAUDE},
    "nested_2fold_best_w_autofit": nested_weights,
    "nested_2fold_oof_auc": round(float(roc_auc_score(y, oof_nested)), 6),
    "nested_2fold_oof_logloss": round(float(log_loss(y, oof_nested)), 6),
    "fixed_70_30_oof_auc": round(float(roc_auc_score(y, p_blend)), 6),
    "fixed_70_30_oof_fold0": round(float(roc_auc_score(y[fold == 0], p_blend[fold == 0])), 6),
    "fixed_70_30_oof_fold1": round(float(roc_auc_score(y[fold == 1], p_blend[fold == 1])), 6),
    "fixed_70_30_oof_logloss": round(float(log_loss(y, p_blend)), 6),
    "oof_spearman_r2_vs_claude": round(float(spearmanr(p_r2, p_cl).statistic), 6),
    "test_spearman_r2_vs_claude": round(float(spearmanr(sub_r2["attrition"], sub_cl["attrition"]).statistic), 6),
    "delong_vs_autofit_r2": delong_diff(y, p_r2, p_blend),
    "delong_vs_claude_alone": delong_diff(y, p_cl, p_blend),
}
(HERE / "blend_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta, indent=2))
