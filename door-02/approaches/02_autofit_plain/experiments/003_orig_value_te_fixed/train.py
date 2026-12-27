import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model, load_table

original = load_table("/Users/umitanik/.autofit/sessions/9b0b20/work/data/original.csv")


def _key(s):
    if pd.api.types.is_bool_dtype(s) or s.dtype == object:
        return s.astype(str).str.strip().str.lower()
    return pd.to_numeric(s, errors="coerce").astype(float).round(6)


class OriginalValueStats(BaseEstimator, TransformerMixin):
    """Per-feature value -> smoothed attrition rate and count in the full original 5k table.

    Lookups are learned in fit() from the whole external table (never filtered by
    the rows being transformed), then applied row by row.
    """

    def __init__(self, original=None, m=10.0):
        self.original = original
        self.m = m

    def fit(self, X, y=None):
        o = self.original
        yo = o["attrition"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(float)
        prior = yo.mean()
        self.maps_ = {}
        for c in X.columns:
            if c not in o.columns or c in ("attrition", "employee_id"):
                continue
            g = pd.DataFrame({"k": _key(o[c]), "y": yo.values}).groupby("k")["y"].agg(["sum", "count"])
            rate = (g["sum"] + self.m * prior) / (g["count"] + self.m)
            self.maps_[c] = (rate.to_dict(), g["count"].astype(float).to_dict())
        return self

    def transform(self, X):
        X = X.copy()
        new = {}
        for c, (rate, cnt) in self.maps_.items():
            kx = _key(X[c]) if c in X.columns else pd.Series(np.nan, index=X.index)
            new[f"orig_te_{c}"] = kx.map(rate).astype(float).values
            new[f"orig_cnt_{c}"] = kx.map(cnt).fillna(0).astype(float).values
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


pipeline = Pipeline([
    ("features", OriginalValueStats(original=original)),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="orig_value_te_fixed",
    description="Add per-feature smoothed attrition rate and value count looked up in the full original 5k table (learned in fit, row-wise transform)",
    based_on="baseline",
    single_fold=False,
    timeout=1800,
)
