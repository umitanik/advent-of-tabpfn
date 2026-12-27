import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model, unlabeled_rows


def _key(s):
    if pd.api.types.is_bool_dtype(s) or s.dtype == object:
        return s.astype(str).str.strip().str.lower()
    return pd.to_numeric(s, errors="coerce").astype(float).round(6)


class ValueFrequency(BaseEstimator, TransformerMixin):
    """Per-column value frequency learned in fit() over training rows + rows to predict."""

    def fit(self, X, y=None):
        rows = unlabeled_rows()
        both = X if rows is None else pd.concat([X, rows[X.columns]], ignore_index=True)
        n = float(len(both))
        self.maps_ = {}
        for c in X.columns:
            if c == "fold":
                continue
            self.maps_[c] = (_key(both[c]).value_counts() / n).to_dict()
        return self

    def transform(self, X):
        new = {}
        for c, freq in self.maps_.items():
            kx = _key(X[c]) if c in X.columns else pd.Series(np.nan, index=X.index)
            new[f"freq_{c}"] = kx.map(freq).fillna(0).astype(float).values
        return pd.concat([X.copy(), pd.DataFrame(new, index=X.index)], axis=1)


pipeline = Pipeline([
    ("features", ValueFrequency()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="value_freq",
    description="Add per-column value frequency learned over training rows + unlabeled rows (rarity of synthetic values)",
    based_on="baseline",
    single_fold=False,
    timeout=1800,
)
