import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

original = load_table("/Users/umitanik/.autofit/sessions/9b0b20/work/data/original.csv")
extra_tables = {"original": original}


def _key(s):
    if pd.api.types.is_bool_dtype(s) or s.dtype == object:
        return s.astype(str).str.strip().str.lower()
    return pd.to_numeric(s, errors="coerce").astype(float).round(6)


class OriginalValueStats(ExtraTablesTransformer):
    """Per-feature value -> smoothed attrition rate and count in the original 5k table.

    The competition rows were generated from `original`; its labels are external
    (not the training labels), so these lookups are fixed, row-wise features.
    """

    def build_features(self, X, extra_tables):
        o = extra_tables["original"]
        yo = (o["attrition"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"])).astype(float)
        prior = yo.mean()
        m = 10.0
        X = X.copy()
        new = {}
        for c in X.columns:
            if c not in o.columns or c in ("attrition", "employee_id"):
                continue
            ko = _key(o[c])
            g = pd.DataFrame({"k": ko, "y": yo}).groupby("k")["y"].agg(["sum", "count"])
            rate = (g["sum"] + m * prior) / (g["count"] + m)
            kx = _key(X[c])
            new[f"orig_te_{c}"] = kx.map(rate).astype(float).values
            new[f"orig_cnt_{c}"] = kx.map(g["count"]).fillna(0).astype(float).values
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


pipeline = Pipeline([
    ("features", OriginalValueStats(extra_tables=extra_tables)),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="orig_value_te",
    description="Add per-feature smoothed attrition rate and value count looked up in the original 5k table (source of the synthetic data)",
    based_on="baseline",
    single_fold=False,
    timeout=1800,
)
