import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

NO_SIGNAL = ["stock_option_level", "business_travel_days_per_year", "marital_status",
             "education_level", "gender", "uses_ai_tools_at_work"]


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=list(self.columns), errors="ignore")


pipeline = Pipeline([
    ("drop", DropColumns(columns=NO_SIGNAL)),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="drop_nosignal_cols",
    description="Drop 6 columns with no single-column signal (stock_option_level, business_travel_days_per_year, marital_status, education_level, gender, uses_ai_tools_at_work); keep department for its conditional effect.",
    based_on="baseline",
    single_fold=False,
    timeout=1800,
)
