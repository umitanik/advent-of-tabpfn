import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

PIPES = [
    {"name": name, "categorical_name": "onehot",
     "append_original": True, "differentiable": False,
     "global_transformer_name": None, "max_features_per_estimator": 2048,
     "max_onehot_cardinality": 10, "random_sign_flip_numericals": True}
    for name in ["quantile_uni", "robust", "squashing_scaler_max10", "quantile_uni_coarse"]
]

pipeline = Pipeline([
    ("model", get_model("tabpfn", inference_config={"PREPROCESS_TRANSFORMS": PIPES})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="alt_portfolio_append_orig",
    description="004 portfolio with append_original=True (raw columns beside transformed ones; table is narrow): quantile_uni, robust, squashing_scaler_max10, quantile_uni_coarse, each with onehot categoricals (max_onehot_cardinality=10); sign flips on as in the checkpoint.",
    based_on="004_alt_portfolio_onehot",
    single_fold=False,
    timeout=1800,
)
