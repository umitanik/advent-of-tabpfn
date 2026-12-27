import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

PIPES = [
    {"name": name, "categorical_name": cat,
     "append_original": False, "differentiable": False,
     "global_transformer_name": None, "max_features_per_estimator": 2048,
     "max_onehot_cardinality": None, "random_sign_flip_numericals": False}
    for name, cat in [
        ("none", "ordinal"),
        ("safepower", "ordinal_shuffled"),
        ("squashing_scaler_default", "ordinal_shuffled"),
        ("quantile_norm", "ordinal"),
    ]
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
    experiment_name="no_sign_flip",
    description="Checkpoint's 4 preprocessing pipelines with random_sign_flip_numericals=False on all: numerics are monotone in attrition and the target near-additive, so flips add noise.",
    based_on="baseline",
    single_fold=False,
    timeout=1800,
)
