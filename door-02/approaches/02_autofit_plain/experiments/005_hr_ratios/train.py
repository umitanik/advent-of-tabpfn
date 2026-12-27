import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


def _num(X, c):
    return pd.to_numeric(X[c], errors="coerce").astype(float) if c in X.columns else pd.Series(np.nan, index=X.index)


def _div(a, b):
    b = b.where(b != 0)
    return a / b


class HRRatios(BaseEstimator, TransformerMixin):
    """Stateless domain ratios for attrition (tenure, promotion lag, pay, workload)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        age = _num(X, "age"); yac = _num(X, "years_at_company"); twy = _num(X, "total_working_years")
        ysp = _num(X, "years_since_promotion"); npc = _num(X, "num_prior_companies")
        inc = _num(X, "monthly_income"); lvl = _num(X, "job_level"); hike = _num(X, "salary_hike_pct")
        ot = _num(X, "overtime_hours_per_week"); burn = _num(X, "burnout_score")
        eng = _num(X, "engagement_score"); wlb = _num(X, "work_life_balance_score")
        mgr = _num(X, "manager_support_score"); com = _num(X, "commute_minutes")
        X["r_company_share_career"] = _div(yac, twy)
        X["r_promo_lag_share"] = _div(ysp, yac)
        X["r_years_per_company"] = _div(twy, npc + 1)
        X["r_career_start_age"] = age - twy
        X["r_income_per_level"] = _div(inc, lvl)
        X["r_income_per_year_exp"] = _div(inc, twy + 1)
        X["r_hike_x_income"] = hike * inc / 100.0
        X["r_burn_minus_eng"] = burn - eng
        X["r_satisfaction"] = eng + wlb + mgr - burn
        X["r_overtime_x_burn"] = ot * burn
        X["r_commute_plus_ot"] = com / 60.0 * 5 + ot
        return X


pipeline = Pipeline([
    ("features", HRRatios()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="hr_ratios",
    description="Add stateless HR domain ratios: tenure share of career, promotion lag share, years per company, income per level/experience, burnout-engagement and workload interactions",
    based_on="baseline",
    single_fold=False,
    timeout=1800,
)
