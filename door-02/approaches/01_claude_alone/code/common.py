import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
D='/Users/umitanik/deney1_for_kaggle/'
tr=pd.read_csv(D+'train_folds.csv'); te=pd.read_csv(D+'test.csv')
og=pd.read_csv(D+'employee_attrition_hr_2026.csv').drop(columns='employee_id')
y=(tr.attrition=='Yes').astype(int).values; yo=(og.attrition=='Yes').astype(int).values
fold=tr.fold.values
cats=['gender','marital_status','education_level','department','job_role','work_mode','uses_ai_tools_at_work']
feats=[c for c in te.columns if c!='id']
num=[c for c in feats if c not in cats]
def prep(df,extra=False):
    X=df[feats].copy()
    for c in cats: X[c]=pd.Categorical(X[c].astype(str),categories=sorted(tr[c].astype(str).unique()))
    if extra:
        X['be_diff']=X.burnout_score-X.engagement_score
        X['sat_sum']=X.engagement_score+X.manager_support_score+X.work_life_balance_score-X.burnout_score
        X['inc_per_lvl']=X.monthly_income/X.job_level
        X['tenure_ratio']=X.years_at_company/(X.total_working_years+0.1)
        X['promo_ratio']=X.years_since_promotion/(X.years_at_company+0.1)
    return X
def inner_split(n,seed=0,frac=0.1):
    r=np.random.RandomState(seed).rand(n); return r>=frac, r<frac
def save(name,oof,pt):
    np.save(f'oof_{name}.npy',oof); np.save(f'test_{name}.npy',pt)
    print(name,'OOF AUC',round(roc_auc_score(y,oof),5),[round(roc_auc_score(y[fold==f],oof[fold==f]),5) for f in (0,1)],flush=True)
