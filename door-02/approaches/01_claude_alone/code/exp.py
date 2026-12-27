import pandas as pd, numpy as np, lightgbm as lgb, sys, time
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
D='/Users/umitanik/deney1_for_kaggle/'
tr=pd.read_csv(D+'train_folds.csv'); og=pd.read_csv(D+'employee_attrition_hr_2026.csv').drop(columns='employee_id')
y=(tr.attrition=='Yes').astype(int).values; yo=(og.attrition=='Yes').astype(int).values
cats=['gender','marital_status','education_level','department','job_role','work_mode','uses_ai_tools_at_work']
feats=[c for c in tr.columns if c not in ('id','attrition','fold')]
num=[c for c in feats if c not in cats]
def prep(df):
    X=df[feats].copy()
    for c in cats: X[c]=pd.Categorical(X[c].astype(str),categories=sorted(tr[c].astype(str).unique()))
    return X
X=prep(tr); Xo=prep(og)
# 1) original-only model scored on train
m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=15,verbose=-1).fit(Xo,yo)
print('og->train auc',roc_auc_score(y,m.predict_proba(X)[:,1]))
# 2) GAM-ish logistic: one-hot of all values (binned)
B=X.copy()
for c in num: B[c]=pd.qcut(X[c].rank(method='first'),50,labels=False).astype(str) if X[c].nunique()>50 else X[c].astype(str)
B=B.astype(str)
oof=np.zeros(len(y))
for f in [0,1]:
    t=tr.fold.values!=f; v=~t
    enc=OneHotEncoder(handle_unknown='ignore',min_frequency=20).fit(B[t])
    lr=LogisticRegression(C=0.5,max_iter=500).fit(enc.transform(B[t]),y[t])
    oof[v]=lr.predict_proba(enc.transform(B[v]))[:,1]
print('additive logistic oof',roc_auc_score(y,oof))
