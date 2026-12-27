import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
D='/Users/umitanik/deney1_for_kaggle/'
tr=pd.read_csv(D+'train_folds.csv'); og=pd.read_csv(D+'employee_attrition_hr_2026.csv'); te=pd.read_csv(D+'test.csv')
y=(tr.attrition=='Yes').astype(int)
for c in ['gender','marital_status','education_level','department','work_mode','uses_ai_tools_at_work']:
    print(pd.concat([tr[c].value_counts(), tr.groupby(c).attrition.apply(lambda s:(s=='Yes').mean()).rename('rate'), og[c].value_counts().rename('og')],axis=1))
print(pd.crosstab(tr.job_role,tr.department).gt(0).sum(1).describe())
num=[c for c in te.columns if te[c].dtype!=object and c not in('id',) and te[c].dtype!=bool]
for c in num: print(c, round(roc_auc_score(y,tr[c]),4), 'og', round(roc_auc_score(og.attrition=='Yes',og[c]),4), tr[c].nunique(), og[c].nunique(), 'test-not-in-train', (~te[c].isin(tr[c])).mean().round(4))
