import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
D='/Users/umitanik/deney1_for_kaggle/'
tr=pd.read_csv(D+'train_folds.csv')
print(tr.groupby('fold').id.describe())
y=(tr.attrition=='Yes').astype(int).values
cats=['gender','marital_status','education_level','department','job_role','work_mode','uses_ai_tools_at_work']
X=tr.drop(columns=['id','attrition','fold'])
for c in cats: X[c]=X[c].astype(str).astype('category')
oof=np.zeros(len(tr))
for f in [0,1]:
    t=tr.fold!=f; v=~t
    m=lgb.LGBMClassifier(n_estimators=600,learning_rate=0.05,num_leaves=63,subsample=0.8,subsample_freq=1,colsample_bytree=0.6,verbose=-1)
    m.fit(X[t],y[t]); oof[v]=m.predict_proba(X[v])[:,1]
    print(f,roc_auc_score(y[v],oof[v]))
print(roc_auc_score(y,oof))
imp=pd.Series(m.booster_.feature_importance('gain'),X.columns).sort_values(ascending=False); print(imp/imp.sum())
