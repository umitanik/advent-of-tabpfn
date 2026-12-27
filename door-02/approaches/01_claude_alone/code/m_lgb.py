import sys, lightgbm as lgb
from common import *
name=sys.argv[1]; extra='x' in name; use_og='o' in name
X=prep(tr,extra); Xt=prep(te,extra); Xo=prep(og,extra)
P=dict(objective='binary',learning_rate=0.02,num_leaves=31,min_child_samples=200,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,reg_lambda=5,max_cat_to_onehot=8,cat_smooth=50,verbose=-1,n_jobs=10)
def fit(Xa,ya,seed):
    if use_og: Xa=pd.concat([Xa,Xo]); ya=np.r_[ya,yo]
    a,b=inner_split(len(ya),seed)
    m=lgb.LGBMClassifier(n_estimators=5000,random_state=seed,**P).fit(Xa[a],ya[a],eval_set=[(Xa[b],ya[b])],eval_metric='auc',callbacks=[lgb.early_stopping(200,verbose=False)])
    return m
oof=np.zeros(len(y)); its=[]
for f in (0,1):
    t=fold!=f; m=fit(X[t],y[t],f); its.append(m.best_iteration_)
    oof[~t]=m.predict_proba(X[~t],num_iteration=m.best_iteration_)[:,1]
print(name,'iters',its)
m=lgb.LGBMClassifier(n_estimators=int(np.mean(its)*1.2),random_state=7,**P)
Xa,ya=(pd.concat([X,Xo]),np.r_[y,yo]) if use_og else (X,y)
m.fit(Xa,ya); save(name,oof,m.predict_proba(Xt)[:,1])
