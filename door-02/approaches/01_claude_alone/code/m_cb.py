import sys; from catboost import CatBoostClassifier, Pool
from common import *
name='cb'
def P(df): 
    X=df[feats].copy()
    for c in cats: X[c]=X[c].astype(str)
    return X
X=P(tr); Xt=P(te)
prm=dict(learning_rate=0.06,depth=6,l2_leaf_reg=5,iterations=6000,eval_metric='AUC',od_type='Iter',od_wait=200,thread_count=10,verbose=0,cat_features=cats)
oof=np.zeros(len(y)); its=[]
for f in (0,1):
    t=fold!=f; Xa,ya=X[t],y[t]; a,b=inner_split(len(ya),f)
    m=CatBoostClassifier(random_seed=f,**prm).fit(Xa[a],ya[a],eval_set=(Xa[b],ya[b]),use_best_model=True)
    its.append(m.get_best_iteration()); oof[~t]=m.predict_proba(X[~t])[:,1]; print(f,its,flush=True)
prm.update(iterations=int(np.mean(its)*1.2)); prm.pop('od_type'); prm.pop('od_wait')
m=CatBoostClassifier(random_seed=7,**prm).fit(X,y); save(name,oof,m.predict_proba(Xt)[:,1])
