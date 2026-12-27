import xgboost as xgb
from common import *
name='xgb'; X=prep(tr); Xt=prep(te)
P=dict(objective='binary:logistic',eval_metric='auc',eta=0.02,max_depth=5,min_child_weight=20,subsample=0.8,colsample_bytree=0.5,reg_lambda=5,tree_method='hist',max_cat_to_onehot=8,nthread=10)
oof=np.zeros(len(y)); its=[]
for f in (0,1):
    t=fold!=f; Xa,ya=X[t],y[t]; a,b=inner_split(len(ya),f)
    da=xgb.DMatrix(Xa[a],ya[a],enable_categorical=True); db=xgb.DMatrix(Xa[b],ya[b],enable_categorical=True)
    m=xgb.train(dict(P,seed=f),da,6000,evals=[(db,'v')],early_stopping_rounds=200,verbose_eval=False)
    its.append(m.best_iteration+1); oof[~t]=m.predict(xgb.DMatrix(X[~t],enable_categorical=True),iteration_range=(0,its[-1]))
print(its)
m=xgb.train(dict(P,seed=7),xgb.DMatrix(X,y,enable_categorical=True),int(np.mean(its)*1.2))
save(name,oof,m.predict(xgb.DMatrix(Xt,enable_categorical=True)))
