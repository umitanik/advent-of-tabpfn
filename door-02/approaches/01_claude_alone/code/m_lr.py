import sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
import scipy.sparse as sp
from common import *
name=sys.argv[1]; nb=int(sys.argv[2]); inter='i' in name
A=pd.concat([tr[feats],te[feats]],ignore_index=True)
B=pd.DataFrame(index=A.index)
for c in feats:
    if c in num and A[c].nunique()>nb: B[c]=pd.qcut(A[c],nb,labels=False,duplicates='drop').astype(str)
    else: B[c]=A[c].astype(str)
if inter:
    top=['burnout_score','engagement_score','manager_support_score','overtime_hours_per_week','salary_hike_pct','work_life_balance_score','years_since_promotion','perceived_ai_job_risk','work_mode','job_role']
    Q=pd.DataFrame({c:(pd.qcut(A[c],8,labels=False,duplicates='drop').astype(str) if c in num else A[c].astype(str)) for c in top})
    for i in range(len(top)):
        for j in range(i+1,len(top)): B[top[i]+'*'+top[j]]=Q[top[i]]+'_'+Q[top[j]]
n=len(tr); Btr,Bte=B.iloc[:n],B.iloc[n:]
C=float(sys.argv[3]) if len(sys.argv)>3 else 0.3
def fit(Bx,yx):
    enc=OneHotEncoder(handle_unknown='ignore',min_frequency=30).fit(Bx)
    return enc,LogisticRegression(C=C,max_iter=1000,tol=1e-5).fit(enc.transform(Bx),yx)
oof=np.zeros(n)
for f in (0,1):
    t=fold!=f; enc,lr=fit(Btr[t],y[t]); oof[~t]=lr.predict_proba(enc.transform(Btr[~t]))[:,1]
enc,lr=fit(Btr,y); save(name,oof,lr.predict_proba(enc.transform(Bte))[:,1])
