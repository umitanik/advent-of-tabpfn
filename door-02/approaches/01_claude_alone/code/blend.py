from scipy.stats import rankdata
from common import *
ms=['lgb','xgb','cb','lr100']
O={m:np.load(f'oof_{m}.npy') for m in ms}; T={m:np.load(f'test_{m}.npy') for m in ms}
print(pd.DataFrame(O).corr().round(4))
# rank within each fold separately for OOF (each fold is its own prediction set), test ranked once
oof=np.zeros(len(y))
for f in (0,1):
    i=fold==f; oof[i]=np.mean([O[m][i] for m in ms],0)
pt=np.mean([T[m] for m in ms],0)
save('blend',oof,pt)
pd.DataFrame({'id':tr.id,'fold':fold,'attrition':y,'pred':oof}).to_csv(D+'oof_claude.csv',index=False)
ss=pd.read_csv(D+'sample_submission.csv'); assert (ss.id.values==te.id.values).all()
ss['attrition']=pt; ss.to_csv(D+'submission_claude.csv',index=False)
print(ss.head(), ss.shape, ss.attrition.describe())
