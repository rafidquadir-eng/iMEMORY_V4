"""Post hoc stability checks against an independent solver and distances."""
from v4_probe import read,connected,nearest,OUT,SEEDS
import sys,json
from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
import numpy as np,pandas as pd

x,y,f,h=read(sys.argv[1])
s=pd.read_csv(OUT/'scores.csv')
folds=pd.read_csv(OUT/'folds.csv')
assert len(folds)==45 and folds.test_classes.eq(6).all()
assert folds.groupby(['scheme','seed']).n_test.sum().eq(len(y)).all()
assert not folds[folds.scheme!='row'].families_shared.any()
assert not folds[folds.scheme=='connected'].rows_exact_seen.any()
dupes=pd.DataFrame(dict(y=y,f=f,h=h)).groupby('h').agg(labels=('y','nunique'),families=('f','nunique'))
report={'duplicate_vectors_with_multiple_labels':int((dupes.labels>1).sum()),
        'duplicate_vectors_with_multiple_families':int((dupes.families>1).sum()),
        'component_rounding_unique':{},'ridge_oof_replays':0,'nearest_predictions_checked':0}
for decimals in [6,5,4,3]:
    rounded=np.round(x,decimals=decimals)
    rounded[rounded==0]=0 # collapse positive and negative zero
    report['component_rounding_unique'][str(decimals)]=len({a.tobytes() for a in rounded})
for seed in SEEDS:
    for name,g in [('row',None),('family',f),('connected',connected(f,h))]:
        model=StratifiedKFold if g is None else StratifiedGroupKFold
        pred=np.zeros_like(y)
        for tr,te in model(n_splits=5,shuffle=True,random_state=seed).split(x,y,g):
            mu=x[tr].mean(axis=0)
            sd=x[tr].std(axis=0)
            sd[sd==0]=1
            train=(x[tr]-mu)/sd
            enc=2*np.eye(6)[y[tr]]-1
            intercept=enc.mean(axis=0)
            w=np.linalg.solve(train.T@train+np.eye(128),train.T@(enc-intercept))
            pred[te]=np.argmax((x[te]-mu)/sd@w+intercept,axis=1)
            subset=te[::1000]
            assert np.array_equal(nearest(x,y,tr,subset),y[tr[cdist(x[subset],x[tr],'sqeuclidean').argmin(1)]])
            report['nearest_predictions_checked']+=len(subset)
        assert abs(f1_score(y,pred,average='macro')-s[(s.seed==seed)&(s.scheme==name)&(s.model=='ridge')].macro_f1.iloc[0])<1e-10
        report['ridge_oof_replays']+=1
(OUT/'qc.json').write_text(json.dumps(report,indent=2))
print(report)
