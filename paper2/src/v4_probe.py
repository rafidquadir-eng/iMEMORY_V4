"""Frozen public V4 split diagnostics. Never write individual predictions, features or keys."""
import io, hashlib, subprocess, json, sys, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

REV='1e4771327e8526b083d658845e700addc8a2c82e'
OUT=Path('results/paper2/probe')
SEEDS=(42,43,44)

def read(gitdir):
    def blob(key,h):
        b=subprocess.check_output(['git','--git-dir',gitdir,'show',REV+':stage1/'+key])
        if hashlib.sha256(b).hexdigest()!=h: raise ValueError('V4 checksum mismatch')
        return io.BytesIO(b)
    m=pd.read_csv(blob('metadata_v4.csv','259569032a58aec4b82679dbf80845bb19fe99c703ab5ea44433fbbcacbfc3ab'))
    x=np.load(blob('embeddings_v4.npy','ea73e77c706524ee0b470ba5f3809d0559737e09ce6c034b42d894dc6e1fc35f'),allow_pickle=False)
    assert m.lmdb_key.is_unique and x.shape==(45670,128) and np.array_equal(m.embedding_idx,m.index)
    study=m.lmdb_key.str.split('_').str[0]
    family=study.str.replace('^E-GEOD-','GSE',regex=True)
    assert study.nunique()==832 and family.nunique()==829 and np.isfinite(x).all()
    assert m.groupby('label').size().tolist()==[9900,9351,13094,3250,3415,6660]
    f=pd.factorize(family,sort=True)[0]
    h=pd.factorize(pd.Series([a.tobytes() for a in x]))[0]
    assert len(np.unique(h))==45504
    return x.astype(np.float64),m.label.to_numpy(),f,h

def connected(f,h):
    parent=list(range(max(f)+1))
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    seen={}
    for a,k in zip(f,h):
        b=seen.setdefault(k,a)
        i,j=root(a),root(b)
        parent[max(i,j)]=min(i,j)
    return np.array([root(i) for i in f])

def nearest(x,y,tr,te):
    # Squared Euclidean, deterministic first training index for ties.
    z=x[tr]
    norm2=np.einsum('ij,ij->i',z,z)
    pred=[]
    for batch in np.array_split(te,(len(te)+255)//256):
        dist=x[batch]@z.T
        dist*=-2
        dist+=norm2
        # Unit vectors can be closer than dot-product cancellation.
        # Recompute all candidates within a conservative FP64 rounding bound.
        assert np.max(norm2)<2 and (x[batch]**2).sum(1).max()<2
        ix=dist.argmin(axis=1)
        from scipy.spatial.distance import cdist
        for i,row in enumerate(dist):
            candidates=np.flatnonzero(row <= row[ix[i]]+1e-12)
            if len(candidates)>1:
                exact=cdist(x[batch[i:i+1]],z[candidates],'sqeuclidean')[0]
                ix[i]=candidates[exact.argmin()]
        pred.append(y[tr[ix]])
    return np.concatenate(pred)

def run(gitdir):
    OUT.mkdir(parents=True,exist_ok=True)
    x,y,f,h=read(gitdir)
    merged=connected(f,h)
    info=dict(revision=REV,rows=len(y),families=len(np.unique(f)),merged_families=len(np.unique(merged)),
              families_single_label=int(pd.DataFrame(dict(f=f,y=y)).groupby('f').y.nunique().eq(1).sum()),
              python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
              seeds=SEEDS,folds=5,independent_encoder_evaluation=False)
    (OUT/'setup.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)
    rows=[];folds=[]
    for seed in SEEDS:
        for name,g in [('row',None),('family',f),('connected',merged)]:
            cv=StratifiedKFold if g is None else StratifiedGroupKFold
            hit=np.zeros(len(y),int)
            p={k:np.full(len(y),-1) for k in ['majority','ridge','nearest']}
            for j,(tr,te) in enumerate(cv(n_splits=5,shuffle=True,random_state=seed).split(x,y,g)):
                hit[te]+=1
                assert not np.intersect1d(tr,te).size and np.unique(y[tr]).size==6
                shared=np.intersect1d(f[tr],f[te]).size
                repeats=np.isin(h[te],h[tr]).sum()
                if g is not None:assert shared==0
                if name=='connected':assert repeats==0
                folds.append(dict(seed=seed,scheme=name,fold=j,n_train=len(tr),n_test=len(te),test_classes=np.unique(y[te]).size,
                    families_shared=shared,rows_family_seen=np.isin(f[te],f[tr]).sum(),rows_exact_seen=repeats))
                p['majority'][te]=np.argmax(np.bincount(y[tr]))
                model=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1.0,solver='cholesky'))
                p['ridge'][te]=model.fit(x[tr],y[tr]).predict(x[te])
                p['nearest'][te]=nearest(x,y,tr,te)
            assert np.all(hit==1)
            for key,pred in p.items():
                assert min(pred)>=0
                rows.append(dict(seed=seed,scheme=name,model=key,macro_f1=f1_score(y,pred,average='macro'),accuracy=(y==pred).mean()))
            print(seed,name, [round(row['macro_f1'],4) for row in rows[-3:]],flush=True)
            pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False)
            pd.DataFrame(folds).to_csv(OUT/'folds.csv',index=False)
    per_seed=pd.DataFrame(folds).groupby(['scheme','seed'])[['rows_family_seen','rows_exact_seen']].sum().reset_index()
    per_seed.to_csv(OUT/'overlap.csv',index=False)
    pd.DataFrame(rows).groupby(['scheme','model']).agg(mean_macro_f1=('macro_f1','mean'),min_macro_f1=('macro_f1','min'),max_macro_f1=('macro_f1','max'),mean_accuracy=('accuracy','mean')).to_csv(OUT/'summary.csv')
if __name__=='__main__':
    with threadpool_limits(limits=2):
        run(sys.argv[1])
