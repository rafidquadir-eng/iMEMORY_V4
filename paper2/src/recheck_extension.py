"""Independent count, hit and forecast arithmetic for the research-only extension."""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
def hub():
    from hub_replay import source
    from development import chemical
    a,m,x,f=source()
    data=pd.read_csv('hub_retrieval.csv')
    sc,s=chemical(a)
    y=a.target.to_numpy()
    z=x[m.index.get_indexer(a.JCP2022)]
    from scipy.spatial.distance import cdist
    cos=1-cdist(z,z,'cosine')
    for j,row in data.iterrows():
        hits=[];expected=[];labels=[]
        for i in range(len(a)):
            ok=(a.pert_iname!=a.pert_iname[i])&(a.InChIKey.str[:14]!=a.InChIKey[i][:14])
            if j:ok&=sc!=sc[i]
            if j==2:ok&=s[i]<.5
            positive=ok&(y==y[i])
            if positive.any():labels.append(y[i])
            expected.append(positive.sum()/ok.sum())
            hits.append([positive[ok&(v==np.max(v[ok]))].mean() for v in [s[i],cos[i]]])
        assert len(labels)==row.retrievable and len(set(labels))==row.targets
        assert np.allclose([sum(expected),*np.sum(hits,axis=0)],[row.uniform,row.structure,row.morphology])
    print('Historical retrieval check passed')

def response():
    d=pd.read_csv('parse_metrics.csv')
    rng=np.random.default_rng(42)
    for k,t in d.groupby('panel',sort=True):
        y=np.load('internal_'+k+'.npz')['observed']
        e,n,_=y.shape
        u=rng.multinomial(e,[1/e]*e,size=2000)
        v=rng.multinomial(n,[1/n]*n,size=2000)
        for row in t.itertuples():
            a=y.sum(1,keepdims=True)-y
            p=a/(n-1) if row.task=='donor' else (a.sum(0,keepdims=True)-a)/((n-1)*(e-1))
            errors=np.mean((p-y)**2,axis=2)
            diff=errors-np.mean(y*y,axis=2)
            boot=np.einsum('ij,jk,ik->i',u,diff,v)/(e*n)
            if not np.allclose([errors.mean(),diff.mean(),*np.percentile(boot,[2.5,97.5])],
                  [row.mse,row.delta,row.low,row.high],rtol=0,atol=1e-9):raise ValueError('aggregate mismatch')
    print('Crossed arithmetic passed',len(d))

def previous_board():
    import json,tempfile,subprocess,shutil
    from check_review_index import verify_index
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        shutil.copytree('reviews',root/'reviews')
        data=subprocess.check_output(['git','show','b31b532651e7f561178bf790f76dee5743b01ec6:paper2/TASK_BOARD.json'])
        (root/'TASK_BOARD.json').write_bytes(data)
        verify_index(root,json.loads(data)['final_review'])
    print('Earlier four-phase board verified')
if __name__=='__main__':{'board':previous_board,'hub':hub,'response':response}[sys.argv[1]]()
