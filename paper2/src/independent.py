"""Second worker's independent formulation with aggregate reconciliation."""
import numpy as np
import pandas as pd
from development import labels

def evaluate(path):
    with np.load(path,allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    ids=[data[k].astype(str) for k in ('gallery','val','test')]
    if any(x.ndim!=1 or not len(x) for x in ids) or len(set(np.concatenate(ids)))!=sum(map(len,ids)):
        raise ValueError('empty, malformed, duplicate or overlapping IDs')
    g,v,t=ids
    positions=np.arange(1,len(g)+1)
    def ranks(key,size):
        x=data[key]
        if x.shape!=(size,len(g)) or not np.isfinite(x).all():raise ValueError('invalid similarity matrix')
        order=np.argsort(-x,axis=1,kind='stable')
        return len(g)-np.argsort(order,axis=1)
    y=labels().dropna().astype(str)
    gallery=y.reindex(g).fillna('').to_numpy()
    def score(part,queries,weights):
        s,m=(ranks(part+'_'+k,len(queries)) for k in ('structure','morphology'))
        groups={}
        for i,target in enumerate(y.reindex(queries).fillna('')):
            hit=gallery==target
            if not target or not hit.any():continue
            def ap(w):
                order=np.argsort(-((1-w)*s[i]+w*m[i]),kind='stable')
                relevant=hit[order]
                return (relevant.cumsum()/positions)[relevant].mean()
            groups.setdefault(target,[]).append([ap(w) for w in weights])
        if not groups:raise ValueError('no retrievable targets')
        return sum(map(len,groups.values())),len(groups),np.mean([np.mean(a,axis=0) for a in groups.values()],axis=0)
    grid=[0.,.25,.5,.75,1.]
    w=grid[np.argmax(score('val',v,grid)[2])]
    n,nt,maps=score('test',t,[0.,1.,w])
    return [n,nt,w,*maps]

if __name__=='__main__':
    a=pd.read_csv('retrieval_primary.csv').query('split=="test"').set_index('model')
    expected=[*a.loc['fusion',['retrievable','targets','weight']],*a.loc[['structure','morphology','fusion'],'macro_AP']]
    np.testing.assert_allclose(evaluate('blind.npz'),expected,atol=1e-10,rtol=0)
    print('Independent macro AP and denominators matched')
