"""Aggregate response forecasting only. Separate train and score invocations."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def read(role,rows):
    a,b=[np.stack([np.fromfile(f'{role}/{v}-{o}',dtype='<f8') for v in rows]) for o in (8400321923,5605016275)]
    assert a.shape==b.shape==(len(rows),10282)
    return a,np.isfinite(a)&np.isfinite(b)&(b>0)

def graph(x,t):
    a=np.vstack([x,t])@x.T
    np.fill_diagonal(a[:len(x)],0)
    return a/a.sum(1,keepdims=True).clip(1)

def models(x,t,y):
    def ridge(x,t):
        u=x-x.mean(0)
        return y.mean(0)+(t-x.mean(0))@u.T@np.linalg.solve(u@u.T+np.eye(len(x)),y-y.mean(0))
    proj=np.linalg.svd(x-x.mean(0),full_matrices=False)[2][:10].T
    p=ridge(x,t)
    a=graph(x,t)
    z=a[len(x):]
    out=dict(zero=np.zeros_like(p),mean=np.broadcast_to(y.mean(0),p.shape),ridge=p,
             pcr=ridge(x@proj,t@proj),neighbor=np.where(z.sum(1)[:,None]>0,z@y,y.mean(0)))
    perm=np.random.default_rng(42).permutation(len(x))
    for name,w in [('message',a),('disabled',a*0),('permuted',a[:,perm])]:
        features=np.c_[np.vstack([x,t]),w@x]
        out[name]=ridge(features[:len(x)],features[len(x):])
    if not np.allclose(p,out['disabled'],atol=1e-10,rtol=1e-7):raise ValueError('disabled mismatch')
    return out

def fit():
    d=np.load('panel.npz')
    x=d['x']
    for j,idx in enumerate(d['rows'][:,:96]):
        y,ok=read('train',idx)
        mask=ok.all(0)
        assert mask.any()
        pred=models(x[:96],x[96:],y[:,mask])
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez('fit%d.npz'%j,mask=mask,**pred)

def score():
    d=np.load('panel.npz')
    fits=[dict(np.load('fit%d.npz'%j)) for j in range(3)]
    assert all(v['mask'].all() for v in fits)
    losses={};rows=[];coverage=[]
    for j,level in enumerate(['Rest','Stim48hr','Stim8hr']):
        a,ok=read('test',d['rows'][j,96:])
        same=d['ids'][96:,None]==d['g'][None,:]
        mask=ok&~same
        assert mask.any(1).all()
        coverage.append([level,len(a),ok.size,ok.sum(),mask.sum(),(ok&same).sum(),a[ok&same].mean()])
        y=np.where(mask,a,0)
        def avg(z):return (z*mask).sum(1)/mask.sum(1)
        for mode in ['identity','also_context']:
            for k in sorted(set(fits[j])-{'mask'}):
                z=fits[j][k] if mode=='identity' else np.mean([f[k] for q,f in enumerate(fits) if q!=j],0)
                z=z*mask
                err=avg((z-y)**2)
                losses.setdefault((mode,k),[]).append(err)
                def sim(a,b):
                    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
                    if (denom==0).any():return np.nan
                    return np.mean((a*b).sum(1)/denom)
                b=z-mask*avg(z)[:,None]
                c=y-mask*avg(y)[:,None]
                top=lambda u:np.argpartition(-abs(u),9,axis=1)[:,:10]
                overlap=np.mean([len(set(i)&set(l)&set(np.where(v*w>0)[0]))/10 for i,l,v,w in zip(top(z),top(y),z,y)]) if z.any() else np.nan
                rows.append([mode,level,k,err.mean(),sim(y,z),sim(c,b),overlap,
                             np.sum(b*c)/np.sum(b*b) if np.sum(b*b)>0 else np.nan])
    rng=np.random.default_rng(42)
    res=rng.integers(32,size=(2000,32))
    effects=[]
    for (mode,k),v in losses.items():
        base=np.mean(losses[mode,'ridge'],0)
        mean=np.mean(losses[mode,'mean'])
        e=np.mean(v,0)
        t=e-base
        effects.append([mode,k,len(e),e.mean(),1-e.mean()/mean,t.mean(),*np.quantile(t[res].mean(1),[.025,.975]),
                       (t<0).sum(),np.min((t.sum()-t)/31),np.max((t.sum()-t)/31)])
    for name,r,fields in [('panel_coverage',coverage,'condition targets potential valid downstream direct direct_mean'),
      ('ood_metrics',rows,'task context method mse cosine pearson signed_top10 slope'),
      ('paired_effects',effects,'task method n mse r2_vs_mean minus_ridge low high wins loo_low loo_high')]:
        pd.DataFrame(r,columns=fields.split()).to_csv(name+'.csv',index=False,float_format='%.10g',na_rep='NA')
if __name__=='__main__':{'fit':fit,'score':score}[sys.argv[1]]()
