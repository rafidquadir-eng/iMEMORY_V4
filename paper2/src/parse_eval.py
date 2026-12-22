"""Noncommercial Parse Biosciences summary benchmark. Run in a private directory."""
import sys
import pandas as pd
import numpy as np
from parse_subset import archive,read

def load():
    r,z,panels=archive()
    base=None
    order=None
    sets=[];counts=[]
    for name,files in zip(['CD14','B'],panels):
        rows=[];raw=0;lost=0;miss=0;bad=set();maxerr=0
        for step,i in enumerate(files):
            block,n,x,g,total=read(z,i)
            if step==0:print(name,"PBS max absolute discrepancy",np.max(abs(total-x.sum(1))))
            if order is None:order=sorted(block)
            if base is None:base=g
            assert np.array_equal(base,g) and set(block)<=set(order)
            raw+=len(block)
            a=np.full((len(order),len(base)),np.nan)
            for k,c,v,t in zip(block,n,x,total,strict=True):
                j=order.index(k)
                if t!=v.sum():
                    bad.add(j)
                    miss+=1
                    maxerr=max(maxerr,abs(t-v.sum())/t)
                if c>=20 and v.sum()>0:a[j]=v
                else:lost+=1
            rows.append(a)
        mat=np.array(rows)
        complete=np.isfinite(mat[:,:,0]).all(0)
        strict=complete&~np.isin(np.arange(len(order)),list(bad))
        sets.append((mat,strict))
        counts.append([name,len(files),len(order),len(base),raw,lost,miss,maxerr,strict.sum(),complete.sum()])
    fields='lineage conditions blocks genes summaries low_coverage mismatches max_relative exact_complete matrix_complete'
    pd.DataFrame(counts,columns=fields.split()).to_csv('parse_flow.csv',index=False)
    return sets

def shift(a):
    t=np.log2(1+a/a.sum(axis=2,keepdims=True)*1e6)
    return t[1:]-t[0]

def folds(a):
    e,n,g=a.shape
    assert e==6 and n>=3 and np.isfinite(a).all()
    out=np.empty((2,e,n,g))
    for i,j in np.ndindex(e,n):
        t=a[:,np.arange(n)!=j]
        out[0,i,j]=t[np.arange(e)!=i].mean((0,1))
        out[1,i,j]=t[i].mean(0)
    return out

def prepare():
    (x,s),(y,t)=load()
    for mode,l,r in [('exact',s,t),('matrix',np.isfinite(x[:,:,0]).all(0),np.isfinite(y[:,:,0]).all(0))]:
        views={'CD14':shift(x[:,l]),'B':shift(y[:,r])}
        q=l&r
        if q.sum()>=3:
            views['equal_mix']=(shift(x[:,q])+shift(y[:,q]))/2
            views['observed_mix']=shift(x[:,q]+y[:,q])
        for k,v in views.items():
            if v.shape[1]>=3:np.savez('internal_'+mode+'_'+k+'.npz',observed=v,forecast=folds(v))

def evaluate():
    from pathlib import Path
    rows=[]
    rng=np.random.default_rng(42)
    for path in sorted(Path('.').glob('internal_*.npz')):
        f=np.load(path)
        name=path.stem.removeprefix('internal_')
        y=f['observed']
        e,n,g=y.shape
        err=(y*y).mean(2)
        weights=rng.multinomial(e,[1/e]*e,size=2000)/e
        groups=rng.multinomial(n,[1/n]*n,size=2000)/n
        for mode,p in zip(['double','donor'],f['forecast']):
            loss=((y-p)**2).mean(2)
            d=loss-err
            boot=np.sum((weights@d)*groups,axis=1)
            loo=(d.sum()-d.sum(0))/(e*(n-1))
            rows.append([name,mode,e,n,g,err.mean(),loss.mean(),d.mean(),1-loss.mean()/err.mean(),
                *np.quantile(boot,[.025,.975]),d.mean(1).min(),d.mean(1).max(),loo.min(),loo.max()])
    cols='panel task exposures donors outputs zero_mse mse delta reduction low high exposure_min exposure_max omit_min omit_max'
    pd.DataFrame(rows,columns=cols.split()).to_csv('parse_metrics.csv',index=False,float_format='%.10g')
    if Path('internal_matrix_equal_mix.npz').exists():
        t,v=[np.load('internal_matrix_'+s+'_mix.npz')['observed'] for s in ['equal','observed']]
        active=(t!=0)&(v!=0)
        pd.DataFrame([[active.size,active.sum(),(t*v<0).sum(),np.mean((t-v)**2)]],
            columns='entries nonzero_both opposing_sign mse'.split()).to_csv('mixture_check.csv',index=False)

def check():
    rng=np.random.default_rng(1)
    a=rng.normal(size=(6,5,12))
    b=a.copy()
    b[:,2]+=100
    b[4]+=10
    assert np.allclose(folds(a)[0,4,2],folds(b)[0,4,2])
    b[4]-=10
    assert np.allclose(folds(a)[1,4,2],folds(b)[1,4,2])
    a[3,1,1]=np.nan
    try:folds(a)
    except AssertionError:return
    raise AssertionError('unsupported summary accepted')

if __name__=='__main__':{'prepare':prepare,'score':evaluate,'check':check}[sys.argv[1]]()
