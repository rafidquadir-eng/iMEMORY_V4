"""Development only. Six previously exposed Parse conditions. No reserve or labels."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

def check(ok):
    if not ok: raise ValueError('development arithmetic or support')

def close(a,b,**opts):
    check(np.allclose(a,b,**opts))

def credit(d):
    hits = d == d.min(-1,keepdims=True)
    return (np.diagonal(hits,axis1=-2,axis2=-1)/hits.sum(-1)).mean((-2,-1))

def recognition(y):
    d,e,g=y.shape
    cent=(y.sum(0)-y)/(d-1)
    scores=np.square(y[:,:,None,:]-cent[:,None,:,:]).mean(-1)
    check(np.isfinite(scores).all())
    # Second implementation using only pairwise products. Permute labels within donors.
    k=(y.reshape(-1,g)@y.reshape(-1,g).T/g).reshape(d,e,d,e)
    rng=np.random.default_rng(42)
    def gram(ix):
        a=k[np.arange(d)[:,None,None,None],ix[:,:,None,None],np.arange(d)[None,None,:,None],ix[None,None,:,:]]
        b=a.sum(axis=2)
        c=a[np.arange(d),:,np.arange(d),:]
        n=(b.sum(0)-b-b.transpose(0,2,1)+c)/(d-1)**2
        a=(b-c)/(d-1)
        return np.diagonal(n,axis1=1,axis2=2)[:,None,:]-2*a
    plain=np.broadcast_to(np.arange(e),(d,e))
    close(gram(plain)+np.square(y).mean(-1)[:,:,None],scores,atol=1e-10,rtol=0)
    null=np.array([credit(gram(rng.permuted(plain,axis=1))) for _ in range(2000)])
    return [float(credit(scores)),1/e,null.mean(),*np.quantile(null,[.025,.975])]

def calibrated(a,joint):
    """a is the outer training rectangle. No response on either held-out margin."""
    d,e,_=a.shape
    check(d>=2 and e>=2)
    b=a.sum(0)-a
    u=(b.sum(1,keepdims=True)-b)/((d-1)*(e-1)) if joint else b/(d-1)
    den=np.vdot(u,u)
    return np.clip(np.vdot(u,a)/den,0,1) if den>0 else 0.

@lru_cache(None)
def weights(d,e,joint):
    donors=(1-np.eye(d))/(d-1)
    treatments=(1-np.eye(e))/(e-1) if joint else np.eye(e)
    return np.kron(donors,treatments)

def forecast(y,joint):
    """Direct training-only crossfit plus an independent Gram calculation on every fold."""
    d,e,g=y.shape
    check(d>=3 and e>=3 and g and np.isfinite(y).all())
    K=y.reshape(-1,g)@y.reshape(-1,g).T/g
    by_d,by_e=np.indices((d,e)).reshape(2,-1)
    rows=[]
    for i in range(d):
        train=y[np.arange(d)!=i]
        for j in range(e):
            if joint or j==0:
                a=train[:,np.arange(e)!=j] if joint else train
                s=calibrated(a,joint)
                kept=(by_d!=i)&((by_e!=j) if joint else True)
                w=weights(d-1,e-int(joint),joint)
                U=w@K[np.ix_(kept,kept)]
                den=(U*w).sum()
                t=np.clip(U.trace()/den,0,1) if den>0 else 0.
                close(s,t,atol=1e-10,rtol=0)
            h=a.mean((0,1)) if joint else train[:,j].mean(0)
            v=y[i,j]
            loss=[np.square(v-z*h).mean() for z in (0.,1.,s)]
            use=(by_d!=i)&((by_e!=j) if joint else (by_e==j))
            one=np.eye(d*e)[i*e+j]
            r=one-np.array([0,1,t])[:,None]*use/use.sum()
            close(loss,(r@K*r).sum(1),atol=1e-10,rtol=0)
            rows.append([*loss,s])
    return np.mean(rows,0)

def gains(v):
    check(v[0]>0)
    return 100*(1-v[1:3]/v[0])

def run(root,out):
    rec,fc=[],[]
    for label,n in [('matrix_CD14',12),('exact_B',8)]:
        path=root/f'internal_{label}.npz'
        check(path.is_file() and not path.is_symlink())
        with np.load(path,allow_pickle=False) as src:
            check(set(src.files)=={'observed','forecast'})
            y=src['observed'].transpose(1,0,2).copy()
        check(y.shape==(n,6,40352) and np.isfinite(y).all())
        rec.append([label,n,6,n*6,*recognition(y)])
        for joint in [False,True]:
            base=forecast(y,joint)
            ranges=[]
            for axis in (0,1):
                v=np.array([gains(forecast(np.delete(y,k,axis),joint)) for k in range(y.shape[axis])])
                ranges.extend(np.stack([v.min(0),v.max(0)],axis=1).ravel())
            fc.append([label,'joint' if joint else 'familiar',n,6,*base,*gains(base),*ranges])
    for name,rows,cols in [('recognition',rec,'panel donors exposures queries accuracy chance null_mean null_q025 null_q975'),
                            ('calibration',fc,'panel task donors exposures zero_mse raw_mse scaled_mse mean_multiplier raw_gain_pct scaled_gain_pct donor_raw_min donor_raw_max donor_scaled_min donor_scaled_max exposure_raw_min exposure_raw_max exposure_scaled_min exposure_scaled_max')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/(name+'.csv'),index=False,mode='x')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.root,args.out)
