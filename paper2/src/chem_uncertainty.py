"""Paired query-cluster bootstrap on fixed supervised fits, exposed panel only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from chem_development import sources,profiles,fingerprints,cosine,families,models,check,ap,fit,support

def weighted(v,p,r):
    """Every duplicate gets the precision at its tied threshold."""
    at_least=(p[None,:]>=p[:,None]).astype(float)
    precision=((r*v)@at_least.T)/np.maximum(r@at_least.T,1)
    return (precision*r*v).sum(1)/np.maximum(r@v,1)

def intervals(y,n,f,group,draws=2000):
    _,inv=np.unique(group,return_inverse=True)
    h=inv.max()+1
    r=np.random.default_rng(42).multinomial(h,np.full(h,1/h),draws)[:,inv]
    r=np.vstack((np.ones(len(group)),r))
    valid=np.ones(len(r),bool)
    all_ap={}
    eligible=np.flatnonzero(support(y,n))
    for j in eligible:
        v=y[:,j]
        mask=np.isfinite(v)
        obs=v[n:][mask[n:]]
        w=r[:,mask[n:]]
        valid&=(w@obs>0)&(w@(1-obs)>0)
        for k,p in fit(f,v,mask,n).items():
            score=p[mask[n:]]
            a=weighted(obs,score,w)
            check(abs(a[0]-ap(obs,score))<1e-12)
            all_ap.setdefault(k,[]).append(a)
    check(valid[0] and valid.sum()>1)
    cols={k:np.mean(u,0)[valid] for k,u in all_ap.items()}
    out=[]
    for k in ['early','late','graph']:
        for b in ['morgan','morphology','disabled'] if k=='graph' else ['morgan','morphology']:
            z=cols[k]-cols[b]
            out.append([k,b,len(eligible),h,draws,valid.sum()-1,z[0],*np.quantile(z[1:],[.025,.975])])
    return out

def run(root,manifest,out):
    files,c,a,w,controls,_,g,v,t=sources(root,manifest)
    x,b,d=profiles(files,w,controls,[g,t,t])
    ids=np.r_[g,t];n=len(g)
    s=fingerprints(c.loc[ids]);gr=families(c.loc[ids],s)
    check(not set(gr[:n])&set(gr[n:]))
    rows=[]
    for label,add in [('test',b),('same',d)]:
        z=np.vstack((x,add))
        f=models(s[:,:n],cosine(z)[:,:n],np.linalg.norm(z,axis=1),n)
        rows.extend([[label,*r] for r in intervals(a.loc[ids].values,n,f,gr[n:])])
    cols='source model reference labels clusters attempted complete delta_ap conditional_low conditional_high'
    pd.DataFrame(rows,columns=cols.split()).to_csv(out/'chemical_intervals.csv',mode='x',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','manifest','out']:p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.root,a.manifest,a.out)
