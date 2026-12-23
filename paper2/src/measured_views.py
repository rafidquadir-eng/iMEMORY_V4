"""Measured-label sensitivities on the exposed panel. No new test claims."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from exploration import gallery,diffuse,edges
from retrieval import norm,qc
from development import labels,cosine
from jump_replay import table

def swapped(a,rng,strata):
    w=edges(a)
    ix=np.argwhere(w>0)
    for _ in range(10*len(ix)):
        i,j=rng.integers(len(ix),size=2)
        (x,u),(y,v)=ix[[i,j]]
        if strata[u]!=strata[v] or w[x,v] or w[y,u]:continue
        w[x,v]=w[y,u]=.2
        w[x,u]=w[y,v]=0
        ix[i,1],ix[j,1]=v,u
    for k in [0,1]:assert np.allclose(w.sum(k),edges(a).sum(k))
    return w

def external_scale(g,q):
    df=pd.read_csv('private_split.csv',dtype=str)
    idx=[];blocks=[];vehicles=[]
    for i in (0,2,4,9):
        a=pd.read_parquet(f'inputs/gallery{i}.parquet')
        a.columns=a.columns.str.removeprefix('Metadata_')
        keys=['Source','Plate','Well']
        v=df[df.plate_order==str(i)].merge(a,on=keys,validate='1:1')
        x=v[[c for c in a if c not in keys]].to_numpy(float)
        if i!=9:vehicles.extend(x[v.vehicle=='True'])
        keep=v.role.eq('repeat' if i==9 else 'gallery')
        idx.extend(v[keep].JCP2022)
        blocks.extend(x[keep])
    z,m=norm(np.array(blocks),np.array(vehicles))
    data=pd.DataFrame(z[:,m],index=idx).loc[np.r_[g,q]].values
    return cosine(data)[len(g):,:len(g)]

def main(out):
    d=np.load('blind.npz')
    g,s,m=gallery()
    assert np.array_equal(g,d['gallery'])
    l=labels()
    group=l.loc[g].values
    df=pd.read_csv('private_split.csv',dtype=str)
    strata=df[df.role=='gallery'].set_index('JCP2022').loc[g].plate_order.values
    rows=[]
    for role in ['same','test']:
        t=l.loc[d[role]].values
        y=table('annotation.csv').set_index('JUMP_ID').loc[g,t].T.replace('',np.nan).astype(float).values
        pos=(y==1).sum(1)
        use=(pos>=10)&((y==0).sum(1)>=10)
        def macro(v):
            order=np.argsort(-np.where(np.isfinite(y),v,-np.inf),axis=1,kind='stable')
            hit=np.take_along_axis(y,order,axis=1)==1
            ap=(hit*hit.cumsum(1)/np.arange(1,201)).sum(1)/pos.clip(1)
            return pd.Series(ap[use]).groupby(t[use]).mean()
        a,b=d[role+'_structure'],d[role+'_morphology']
        both=(a+b)/2
        k=(s+m)/2
        labels_kernel=(group[:,None]==group).astype(float)
        models=dict(structure=a,morphology=b,average=both,typed=(diffuse(a,s)+diffuse(b,m))/2,
                    homogeneous=diffuse(both,k),kernel=both@np.linalg.solve(k+np.eye(len(g)),labels_kernel))
        feat=np.c_[s,m]
        models['concatenated']=np.c_[a,b]@feat.T@np.linalg.solve(feat@feat.T+np.eye(len(g)),labels_kernel)
        if role=='test':models['no_site_controls']=external_scale(g,d[role])
        rng=np.random.default_rng(42)
        null=[macro((a+b+swapped(a,rng,strata)@s+swapped(b,rng,strata)@m)/4).mean() for _ in range(100)]
        for name,v in models.items():
            p=macro(v)
            delta=p-macro(a)
            omit=(delta.sum()-delta)/(len(p)-1)
            rows.append([role,name,len(p),use.sum(),p.mean(),delta.mean(),omit.min(),omit.max(),
                         np.mean(null) if name=='typed' else None,(1+sum(z>=p.mean() for z in null))/101 if name=='typed' else None])
    out.mkdir()
    cols='source method targets eligible macro_ap minus_structure omit_low omit_high rewire_mean upper_fraction'
    pd.DataFrame(rows,columns=cols.split()).to_csv(out/'view_ablation.csv',index=False,na_rep='NA')
    if Path('replicate_qc.csv').exists():raise FileExistsError
    qc()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
