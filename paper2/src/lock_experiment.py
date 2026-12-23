"""Design an internal pooled CD4 forecast without accessing candidate responses."""
import hashlib,argparse
from pathlib import Path
import pandas as pd
import numpy as np

def digest(s):return hashlib.sha256(('extension42'+s).encode()).digest()

def qualify():
    from panel import URL,ETAG,Reader,h5py
    r=Reader(URL,'cache')
    assert r.tag==ETAG and r.size==16786240107
    with h5py.File(r,'r') as f:
        def col(k):
            v=f[k]
            if isinstance(v,h5py.Dataset):return v.asstr()[:].astype(str)
            ix=v['codes'][:]
            assert ix.min()>=0
            return v['categories'].asstr()[:][ix].astype(str)
        t,c,g=map(col,['obs/target_contrast','obs/culture_condition','var/gene_ids'])
        for k,offset in [('log_fc',8400321923),('lfcSE',5605016275)]:
            v=f['layers'][k]
            assert v.shape==(33983,10282) and v.dtype=='<f8' and v.chunks is None
            assert v.id.get_offset()==offset
    assert len(set(zip(t,c)))==len(t) and len(set(g))==10282
    assert sorted(set(c))==['Rest','Stim48hr','Stim8hr']
    with open('metadata.npz','xb') as h:np.savez(h,t=t,c=c,g=g)

def split(old):
    m=np.load('metadata.npz')
    t,c,g=[m[k] for k in ('t','c','g')]
    file=Path('inputs/hgnc.tsv')
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='fc4222387a3a348f28f535ceb61155ac4924812ce980af51b7a36c9db09a2165'
    h=pd.read_csv(file,sep='\t',dtype=str,keep_default_na=False)
    symbols={}
    for row in h.itertuples():
        if not row.ensembl_gene_id:continue
        for s in (row.symbol+'|'+row.prev_symbol+'|'+row.alias_symbol).upper().split('|'):
            if s:symbols.setdefault(s,set()).add(row.ensembl_gene_id)
    amb=set().union(*(v for v in symbols.values() if len(v)>1))
    h=h[h.ensembl_gene_id!=''].set_index('ensembl_gene_id')
    hg=h[h.gene_group_id!='']
    hg=hg[~hg.index.duplicated(keep=False)]
    levels=sorted(set(c))
    common=set.intersection(*(set(t[c==a]) for a in levels))
    annotated=common&set(hg.index)
    hist=sorted(annotated,key=lambda a:hashlib.sha256(('42'+a).encode()).digest())[:128]
    assert len(annotated)==9322 and np.array_equal(hist,np.load(old/'panel.npz')['ids'])
    groups={k:set(v.split('|')) if v else set() for k,v in h[~h.index.duplicated(keep=False)].gene_group_id.items()}
    train=hist[:96]
    fam=set.union(*(groups[k] for k in train))
    eligible=(common&set(groups))-amb-set(hist)
    bins={'linked':[],'family_out':[],'no_group':[]}
    for i in sorted(eligible,key=digest):
        bins['linked' if groups[i]&fam else 'family_out' if groups[i] else 'no_group'].append(i)
    status=['train']*96
    ids=list(train)
    for k,v in bins.items():
        assert len(v)>=64
        ids+=v[:64]
        status.extend([k]*64)
    lookup={v:i for i,v in enumerate(zip(t,c))}
    rows=np.array([[lookup[i,a] for i in ids] for a in levels])
    x=np.array([[f in groups[i] for f in sorted(fam)] for i in ids],float)
    assert not set(ids[96:])&set(hist) and len(set(ids))==len(ids)
    assert np.array_equal(rows[:,:96],np.load(old/'panel.npz')['rows'][:,:96])
    with open('panel.npz','xb') as f:np.savez(f,x=x,ids=ids,rows=rows,g=g,status=status)
    df=pd.DataFrame([[k,len(v),64,len(v)-64] for k,v in bins.items()],columns='stratum pool sample unused'.split())
    df.to_csv('transfer_design.csv',index=False,mode='x')
    print(len(common),len(annotated),len(common-set(groups)),len((common&set(groups))-set(hist)-eligible),x.shape)
    print(df.to_string(index=False))

def power(old):
    from response import read
    d=np.load(old/'panel.npz')
    loss=[]
    for j,idx in enumerate(d['rows'][:,96:]):
        a,ok=read(old/'test',idx)
        mask=ok&(d['ids'][96:,None]!=d['g'][None,:])
        model=np.load(old/f'fit{j}.npz')
        loss.append([np.where(mask,(model[k]-a)**2,0).sum(1)/mask.sum(1) for k in ['mean','message']])
    base,graph=np.mean(loss,0)
    rng=np.random.default_rng(42)
    records=[]
    for mult,shared,keep in [(1,0,1),(2,.02,.85)]:
        for size in (192,384,768,1536,3072):
            n=int(size*keep)
            ix=rng.integers(0,len(base),size=(2000,n))
            b=base[ix]
            residual=(graph-base*(graph.mean()/base.mean()))[ix]*mult
            shift=rng.normal(0,shared,(2000,1))
            noise=(residual+b*shift).mean(1)/b.mean(1)
            se=(residual+b*(shift-noise[:,None])).std(1,ddof=1)/np.sqrt(n)/b.mean(1)
            for effect in (0,.05,.10):
                for threshold in (0,.05):
                    p=(effect-noise-1.96*se>threshold).mean()
                    records.append([mult,shared,size,n,effect,threshold,p,np.sqrt(p*(1-p)/2000),
                                    np.mean(1.96*se),np.quantile(noise+1.96*se,.80)])
    pd.DataFrame(records,columns='scale shared nominal retained effect threshold upper_tail mcse half_width mde80_above_threshold'.split()).to_csv('planning.csv',index=False,mode='x')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['qualify','split','power'])
    p.add_argument('--old',type=Path)
    a=p.parse_args()
    if a.action=='qualify':qualify()
    else:{'split':split,'power':power}[a.action](a.old)
