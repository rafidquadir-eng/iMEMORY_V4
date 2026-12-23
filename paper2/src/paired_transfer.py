"""Exposed A549 CP to L1000 sensitivity only. No per-row outputs."""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold
from paired_smoke import train_stage1,train_stage2,predict,solve

def check(ok):
    if not ok:raise ValueError('panel check failed')

def blocks(plates):
    # Independent transitive grouping via shared plate membership.
    comp=np.arange(len(plates))
    seen={}
    for j,group in enumerate(plates):
        check(len(group)>0)
        for p in group:
            k=seen.setdefault(p,j)
            old,new=sorted([comp[k],comp[j]])
            comp[comp==new]=old
    return np.unique(comp,return_inverse=True)[1]

def strict(c,l,z):
    from plate_secondary import plate_splits
    labels=blocks(c)
    ref=GroupKFold(5,shuffle=True,random_state=325).split(z,groups=labels)
    sizes=[(917,273),(891,272),(898,274),(931,263),(919,273)]
    held=[]
    for (unused,tr,te),(_,test),size in zip(plate_splits(c,l,z),ref,sizes,strict=True):
        check(np.array_equal(te,test) and (len(tr),len(te))==size)
        ok=~np.isin(z,z[te])
        for plates in [c,l]:
            blocked=set.union(set(),*(plates[k] for k in te))
            ok&=np.array([not bool(p&blocked) for p in plates])
        check(np.array_equal(tr,np.flatnonzero(ok)))
        held.extend(te)
        yield tr,te,labels[tr]
    check(sorted(held)==list(range(len(z))))

def permute(group,seed):
    rng=np.random.default_rng(seed+9000)
    out=np.arange(len(group))
    for k in np.unique(group):
        ix=rng.permutation(np.flatnonzero(group==k))
        out[ix]=np.roll(ix,1)
    check(np.array_equal(np.sort(out),np.arange(len(out))) and np.array_equal(group,group[out]))
    return out

def compress(a):
    _,s,b=np.linalg.svd(a,full_matrices=False)
    check(s[11]>1e-10)
    v=b[:12].T
    scales=(a@v).std(0)
    return v/scales,scales[:,None]*v.T

def transfer(x,y,query,groups):
    # Inputs centered and standardized by the training set. No query expression.
    u,_=compress(x)
    v,back=compress(y)
    a,b,q=x@u,y@v,query@u
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pls=PLSRegression(n_components=12,scale=False).fit(x,y).predict(query)
    yield 'pls',pls
    yield 'pc_ridge',q@solve(a,b)@back
    for seed in range(680,685):
        ix=permute(groups,seed)
        for name,ns in [('partial',2),('joint',6),('private',0),('shuffled',2)]:
            views=[a,b[ix] if name=='shuffled' else b]
            z,d,_=train_stage1(views,ns,seed)
            enc=train_stage2(views,z,ns)
            pred=predict(q,0,(enc,d))[0]@back
            if name=='private':check((pred==0).all())
            yield name,pred
    yield 'qc',(len(caught),np.mean(ix!=np.arange(len(ix))),1-np.sum((y-b@back)**2)/np.sum(y**2))

def run(root,out):
    from rosetta_transfer import prepare,center,losses
    x,y,b,w,c,l,z,xc,yc,n,unique=prepare(root)
    check(xc==[52223,3264,58,7589,7589,1545] and yc==[27837,1485,978,4095,4095,1380])
    check((n,len(x),unique,len(set(z)))==(1368,1355,1349,1053))
    all_loss=[];support=[];seed_losses={}
    for fold,(tr,te,g) in enumerate(strict(c,l,z)):
        base=losses(x,y,b,w,tr,te)[['mean','structure','cp','fusion','well']].copy()
        a,t=center(x,tr),center(y,tr)
        store={}
        for name,pred in transfer(a[tr],t[tr],a[te],g):
            if name=='qc':
                support.append([fold,len(tr),len(te),len(set(g)),*pred])
                continue
            check(pred.shape==t[te].shape and np.isfinite(pred).all())
            store.setdefault(name,[]).append(np.mean((pred-t[te])**2,axis=1))
        for k,v in store.items():
            if k=='private':
                # Averaging identical floats need not be bit-exact. Check every seed.
                check(all(np.array_equal(loss,base['mean']) for loss in v))
                base[k]=v[0]
            else:base[k]=np.mean(v,axis=0)
            seed_losses.setdefault(k,[]).append(np.sum(v,axis=1))
        check(np.array_equal(base.private,base['mean']))
        base['fold']=fold
        all_loss.append(base)
    d=pd.concat(all_loss).sort_index()
    check(np.array_equal(d.index,np.arange(len(z))) and np.isfinite(d.values).all())
    byfold=d.groupby('fold').mean()
    df=d.drop(columns='fold')
    reference=Path(sys.modules['rosetta_transfer'].__file__).resolve().parents[1]/'reviews/20261223T064711Z/plate_first.csv'
    old=pd.read_csv(reference,index_col=0)
    for k in ('mean','structure','cp','fusion','well'):
        check(abs(old.loc[k,'mse']-df[k].mean())<1e-10)
    cl=df.groupby(z).sum()
    count=df.groupby(z).size().values
    ix=np.random.default_rng(871).integers(len(cl),size=(2000,len(cl)))
    summary=[]
    for k in df:
        seed=np.sum(seed_losses[k],axis=0)/len(d) if k in seed_losses else np.array([df[k].mean()])
        row=[k,df[k].mean(),seed.min(),seed.max()]
        for ref in ('cp','partial'):
            diff=(cl[k]-cl[ref]).values
            boot=diff[ix].sum(1)/count[ix].sum(1)
            fold=byfold[k]-byfold[ref]
            row.extend([diff.sum()/len(d),*np.quantile(boot,[.025,.975]),fold.min(),fold.max()])
        summary.append(row)
    out.mkdir(mode=0o700)
    cols='model mse seed_low seed_high'.split()+[f'{ref}_{s}' for ref in ('cp','partial')
        for s in ('delta','lo','hi','fold_low','fold_high')]
    pd.DataFrame(summary,columns=cols).to_csv(out/'cross_view.csv',index=False,float_format='%.10g')
    cols='fold train held training_batches pls_warnings shuffled_fraction training_response_retained'.split()
    pd.DataFrame(support,columns=cols).to_csv(out/'cross_view_qc.csv',index=False,float_format='%.10g')

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
