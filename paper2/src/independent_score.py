"""Single-release CD4 aggregate scoring and receipt check. Test responses stay private."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from intervention_models import seal,data,validate,check,sha,read

def endpoints(y,z,m):
    n=m.sum(1)
    check((n>=10).all())
    def avg(a):return np.where(m,a,0).sum(1)/n
    def center(a):return np.where(m,a-avg(a)[:,None],0)
    def ratio(u,v):return np.divide(u,v,out=np.full_like(u,np.nan),where=v>0)
    def cos(a,b):return ratio(avg(a*b),np.sqrt(avg(a*a)*avg(b*b)))
    def top(a):return np.argsort(-np.where(m,abs(a),-np.inf),axis=1,kind='stable')[:,:10]
    a,b=center(y),center(z)
    hit=[sum(y[i,k]*z[i,k]>0 for k in set(u)&set(v))/10 for i,(u,v) in enumerate(zip(top(y),top(z)))]
    return np.column_stack([avg((y-z)**2),avg(abs(y-z)),cos(y,z),cos(a,b),ratio(avg(a*b),avg(b*b)),hit])

def summarize(loss):
    rng=np.random.default_rng(42)
    ix=np.hstack([rng.integers(64,size=(2000,64))+k for k in (0,64,128)])
    rows=[]
    for mode in ['identity','also_context','assignment']:
        block={k:np.mean(v,axis=0) for (t,k),v in loss.items() if t==mode}
        base=block['selected']
        for k,v in block.items():
            dif=v-base
            delta=dif[ix].mean(1)
            b=base[ix].mean(1)
            rel=1-v[ix].mean(1)/b if b.min()>0 else np.full(len(b),np.nan)
            loo=(dif.sum()-dif)/191
            rows.append([mode,k,len(v),v.mean(),dif.mean(),*np.quantile(delta,[.025,.975]),
                         1-v.mean()/base.mean() if base.mean()>0 else None,*np.quantile(rel,[.025,.975]),
                         (v<base).sum(),loo.min(),loo.max(),1-v.mean()/block['mean'].mean() if block['mean'].mean()>0 else None])
    return rows

def score(d):
    dest=Path('scores')
    dest.mkdir()
    files=[np.load(f'pred{j}.npz') for j in range(3)]
    direct=d['ids'][96:,None]==d['g'][None,:]
    losses={};metrics=[];coverage=[];plan=[];support=[]
    for j,ix in enumerate(d['rows'][:,96:]):
        y,valid=read('test',ix)
        m=valid&~direct
        coverage.append([j,len(ix),valid.size,valid.sum(),(valid&direct).sum(),m.sum(),((y==0)&valid).sum(),m.sum(1).min()])
        for st in ('linked','family_out','no_group'):
            mask=d['status'][96:]==st
            support.append([j,st,mask.sum(),m[mask].sum(),(m[mask].sum(0)>0).sum(),(m[mask].all(0)).sum()])
        fit=np.load(f'trained{j}.npz')
        h=pd.read_csv(f'inner{j}.csv')
        for k,param in json.loads(str(fit['config'])).items():
            v=h[h.model==k]
            plan.append([j,k,param,v.hyper.nunique(),v.warnings.sum(),v[v.hyper==param].mse.mean(),k==str(fit['best'])])
        for k,z in files[j].items():
            mse=np.where(valid,(y-z)**2,0).sum(1)/valid.sum(1)
            losses.setdefault(('assignment',k),[]).append(mse)
            other=np.mean([q[k] for l,q in enumerate(files) if l!=j],0)
            for task,p in [('identity',z),('also_context',other)]:
                a=endpoints(y,p,m)
                losses.setdefault((task,k),[]).append(a[:,0])
                for st in ('linked','family_out','no_group'):
                    b=a[d['status'][96:]==st]
                    means=[c[np.isfinite(c)].mean() if np.isfinite(c).any() else None for c in b.T]
                    metrics.append([task,j,st,k,len(b),*means,*np.isfinite(b[:,2:5]).sum(0)])
    for name,table,cols in [
        ('forecast',summarize(losses),'task model targets mse delta lo hi relative rlo rhi wins delete_low delete_high r2'),
        ('diagnostics',metrics,'task context stratum model targets mse mae cosine pearson slope signed10 ncos npear nslope'),
        ('gene_support',support,'context stratum targets entries genes_any genes_all'),
        ('coverage',coverage,'context targets total valid direct downstream zeros minimum'),
        ('tuning',plan,'context model chosen trials warnings inner_mse selected')]:
        pd.DataFrame(table,columns=cols.split()).to_csv(dest/(name+'.csv'),index=False,na_rep='NA',float_format='%.12g')
    np.savez('loss.npz',**{a+'_'+b:v for (a,b),v in losses.items()})

def receipt(d):
    h=hashlib.sha256()
    for r in d['rows'][:,96:].flat:
        for off in (8400321923,5605016275):
            buf=Path(f'test/{r}-{off}').read_bytes()
            check(len(buf)==82256)
            h.update(buf)
    return dict(raw=h.hexdigest(),lock=sha('sealed.json'),loss=sha('loss.npz'),
                tables={p.name:sha(p) for p in sorted(Path('scores').glob('*.csv'))})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['score','verify'])
    parser.add_argument('revision')
    a=parser.parse_args()
    validate(a.revision)
    check(seal()==json.loads(Path('sealed.json').read_text()))
    d=data()
    if a.stage=='score':
        score(d)
        with open('release.json','x') as f:json.dump(receipt(d),f)
    else:check(receipt(d)==json.loads(Path('release.json').read_text()))
