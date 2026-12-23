"""Train-only internal predictor, bound to the R2 registration. Run from a private directory."""
import argparse,hashlib,json,time,warnings,resource
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from response import read
ROOT=Path(__file__).resolve().parents[1]
REV='6ae3e0e81d5d22f0e61f830a4e36b3b3d0ce1b74'
PIN='fb11d61416461a77f7e60a2fdc8207ead5d57a0908b20f1a2275aa6b27cd08ec'
SIMPLE='zero mean shrink nearest ridge pcr projection mlp class'.split()

def check(v):
    if not v:raise ValueError('invalid R2 contract')

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def rewire(a,n):
    rng=np.random.default_rng(42)
    b=(a>0).astype(float)
    for lo,hi in [(0,n),(n,len(a))]:
        e=np.argwhere(b[lo:hi])+np.array([lo,0])
        for _ in range(10*len(e)):
            i,j=rng.integers(len(e),size=2)
            (u,v),(s,t)=e[[i,j]]
            if u==t or s==v or b[u,t] or b[s,v]:continue
            b[u,v]=b[s,t]=0
            b[u,t]=b[s,v]=1
            e[i,1],e[j,1]=t,v
        for axis in [0,1]:check(np.array_equal(b[lo:hi].sum(axis),(a[lo:hi]>0).sum(axis)))
    check(not b[:n].trace())
    return b

def candidates(x,q,y,wanted=None):
    n=len(x)
    z=np.vstack([x,q])[:,x.any(0)]
    u=z[:n]
    av=y.mean(0)
    v=y-av
    mean=np.broadcast_to(av,(len(q),len(av)))
    def take(k,h):return wanted is None or wanted[k]==h
    for k,p in [('zero',mean*0),('mean',mean)]:yield k,0,p
    for r in [.25,.5,.75]:
        if take('shrink',r):yield 'shrink',r,r*mean
    yield 'nearest',0,y[((z[n:,None]-u)**2).sum(2).argmin(1)]
    flag=u.any(1)
    yield 'class',0,np.stack([y[flag==f].mean(0) if (flag==f).any() else av for f in z[n:].any(1)])
    a=z@u.T
    np.fill_diagonal(a[:n],0)
    proj=np.tanh(z@np.random.default_rng(42).standard_normal((u.shape[1],u.shape[1])))
    def features():
        yield 'ridge',z
        yield 'projection',np.c_[z,proj,~z.any(1)]
        for k,b in [('graph',a),('binary',1.*(a>0)),('rewire',rewire(a,n))]:
            f=np.c_[z,b@u/b.sum(1,keepdims=True).clip(1)]
            if k=='graph':yield 'old',f
            yield k,np.c_[f,~b.any(1)]
    for k,f in features():
        f=f-f[:n].mean(0)
        gram=f[:n]@f[:n].T
        for r in ([1] if k=='old' else [.1,1,10,100]):
            if take(k,r):
                beta=np.linalg.solve(gram+r*np.eye(n),f[:n]@f[n:].T)
                yield k,r,av+beta.T@v
    l,s,h=np.linalg.svd(u-u.mean(0),full_matrices=False)
    for r in [5,10,20]:
        if take('pcr',r):
            m=min(r,np.linalg.matrix_rank(u-u.mean(0)))
            yield 'pcr',r,av+(((z[n:]-u.mean(0))@h[:m].T/s[:m])@l[:,:m].T)@v
    axes=np.linalg.eigh(v@v.T)[1][:,-10:]
    basis=axes.T@v
    basis/=np.linalg.norm(basis,axis=1,keepdims=True).clip(1e-14)
    for width in [32,64]:
        if not take('mlp',width):continue
        pred=[]
        for seed in [42,137,271]:
            net=MLPRegressor(hidden_layer_sizes=(width,),activation='tanh',random_state=seed)
            pred.append(net.fit(u,v@basis.T).predict(z[n:]))
        yield 'mlp',width,av+np.mean(pred,0)@basis

def save(p,**v):
    with open(p,'xb') as f:np.savez(f,**v)

def data():
    d=np.load('panel.npz')
    check(d['x'].shape==(288,114) and d['rows'].shape==(3,288) and len(set(d['ids']))==288)
    check(len(np.unique(d['rows']))==864 and not d['x'][160:].any())
    check(d['x'][96:160].any(1).all() and d['g'].shape==(10282,))
    return d

def fit(d):
    x=d['x'][:96]
    for j,idx in enumerate(d['rows'][:,:96]):
        y,ok=read('train',idx)
        check(ok.all())
        rows=[]
        for fold in range(4):
            val=np.arange(96)%4==fold
            mask=d['ids'][:96][val,None]!=d['g'][None,:]
            start=time.monotonic()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                for k,r,p in candidates(x[~val],x[val],y[~val]):
                    check(np.isfinite(p).all())
                    e=(((p-y[val])**2*mask).sum(1)/mask.sum(1)).mean()
                    rows.append([fold,k,r,e,len(w),time.monotonic()-start,resource.getrusage(0).ru_maxrss])
                    w.clear()
                    start=time.monotonic()
            pd.DataFrame(rows).tail(sum(a[0]==fold for a in rows)).to_csv(f'fold{j}-{fold}.csv',mode='x',index=False)
        df=pd.DataFrame(rows,columns='fold model hyper mse warnings seconds cumulative_kib'.split())
        df.to_csv(f'inner{j}.csv',mode='x',index=False)
        err=df.groupby(['model','hyper'],sort=False).mse.mean()
        choices={k:float(err[k].idxmin()) for k in df.model.unique()}
        best=min(SIMPLE,key=lambda k:err[k].min())
        save(f'trained{j}.npz',x=x,y=y,config=json.dumps(choices),best=best)

def predict(d):
    for j in range(3):
        f=np.load(f'trained{j}.npz')
        cfg=json.loads(str(f['config']))
        check(np.array_equal(f['x'],d['x'][:96]))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            out={k:p for k,r,p in candidates(f['x'],d['x'][96:],f['y'],cfg)}
        check(out.keys()==cfg.keys() and all(np.isfinite(a).all() for a in out.values()))
        out['selected']=out[str(f['best'])]
        print(j,str(f['best']),len(w),'warnings',sorted(set(v.category.__name__ for v in w)))
        save(f'pred{j}.npz',**out)

def seal():
    files=['panel.npz']+[f'{name}{j}.{ext}' for name,ext in [('inner','csv'),('trained','npz'),('pred','npz')] for j in range(3)]
    return dict(revision=REV,protocol=PIN,program=sha(__file__),files={p:sha(p) for p in files})

def validate(rev):
    check(rev==REV and sha(ROOT/'reviews/20261223T005113Z/protocol.json')==PIN)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['fit','predict','seal'])
    parser.add_argument('revision')
    args=parser.parse_args()
    validate(args.revision)
    check(not Path('test').exists() and not Path('sealed.json').exists())
    if args.stage=='seal':
        receipt=seal()
        with open('sealed.json','x') as f:json.dump(receipt,f)
        for p in [*receipt['files'],'sealed.json']:Path(p).chmod(0o400)
    else:{'fit':fit,'predict':predict}[args.stage](data())
