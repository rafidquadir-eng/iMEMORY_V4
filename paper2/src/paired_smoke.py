"""Independent linear two-stage experiment. No dataset, model or upstream code inputs."""
from pathlib import Path
import csv, sys
import numpy as np

CASES=('shared','private','mixed','nonlinear','batch')
N=240

def synthetic(case,seed,noise=.25):
    rng=np.random.default_rng(seed)
    batch=np.eye(4)[np.arange(360)%4]
    shared,a,b=tuple(rng.normal(size=(3,360,2)))
    u=(batch[:,[0,1]]-batch[:,[2,3]])*np.sqrt(2)
    def view(w,side):
        signal=shared if case in ('shared','mixed','nonlinear') else u if case=='batch' else shared*0
        if case=='nonlinear':
            signal=np.tanh(signal)+(side+.2)*np.sin(signal[:,::-1]*signal)
        f=np.c_[signal,w*(case!='shared')]
        return f@np.linalg.qr(rng.normal(size=(12,4)))[0].T*2+noise*rng.normal(size=(360,12))
    return (view(a,0),view(b,1)),batch,shared,(a,b),u

def solve(x,y):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)

def masks(ns):
    if ns not in (0,2,4,6): raise ValueError("dimensions")
    p=(6-ns)//2
    return [list(range(ns))+list(range(ns+i*p,ns+(i+1)*p)) for i in (0,1)]

def objective(x,y,w):
    e=x@w-y
    return np.sum(e**2)+np.sum(w**2),2*(x.T@e+w)

def train_stage1(views,ns,seed,steps=40):
    """Minimize paired standardized reconstruction SSE plus squared code and weight norms."""
    z=np.random.default_rng(seed+5000).normal(size=(len(views[0]),6))
    idx=masks(ns)
    history=[]
    for _ in range(steps):
        dec=np.zeros((2,6,12))
        for i,cols in enumerate(idx):
            dec[i,cols]=solve(z[:,cols],views[i])
        design=np.vstack([d.T for d in dec])
        target=np.vstack([x.T for x in views])
        z=solve(design,target).T
        history.append(objective(design,target,z.T)[0]+np.sum(dec**2))
    if not np.isfinite(history).all() or max(np.diff(history),default=0)>1e-7:
        raise ValueError("nonfinite or increasing objective")
    return z,dec,np.array(history)

def train_stage2(views,z,ns):
    """Fit each encoder to frozen shared and same-side private columns only."""
    weights=np.zeros((2,12,6))
    for i,cols in enumerate(masks(ns)):
        weights[i][:,cols]=solve(views[i],z[:,cols])
    return weights

def predict(x,i,model):
    enc,dec=model
    code=x@enc[i]
    return code@dec[1-i],code@dec[i],code

def score(y,z):
    return np.mean((y-z)**2)

def probe(x,z):
    if x.shape[1]==0:return np.nan
    return 1-score(z[N:],x[N:]@solve(x[:N],z[:N]))/np.mean(z[N:]**2)

def shuffle(batch,seed):
    rng=np.random.default_rng(seed+9000)
    perm=np.arange(N)
    for v in np.unique(batch[:N],axis=0):
        k=rng.permutation(np.flatnonzero((batch[:N]==v).all(1)))
        perm[k]=np.roll(k,1)
    return perm

def run(case,seed,noise=.25,ns=2):
    data,batch,shared,private,nuisance=synthetic(case,seed,noise)
    views=[(x-x[:N].mean(0))/x[:N].std(0) for x in data]
    train=[x[:N] for x in views]
    order=shuffle(batch,seed)
    models={}
    for name,k in [('partial',ns),('joint',6),('private',0),('shuffled',ns)]:
        v=train if name!='shuffled' else [train[0],train[1][order]]
        z,d,h=train_stage1(v,k,seed)
        models[name]=(train_stage2(v,z,k),d)
    cross={}
    recovery=[]
    for i in (0,1):
        x,y=views[i],views[1-i]
        src,dst=x[:N],y[:N]
        proj=np.random.default_rng(seed+8000+i).normal(size=(12,6))/np.sqrt(12)
        pred={'ridge':x[N:]@solve(src,dst),
              'random':x[N:]@proj@solve(src@proj,dst),
              'batch':batch[N:]@solve(batch[:N],dst),
              'concat':x[N:]@solve(np.c_[src,dst],dst)[:12]}
        for name,model in models.items():
            pred[name],own,c=predict(x,i,model)
            pred[name]=pred[name][N:]
            if name=='partial':
                s=c[:,:ns]
                p=c[:,masks(ns)[i][ns:]]
                bio=case in ('shared','mixed','nonlinear')
                priv=case!='shared'
                recovery.append([score(x[N:],own[N:]),probe(s,shared) if bio else np.nan,
                    probe(p,private[i]) if priv else np.nan,probe(s,private[i]) if priv else np.nan,
                    probe(p,shared) if bio else np.nan,probe(s,nuisance)])
        for name,out in pred.items():
            cross.setdefault(name,[]).append(score(y[N:],out))
    return cross,np.mean(recovery,0)

def summarize():
    for case in CASES:
        for noise,ns in [(.25,2),(.60,2),(.25,4)]:
            trials=[run(case,k,noise,ns) for k in range(680,685)]
            methods=[n for n in trials[0][0]]
            pred=np.array([[p[n] for n in methods] for p,_ in trials])
            paired=pred[:,methods.index('partial')].mean(1)
            delta=paired-pred[:,methods.index('ridge')].mean(1)
            means=pred.mean((0,2))
            yield [case,noise,ns,5,*means,*pred[:,methods.index('partial')].mean(0),
                   delta.min(),delta.max(),np.mean(pred[:,methods.index('shuffled')].mean(1)-paired),
                   *np.mean([p for _,p in trials],0)]

if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('case noise shared_dim seeds ridge random batch concat partial joint private shuffled '
                    'partial_ab partial_ba minus_ridge_min minus_ridge_max shuffled_minus_partial '
                    'own_mse shared_r2 private_r2 private_from_shared_r2 shared_from_private_r2 batch_from_shared_r2').split())
        for case,*r in summarize():
            w.writerow([case,*['%.8g'%v if np.isfinite(v) else 'NA' for v in r]])
