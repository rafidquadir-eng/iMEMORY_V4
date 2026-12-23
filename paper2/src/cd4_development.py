"""Recompute exposed CD4 forecasts only. No network or reserve reader. Aggregate export."""
import argparse,json,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

def check(ok):
    if not ok:raise ValueError('CD4 development contract')

def close(a,b,tol=1e-9):
    check(np.allclose(a,b,rtol=0,atol=tol))

def edges(x,n):
    a=x@x[:n].T
    np.fill_diagonal(a[:n],0)
    return a

def shuffle(a,n):
    b=(a>0).astype(float)
    rng=np.random.default_rng(42)
    for lo,hi in [(0,n),(n,len(b))]:
        pairs=np.argwhere(b[lo:hi])+[lo,0]
        for _ in range(10*len(pairs)):
            i,j=rng.integers(len(pairs),size=2)
            (u,v),(s,t)=pairs[[i,j]]
            if u==t or s==v or b[u,t] or b[s,v]:continue
            b[u,t]=b[s,v]=1
            b[u,v]=b[s,t]=0
            pairs[i,1],pairs[j,1]=t,v
        for ax in [0,1]:close(b[lo:hi].sum(ax),(a[lo:hi]>0).sum(ax))
    check(not np.trace(b[:n]))
    return b

def design(x,a):
    u=x[:a.shape[1]]
    msg=(a@u)/np.maximum(1,a.sum(1,keepdims=True))
    empty=(a.sum(1)==0)
    return dict(ridge=x,flag=np.c_[x,empty],message=np.c_[x,msg],graph=np.c_[x,msg,empty])

def primal(z,y,r,omit):
    """Intercept unpenalized. Each direct response removed separately by ridge deletion."""
    n=len(y)
    check(r>0 and omit.shape==y.shape and np.all(omit.sum(0)<=1))
    a=z-z[:n].mean(0)
    h=a@np.linalg.solve(a[:n].T@a[:n]+r*np.eye(a.shape[1]),a[:n].T)+1/n
    f=h@y
    rows,cols=np.where(omit)
    diag=h[rows,rows]
    check(np.all(diag<1))
    correction=(y[rows,cols]-f[rows,cols])/(1-diag)
    clean=f[n:].copy()
    clean[:,cols]-=h[n:,rows]*correction
    return f[n:],clean

def read_checked(p):
    check(p.is_file() and not p.is_symlink())
    return np.load(p,allow_pickle=False)

def inputs(root):
    check(root.is_dir() and not root.is_symlink() and not (root/'test').is_symlink())
    with read_checked(root/'panel.npz') as p:
        rows=p['rows']
        x=p['x'].astype(float)
        ids,g=p['ids'].astype(str),p['g'].astype(str)
        check(x.shape==(288,114) and rows.shape==(3,288) and g.shape==(10282,) and ids.shape==(288,))
        check(len(np.unique(ids))==288 and len(np.unique(g))==10282)
        check(np.issubdtype(rows.dtype,np.integer) and len(np.unique(rows))==864 and rows.min()>=0)
        check(np.isin(x,[0,1]).all() and x[96:160].any(1).all() and not x[160:].any())
        omit=ids[:,None]==g
    return x,rows[:,96:],omit

def outcomes(root,rows):
    def load(i,offset):
        path=root/'test'/f'{i}-{offset}'
        check(path.is_file() and not path.is_symlink() and path.stat().st_size==10282*8)
        return np.fromfile(path,dtype='<f8')
    y,se=[np.stack([load(i,k) for i in rows.flat]).reshape(3,192,-1)
          for k in (8400321923,5605016275)]
    check(np.isfinite(y).all() and np.isfinite(se).all() and (se>0).all())
    return y

def neural(x,y,cfg):
    """Recreate capped iterations using only prior train observations."""
    counts=[]
    for fold in range(5):
        use=np.arange(len(y))%4!=fold
        u=x[use][:,x[use].any(0)]
        v=y[use]-y[use].mean(0)
        basis=np.linalg.eigh(v@v.T)[1][:,-10:].T@v
        basis/=np.linalg.norm(basis,axis=1,keepdims=True).clip(1e-14)
        for k in ([32,64] if fold<4 else [int(cfg['mlp'])]):
            for seed in (42,137,271):
                with warnings.catch_warnings(record=True) as logs:
                    warnings.simplefilter('always')
                    m=MLPRegressor(hidden_layer_sizes=(k,),activation='tanh',random_state=seed)
                    m.fit(u,v@basis.T)
                counts.append((fold==4,m.n_iter_==m.max_iter,
                               sum(issubclass(w.category,ConvergenceWarning) for w in logs)))
    return np.array(counts,int)

def learned(root,j,x,designs,omit):
    with read_checked(root/f'trained{j}.npz') as f:
        cfg=json.loads(str(f['config']))
        y=f['y']
        check(y.shape==(96,10282) and np.isfinite(y).all() and np.array_equal(x[:96],f['x']))
        check(str(f['best'])=='shrink' and cfg['shrink']==.75 and cfg['graph']==100)
    mean=np.broadcast_to(y.mean(0),(192,y.shape[1]))
    out={'mean':mean,'selected':.75*mean}
    mu=(y.sum(0)-(y*omit).sum(0))/(len(y)-omit.sum(0))
    out['selected_mask']=np.broadcast_to(.75*mu,mean.shape)
    for name,z in designs.items():
        r=cfg['rewire'] if name=='rewire' else 100
        p,m=primal(z,y,r,omit)
        out[name]=p
        if name in ['ridge','graph','rewire']:out[name+'_mask']=m
        if name!='rewire':out[name+'_scaled']=p-.25*mean
    if cfg['ridge']!=100:
        out['ridge_selected']=primal(x,y,cfg['ridge'],omit)[0]
    with read_checked(root/f'pred{j}.npz') as f:
        for name in ('mean','selected','graph','rewire','ridge'):
            original='ridge_selected' if name=='ridge' and cfg['ridge']!=100 else name
            close(out[original],f[name])
        close(f['class'],f['mean'])
    return out,neural(x[:96],y,cfg),cfg['ridge'],cfg['rewire']

def loss(p,y,omit):
    check(p.shape==y.shape and omit.shape==y.shape[1:] and np.isfinite(p).all())
    check((~omit).any(1).all())
    d=np.square(p-y)
    return ((d*(~omit)).sum(-1)/(~omit).sum(-1)).mean(0),d.mean()

def matched(p,y,omit):
    """Compare both possible assignments on the intersection of downstream features."""
    i,j=np.triu_indices(p.shape[1],1)
    check(len(i)>0)
    margins=[]
    for start in range(0,len(i),64):
        a,b=i[start:start+64],j[start:start+64]
        common=~(omit[a]|omit[b])
        check(common.any(1).all())
        delta=(p[:,a]-p[:,b])*(y[:,a]-y[:,b])
        margins.extend(((delta*common).sum(-1)/common.sum(-1)).mean(0))
    z=np.array(margins)
    wins=(z>1e-12).sum()
    ties=(abs(z)<=1e-12).sum()
    return len(z),wins,ties,(wins+ties/2)/len(z),z.mean()

def report(root,out):
    x,rows,omit=inputs(root)
    a=edges(x,96)
    features=design(x,a)
    features['rewire']=design(x,shuffle(a,96))['graph']
    heads,logs,ridge,rewire=zip(*(learned(root,j,x,features,omit[:96]) for j in range(3)))
    check(len(set(ridge))==1 and len(set(rewire))==1)
    preds={name:np.stack([h[name] for h in heads]) for name in heads[0]}
    y=outcomes(root,rows)
    groups={'overall':slice(None),'linked':slice(64),'family_out':slice(64,128),'no_group':slice(128,192)}
    result,pairs,stats=[],[],[]
    for context in [False,True]:
        forecast={k:(p.sum(0)-p)/2 if context else p for k,p in preds.items()}
        ref=loss(forecast['selected'],y,omit[96:])[0]
        for k,p in forecast.items():
            l,full=loss(p,y,omit[96:])
            result.append(['also_context' if context else 'identity',k,full,*[l[s].mean() for s in groups.values()],
                          (l-ref).mean(),100*(1-l.mean()/ref.mean())])
            if not context and k in ('graph','selected','ridge','rewire','graph_mask','graph_scaled','message','flag'):
                pairs.append([k,*matched(p[:,:64],y[:,:64],omit[96:160])])
    u=x[96:]
    for name,s in groups.items():
        q=u[s]
        deg=(a[96:][s]>0).sum(1)
        stats.append([name,len(q),len(np.unique(q,axis=0)),(~q.any(1)).sum(),
                      (q[:,None]==x[None,:96]).all(2).any(1).sum(),deg.min(),deg.mean(),deg.max(),
                      omit[96:][s].sum()*3,*[len(np.unique(p[s],axis=0)) for p in preds['graph']]])
    counts=np.concatenate(logs)
    for final in [0,1]:
        part=counts[counts[:,0]==final]
        check(len(part)==(9 if final else 72))
    for name,data,cols in [
        ('transfer_matrix',result,'task model all_features downstream linked family_out no_group delta_selected gain_pct'),
        ('target_information',stats,'stratum targets descriptors blank exact_train_match degree_min degree_mean degree_max direct_removed unique_context1 unique_context2 unique_context3'),
        ('swap',pairs,'model pairs wins ties credit swapped_minus_correct'),
        ('fit_audit',[[omit[:96].sum()*3,ridge[0],rewire[0],*[v for f in [0,1] for v in counts[counts[:,0]==f,1:].sum(0)]]],
         'training_direct ridge_penalty rewire_penalty inner_capped inner_warnings final_capped final_warnings')]:
        pd.DataFrame(data,columns=cols.split()).to_csv(out/(name+'.csv'),index=False,mode='x')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    report(args.root,args.out)
