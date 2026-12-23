"""Independent SVD and raw-slice check. Run after scoring."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def check(ok):
    if not ok:raise ValueError('Independent aggregate validation failed')

def winner(tab,models):
    options=[]
    for name in models:
        sub=tab[tab.model==name]
        check(len(sub)>0)
        for h,a in sub.groupby('hyper',sort=False):
            check(len(a)==4 and a.fold.nunique()==4 and np.isfinite(a.mse).all())
            options.append((name,h,float(a.mse.mean())))
    return min(options,key=lambda o:o[2])[:2]

def run():
    p=np.load('panel.npz')
    x=p['x'].astype(float)
    ids,g,rows=p['ids'].astype(str),p['g'].astype(str),p['rows']
    check(x.shape[0]==288 and rows.shape==(3,288) and len(set(ids))==288 and len(set(g))==10282)
    check(len(np.unique(rows))==rows.size and np.isin(x,[0,1]).all())
    X=x[:96]
    def descriptor(i):
        weights=np.count_nonzero(X[:,x[i]>0],axis=1)
        if i<96:weights[i]=0
        msg=np.average(X,axis=0,weights=weights) if weights.any() else np.zeros(X.shape[1])
        return np.r_[x[i],msg,int(not weights.any())]
    Z=np.stack([descriptor(i) for i in range(288)])
    names='zero mean shrink nearest ridge pcr projection mlp class'.split()
    loss=np.empty((3,192,2))
    counts=np.empty((3,192,3),int)
    for j in range(3):
        pred=np.load(f'pred{j}.npz')
        tab=pd.read_csv(f'inner{j}.csv',dtype={'hyper':str},keep_default_na=False)
        name,h=winner(tab,names)
        _,a=winner(tab,['graph'])
        check(np.array_equal(pred[name],pred['selected']))
        y=np.load(f'trained{j}.npz')['y']
        check(y.shape==(96,len(g)) and np.isfinite(y).all())
        ref=Ridge(alpha=float(a),solver='svd').fit(Z[:96],y).predict(Z[96:])
        fit=np.stack([pred['graph'],pred['selected']])
        check(fit.shape==(2,192,len(g)) and np.isfinite(fit).all())
        check(np.allclose(ref,fit[0],rtol=0,atol=1e-9))
        if name=='shrink':check(np.allclose(fit[1],float(h)*y.mean(0),rtol=0,atol=1e-12))
        for i,k in enumerate(rows[j,96:]):
            v,se=[np.fromfile(f'test/{k}-{o}',dtype='<f8') for o in (8400321923,5605016275)]
            check(v.shape==se.shape==g.shape)
            ok=np.isfinite(v)&np.isfinite(se)&(se>0)
            keep=ok&(g!=ids[96+i])
            counts[j,i]=[ok.sum(),(ok&~keep).sum(),keep.sum()]
            check(keep.sum()>=10)
            for m in (0,1):
                e=v[keep]-fit[m,i,keep]
                loss[j,i,m]=e@e/len(e)
    rng=np.random.default_rng(42)
    draws=np.concatenate([rng.integers(64,size=(2000,64))+k for k in (0,64,128)],axis=1)
    out=[]
    for label,s in [('overall',slice(None)),('linked',slice(64)),('family_out',slice(64,128)),('no_group',slice(128,192))]:
        target=loss.mean(axis=0)
        m,b=target[s].mean(axis=0)
        u,v=target[draws[:,s]].mean(axis=1).T
        ci=lambda z:np.percentile(z,[2.5,97.5]).tolist()
        check(b>0 and (v>0).all())
        out.append([label,len(target[s]),*counts[:,s].sum(axis=(0,1)),m,b,m-b,*ci(u-v),1-m/b,*ci(1-u/v)])
    cols='group targets valid direct downstream mse selected delta lo hi relative rlo rhi'
    frame=pd.DataFrame(out,columns=cols.split())
    comp=pd.read_csv('scores/forecast.csv').query('task=="identity" and model=="graph"').iloc[0]
    for k in 'mse delta lo hi relative rlo rhi'.split():check(abs(comp[k]-frame[k][0])<1e-10)
    frame.to_csv('crosscheck.csv',index=False,mode='x')

if __name__=='__main__':run()
