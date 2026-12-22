"""Known-truth matched shifts only. Truth enters simulation and evaluation."""
import sys,time
from itertools import permutations
import autograd.numpy as a
from autograd import grad
from autograd.misc.optimizers import adam
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def simulate(seed):
    r=np.random.default_rng(seed)
    d=np.repeat(np.arange(120)%3,2)
    c=np.tile([[-1.],[1.]],(120,1))
    m=np.eye(3)[d]*r.uniform(.5,1.5,(120,1)).repeat(2,axis=0)
    x=np.c_[m,c,m*c]
    u=m[:,r.permutation(3)]*(1+.25*c)
    w=np.array([[0.,.7,0.],[0.,0.,-.5],[0.,0.,0.]])
    h=u@(np.eye(3)+w+w@w)
    mu=h@np.linalg.qr(r.normal(size=(6,3)))[0].T
    ctrl,treated=r.normal(0,.1,(2,240,4,6))
    y=mu[:,None,:]+treated-ctrl
    assert np.allclose(x[::2,:3],x[1::2,:3]) and len(np.unique(x[:,:3],axis=0))==120
    assert set(map(tuple,x[:144,:3])).isdisjoint(map(tuple,x[144:,:3]))
    return x,y,u,w


def mmd(p,q):
    def k(x,y):
        return a.mean(a.exp(-.5*a.sum((x[:,:,None,:]-y[:,None,:,:])**2,axis=3)))
    return k(p,p)+k(q,q)-2*k(p,q)


def fit(name,seed,x,y,test):
    r=np.random.default_rng(seed+10000)
    if name=='zero': return np.zeros((len(test),6)),0,None
    if name=='mean': return np.tile(y.mean((0,1)),(len(test),1)),6,None
    if name=='ridge': return Ridge(alpha=1).fit(x,y.mean(1)).predict(test),48,None
    width=12 if name=='mlp' else 3
    params=[r.normal(0,.2,(7,width)),np.zeros(width),r.normal(0,.2,(width,6)),np.zeros(6)]
    if width==3:
        params.append(np.full(3,-2.))
        if name!='free': params.append(r.normal(0,.2,2))
    def chain(p):
        if len(p)!=6: return a.zeros((3,3))
        return p[5][0]*np.eye(3,k=1)*np.array([[1],[0],[0]])+p[5][1]*np.eye(3,k=1)*np.array([[0],[1],[0]])
    def loss(p,step):
        z=a.dot(x,p[0])+p[1]
        if width==12: return a.mean((a.tanh(z)@p[2]+p[3]-y.mean(1))**2)
        w=chain(p)
        kl=.5*a.mean(z*z+a.exp(2*p[4])-1-2*p[4])
        samples=z[:,None,:]+a.exp(p[4])*r.normal(size=(len(x),4,3))
        out=a.dot(a.reshape(samples,(-1,3)),(a.eye(3)+w+w@w)@p[2]).reshape((-1,4,6))+p[3]
        return a.mean((out-y)**2)+.001*kl+(.1*mmd(out,y) if name=='mmd' else 0.)
    p=adam(grad(loss),params,step_size=.02,num_iters=200)
    n=sum(t.size for t in p)
    z=test@p[0]+p[1]
    if width==12: return np.tanh(z)@p[2]+p[3],n,None
    w=chain(p)
    return z@(np.eye(3)+w+w@w)@p[2]+p[3],n,(z,w)


def alignment(latent,truth,w):
    if latent is None: return np.nan,np.nan
    z,weight=latent
    corr=np.abs(np.corrcoef(truth[:48].T,z[:48].T)[:3,3:])
    assert np.isfinite(corr).all()
    order=list(max(permutations(range(3)),key=lambda o:sum(corr[i,j] for i,j in enumerate(o))))
    accuracy=(np.abs(z[48:,order]).argmax(1)==truth[48:].argmax(1)).mean()
    def closure(b):
        e=np.abs(b)>=.1
        return e|(e@e)
    return accuracy,int((closure(weight)[np.ix_(order,order)]!=closure(w)).sum())


def scores(y,p):
    def cos(a,b):
        d=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        return np.divide((a*b).sum(1),d,out=np.full(len(d),np.nan),where=d>0)
    center=lambda t:t-t.mean(1,keepdims=True)
    ix=lambda t:np.argsort(-np.abs(t),axis=1,kind='stable')[:,:2]
    top=[sum(j in i and np.sign(v[j])==np.sign(u[j]) for j in k)/2
         for i,k,u,v in zip(ix(y),ix(p),y,p)]
    err=(p-y)**2
    assert np.all(np.sum(center(y)**2,axis=1)>0)
    r2=1-err.sum(1)/np.sum(center(y)**2,axis=1)
    extra=[cos(y,p),cos(center(y),center(p)),r2,top]
    return err.reshape(24,2,6).mean((1,2)),[np.nanmean(v) if np.isfinite(v).any() else np.nan
        for v in extra],int(np.isnan(extra).sum())


def run(phase):
    seeds={'dev':range(800,802),'eval':range(810,820)}[phase]
    records,failures=[],[]
    assert mmd(np.ones((2,4,6)),np.ones((2,4,6)))==0
    models=['ridge','zero','mean','mlp','free','chain','mmd']
    for seed in seeds:
        x,y,u,w=simulate(seed)
        for model in models:
            start=time.monotonic()
            try:
                p,n,z=fit(model,seed,x[:144],y[:144],x[144:])
                elapsed=time.monotonic()-start
                assert p.shape==(96,6) and np.isfinite(p).all()
                err,extra,missing=scores(y[192:].mean(1),p[48:])
                if model=='ridge': baseline=err
                records.append([seed,model,n,elapsed,err.mean(),(err-baseline).mean(),
                                *extra,missing,*alignment(z,u[144:],w)])
            except Exception as e:
                failures.append([seed,model,type(e).__name__])
                if model=='ridge': break
    cols='seed model parameters seconds mse minus_ridge cosine pearson r2 signed2 undefined target_acc closure_errors'.split()
    df=pd.DataFrame(records,columns=cols)
    f=pd.DataFrame(failures,columns=['seed','model','error'])
    pd.DataFrame([[m,(df.model==m).sum(),(f.model==m).sum()] for m in models],
        columns=['model','completed','failed']).to_csv('failure_counts.csv',index=False)
    if failures: raise ValueError(f.error.value_counts().to_dict())
    df.to_csv('ablations.csv',index=False,float_format='%.8g')
    by=df.groupby('model')
    result=by[cols[2:]].mean()
    result['seeds']=by.size()
    result['paired_mcse']=by.minus_ridge.sem()
    result.to_csv('ood_metrics.csv',float_format='%.8g')
    assert len(df)==len(seeds)*7


if __name__=='__main__':
    run(sys.argv[1])
