"""Exploratory conditional Gaussian feature-graph policies on exposed physical benchmarks only."""
from pathlib import Path
from itertools import combinations
from functools import lru_cache
import hashlib, sys
import numpy as np
import pandas as pd
from scipy.special import softmax, xlogy

METHODS=['random','entropy','reduction','variance','diversity']
def entropy(q):
    return -xlogy(q,q).sum(axis=-1)

@lru_cache(None)
def nodes(n):
    a,w=np.polynomial.hermite.hermgauss(n)
    return a*np.sqrt(2),w/np.sqrt(np.pi)

def posterior(pair,ix,y,noise):
    means=[];cov=[];logp=[]
    for x in pair:
        t=x[ix]
        h=np.eye(x.shape[1])+t.T@t/noise
        c=np.linalg.inv(h)
        b=c@t.T@y/noise
        means.append(x@b)
        cov.append(x@c)
        logp.append(-.5*(np.linalg.slogdet(h)[1]+np.sum((t@b-y)**2)/noise+b@b))
    return np.stack(means),cov,softmax(logp)

def utilities(pair,m,c,w,noise,n=32):
    """Expected posterior entropy drop and variance of future mixture means."""
    h,k=nodes(n)
    covariance=np.stack([s@x.T for s,x in zip(c,pair)])
    diagonal=np.diagonal(covariance,axis1=1,axis2=2)
    var=diagonal+noise
    center=w@m
    marginal=w@(diagonal+(m-center)**2)
    z=(m[:,:,None]+np.sqrt(var[:,:,None])*h).transpose(1,0,2).reshape(len(center),-1)
    mass=np.outer(w,k).ravel()
    ll=np.log(np.maximum(w,1e-300))[:,None,None]-.5*(
        np.log(var[:,:,None])+(z-m[:,:,None])**2/var[:,:,None])
    q=softmax(ll,axis=0)
    info=entropy(w)-entropy(q.transpose(1,2,0))@mass
    change=(q[0]-w[0])[:,:,None]*(m[0]-m[1])
    for j in [0,1]:
        change+=(q[j]*(z-m[j,:,None])/var[j,:,None])[:,:,None]*covariance[j,:,None,:]
    gain=(change**2).mean(axis=2)@mass
    return np.stack([info,gain,marginal])

def forecast(features,ix,observed,noise,acquire):
    pred=[];values=[];unc=[]
    for pair,y in zip(features,observed.T,strict=True):
        m,c,w=posterior(pair,ix,y,noise)
        pred.append([w@m,m.mean(0),m[1]])
        unc.append(entropy(w))
        if acquire:values.append(utilities(pair,m,c,w,noise))
    scores=np.mean(values,0) if acquire else None
    return np.stack(pred),np.mean(unc),scores

def summarize(device,scenarios,y,dist,features,noise,budget):
    utility={};states={}
    def state(ix,score):
        key=tuple(sorted(ix))
        if key not in states or (score and key not in utility):
            known=list(key)
            p,h,v=forecast(features,known,y[known],noise,score)
            if score:utility[key]=np.vstack([v,dist[:,known].min(axis=1)])
            states[key]=(p,h)
        return states[key],utility.get(key)
    rng=np.random.default_rng(42)
    stats=[];wind=device=='wind'
    for initial,pool,test in scenarios:
        if len(set(initial+pool+test))!=len(y) or len(initial+pool+test)!=len(y):
            raise ValueError("invalid split")
        first=None
        for method in [*range(1,5),0]:
            for _ in range(2000 if wind and not method else 1):
                ix=list(initial)
                path=rng.permutation(pool) if wind and not method else None
                history=[];picks=[]
                for b in range(budget+1):
                    if not method and not wind:
                        hist=[state(initial+add,False)[0] for add in combinations(pool,b)]
                    else:
                        st,acq=state(ix,bool(method and b<budget))
                        hist=[st]
                    history.append(hist)
                    if b==budget or (not method and not wind):continue
                    if method:
                        allowed=[j for j in pool if j not in ix]
                        pick=allowed[np.argmax(acq[method-1,allowed])]
                    else:pick=path[b]
                    if pick in ix or pick not in pool:raise ValueError("action")
                    ix.append(pick);picks.append(pick)
                losses=[];uncertainty=[]
                for group in history:
                    ps=np.stack([p for p,h in group])
                    losses.append(((ps[:,:,:,list(test)]-y[list(test)].T[None,:,None,:])**2).mean((0,1,3)))
                    uncertainty.append(np.mean([h for p,h in group]))
                area=np.trapezoid(losses,axis=0)/budget
                if method==1:first=picks[0]
                agreement=int(picks[0]==first) if method else 1/len(pool)
                stats.append([METHODS[method],*area,losses[-1][0],uncertainty[0],uncertainty[-1],agreement])
                if wind and not method:states.clear()
    df=pd.DataFrame(stats,columns='policy mixture equal full endpoint entropy_start entropy_end agree_entropy_first'.split())
    avg=df.groupby('policy').mean()
    avg['minus_random']=avg.mixture-avg.loc['random','mixture']
    rand=df.loc[df.policy=='random','mixture']
    avg['random_mcse']=rand.std()/np.sqrt(len(rand)) if wind else 0
    avg['device']=device
    return avg.reset_index()

def main(root,light,wind,out):
    sys.path.insert(0,str(root/'reviews/20261222T202544Z'))
    from light import read,describe
    sys.path.insert(0,str(root/'src'))
    from wind_review import extract
    ref,y=read(light)
    x=np.c_[np.ones(11),describe(ref)[0]]
    features=[(x[:,:5],x[:,[0,1,2,3,4,5+i,9+i]]) for i in range(4)]
    d=((x[:,None]-x)**2).sum(2)
    ids=set(range(11))
    splits=[(a,p,tuple(sorted(ids-set(a+p)))) for a in combinations(range(11),3)
            for p in combinations(sorted(ids-set(a)),5)]
    if len(splits)!=9240:raise ValueError("light support")
    a=summarize('light',splits,y,d,features,1.,4)
    raw=extract(wind)
    order=sorted(raw,key=lambda i:hashlib.sha256(('wind42'+str(i)).encode()).digest())
    if len(order)!=100:raise ValueError("wind support")
    u=np.array(order);x=np.vander(u/100,3,increasing=True)
    y=np.array([raw[k] for k in order])[:,None]
    ix=tuple(range(100))
    b=summarize('wind',[(ix[:3],ix[3:80],ix[80:])],y,abs(u[:,None]-u),[(x[:,:2],x)],.01,12)
    df=pd.concat([a,b])
    if not np.isfinite(df.drop(columns=['device','policy']).values).all():raise ValueError("nonfinite")
    df.to_csv(out,mode='x',index=False,float_format='%.10g')

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
