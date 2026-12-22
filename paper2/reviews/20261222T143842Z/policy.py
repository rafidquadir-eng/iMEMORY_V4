"""Closed-loop Bernoulli simulations. No real candidates or recommendations."""
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd

pool=tuple(range(8))
sealed=np.arange(9,13)
orders=np.array(list(permutations(pool,4)))
methods=['random','coverage','variance','weighted','information']
ids=np.arange(13)
match=(ids[:,None]%4==np.arange(4))
actual=.2+.6*(1-.1*(ids[:,None]%3))*match
assert set(pool).isdisjoint(sealed) and 8 not in set(pool)|set(sealed)


def entropy(x):
    return -(x*np.log2(x.clip(min=1e-30))).sum(axis=-1)


def update(w,probability,value):
    z=w*(probability if value else 1-probability)
    return z/z.sum()


def priority(method,w,p,selected,order,power=1):
    mu=p@w
    var=((p-mu[:,None])**2)@w
    if method=='variance': return var
    if method=='weighted': return var*(1+power*mu)
    if method=='coverage':
        return np.abs(ids[:,None]%4-np.array(selected)[None,:]%4).min(axis=1)
    if method=='random': return -order
    assert method=='information'
    yes=w*p/mu[:,None]
    no=w*(1-p)/(1-mu)[:,None]
    return entropy(w)-mu*entropy(yes)-(1-mu)*entropy(no)


def pick(method,w,p,selected,order,candidates):
    s=priority(method,w,p,selected,order)
    return min((i for i in candidates if i not in selected),key=lambda i:(-round(float(s[i]),14),i))


def play(method,p,y,order,candidates=pool):
    w=np.full(4,.25)
    selected=[8]
    pred=[]
    for t in range(5):
        i=selected[-1]
        w=update(w,p[i],y[i])
        pred.append(p[sealed]@w)
        if t<4: selected.append(pick(method,w,p,selected,order,candidates))
    assert len(set(selected))==5
    return np.array(pred),selected[1:]


def oracle(p,y):
    # Offline lower bound among all feasible ordered sequences, same updater.
    likelihood=np.where(y[:,None],p,1-p)
    weights=np.broadcast_to(likelihood[8],(len(orders),4)).copy()
    loss=np.zeros(len(orders))
    for t in range(5):
        if t: weights*=likelihood[orders[:,t-1]]
        weights/=weights.sum(1,keepdims=True)
        errors=weights@p[sealed].T-y[sealed]
        loss+=np.mean(errors**2,axis=1)*(.125 if t in (0,4) else .25)
    return loss.min()


def invariants(p,y,order):
    for w,prob in [(np.eye(4)[1],p),(np.ones(4)/4,np.full_like(p,.5))]:
        for m in ['information','variance','weighted']:
            assert np.max(np.abs(priority(m,w,prob,[8],order)))<1e-12
    w=np.ones(4)/4
    np.testing.assert_allclose(priority('variance',w,p,[8],order),priority('weighted',w,p,[8],order,0))
    for method in methods:
        pred,plan=play(method,p,y,order)
        assert plan==play(method,p,y,order,pool[::-1])[1]
        other=y.copy()
        other[sealed]=~other[sealed]
        assert plan==play(method,p,other,order)[1]
        other[:8]=~other[:8]
        assert plan[0]==play(method,p,other,order)[1][0]


def run(phase):
    seeds={'dev':[10199],'eval':range(10200,10300)}[phase]
    curves=[]
    areas=[]
    for seed in seeds:
        r=np.random.default_rng(seed)
        truth=r.integers(4)
        y=r.random(13)<actual[:,truth]
        order=r.permutation(13)
        for name,p in [('matched',actual),('misspecified',.1+.8*match)]:
            if seed==seeds[0]: invariants(p,y,order)
            points={}
            for method in methods:
                pred,_=play(method,p,y,order)
                error=pred-y[sealed]
                loss=(error**2).mean(1)
                for t in range(5):
                    curves.append([seed,name,method,t,loss[t],error[t].mean(),
                                   (pred[t]*(1-pred[t])).mean()])
                points[method]=np.trapezoid(loss,dx=.25)
            best=oracle(p,y)
            for method,auc in points.items():
                assert auc>=best-1e-12
                areas.append([seed,name,method,auc,auc-points['random'],best,auc-best])
    c=pd.DataFrame(curves,columns='seed likelihood policy budget brier bias expected_brier'.split())
    a=pd.DataFrame(areas,columns='seed likelihood policy area difference oracle regret'.split())
    def save(f,n):
        f.to_csv(Path(n+'.csv'),index=False,float_format='%.8g')
    g=c.groupby(['likelihood','policy','budget'])
    save(g.brier.agg(['size','mean','sem']).reset_index(),'learning_curves')
    z=g[['brier','bias','expected_brier']].mean().reset_index()
    z['gap']=z.brier-z.expected_brier
    save(z,'calibration')
    g=a.groupby(['likelihood','policy'])
    out=g[['area','difference','oracle','regret']].mean()
    out['paired_mcse']=g.difference.sem()
    out['sd']=g.area.std()
    out['seeds']=g.size()
    save(out.reset_index(),'policy_comparison')


if __name__=='__main__':
    run(sys.argv[1])
