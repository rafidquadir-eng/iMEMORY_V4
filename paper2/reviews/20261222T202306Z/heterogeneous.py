"""Heterogeneous observation channels on a four-root path."""
import sys
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
base=Path(sys.argv[1]).resolve()/'reviews'
sys.path[:0]=[str(base/'20261222T151502Z/checks'),str(base/'20261222T143842Z')]
import policy_exact as ex
import policy as sim
assert sys.argv[2] in ('dev','eval')
pilot=sys.argv[2]=='dev'
pairs=np.array([[.01,.50],[.25,.80],[.46,.99],[.20,.72],[.09,.47],[.35,.75],[.10,.51],[.57,.95],[.5,.5]]+[[.2,.8]]*4)
truth=np.where(sim.match,pairs[:,1,None],pairs[:,0,None])
wrong=truth.copy()
wrong[:8]=.1+.8*sim.match[:8]
models={'matched':truth,'misspecified':wrong}
methods=sim.methods
first=[sim.pick(m,np.full(4,.25),truth,[8],np.arange(13),sim.pool) for m in methods[-3:]]
assert len(set(first))>=2
print('distinct initial adaptive actions',len(set(first)))
rows=[];curves=[];agreements=[]
for seed in ([41000] if pilot else range(41100,42100)):
    r=np.random.default_rng(seed)
    y=r.random(13)<truth[:,r.integers(4)]
    order=r.permutation(13)
    for name,p in models.items():
        if seed in (41000,41100):sim.invariants(p,y,order)
        actions={};areas={}
        for m in methods:
            pred,actions[m]=sim.play(m,p,y,order)
            err=pred-y[sim.sealed]
            brier=(err**2).mean(1)
            areas[m]=np.trapezoid(brier,dx=.25)
            rows.append((name,m,areas[m],areas[m]-areas['random']))
            for t,b in enumerate(brier):curves.append((name,m,t,b,b-(pred[t]*(1-pred[t])).mean()))
        for a,b in combinations(methods,2):
            same=np.equal(actions[a],actions[b])
            agreements.append((name,a,b,same.mean(),same.all()))
if pilot:sys.exit()
ex.TRUE=truth
ex.acquire=lambda p,w,h,rule: sim.pick(rule,w,p,h,np.arange(13),sim.pool)
summary=[]
for name,p in models.items():
    exact={}
    for m in methods:
        exact[m]=np.trapezoid(ex.risk_curve(p,m)[0],dx=.25)
        x=np.array([row[2:] for row in rows if row[:2]==(name,m)])
        assert x.shape==(1000,2) and np.isfinite(x).all()
        summary.append((name,m,len(x),exact[m],exact[m]-exact['random'],*x.mean(0),x[:,1].std(ddof=1)/np.sqrt(len(x))))
def write(frame,file):frame.to_csv(file+'.csv',index=False,float_format='%.10g')
write(pd.DataFrame(summary,columns='likelihood policy seeds exact_area exact_minus_random area minus_random paired_mcse'.split()),'policy_comparison')
g=pd.DataFrame(curves,columns='likelihood policy budget brier gap'.split()).groupby(['likelihood','policy','budget'])
write(g.agg(loss=('brier','mean'),mcse=('brier','sem'),calibration_gap=('gap','mean')).reset_index(),'cost_curve')
a=pd.DataFrame(agreements,columns='likelihood a b step_agree full_agree'.split())
write(a.groupby(['likelihood','a','b']).mean().reset_index(),'agreement')
