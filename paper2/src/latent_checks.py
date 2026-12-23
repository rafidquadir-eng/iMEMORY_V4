"""Synthetic challenges to assumptions, not an unknown-mixing estimator."""
import csv
from pathlib import Path
import numpy as np

I=np.eye(3)
def sem(edge=0.):
    return np.array([[0.,.8,edge],[0.,0.,.5],[0.,0.,0.]])

def closure(b):
    g=b!=0
    if (g&np.tril(np.ones_like(g))).any():raise ValueError('expected topological order')
    return g|(g@g)

def mincorr(edge):
    # Example 5. Marginal and partial correlations for the complete DAG.
    h=np.linalg.inv(I-sem(edge))
    cov=h.T@h
    def least(m):
        sd=np.sqrt(np.diag(m))
        return abs((m/np.outer(sd,sd))[np.triu_indices(3,1)]).min()
    return min(least(cov),least(np.linalg.inv(cov)))

def audit():
    b=sem()
    h=np.linalg.inv(I-b)
    z=closure(b)
    alt=sem(.2)
    p=I[:,[2,0,1]]
    mix=np.array([[1.,0.],[0.,1.],[0.,1.]])
    # Rows are known soft intervention offsets. Compare exact population shifts.
    def detected(v):return (abs(v)>1e-8)&~np.eye(3,dtype=bool)
    perm=p.T@h@p
    # Section 4. Two equally weighted synthetic candidate models.
    # A noiseless downstream shift can resolve a direct link without changing reachability.
    he=np.linalg.inv(I-alt)
    effect_gap=(he-h)[:,2]
    missing=detected(h)[1:]
    multi=I.copy()
    multi[0,1]=1
    return dict(chain_edges=int((b!=0).sum()),shortcut_edges=int((alt!=0).sum()),
        closure_pairs=int(z.sum()),closure_difference=int((z!=closure(alt)).sum()),
        permutation_raw_mismatch=int((detected(perm)!=z).sum()),
        permutation_aligned_mismatch=int((detected(p@perm@p.T)!=z).sum()),
        missing_root_unobserved_pairs=int(z.sum()-missing.sum()),
        queries_separating_edge=int(np.count_nonzero(abs(effect_gap)>1e-8)),
        queries_separating_reachability=int(np.count_nonzero(np.any(closure(alt)!=z,axis=1))),
        root_output_prior_variance=effect_gap[0]**2/4,
        multitarget_environments=int(((multi!=0).sum(1)>1).sum()),
        polynomial_linear_rank=int(np.linalg.matrix_rank(p)),
        coarse_rank=int(np.linalg.matrix_rank(mix)),
        coarse_collision_norm=np.linalg.norm(np.array([0.,1.,-1.])@mix),
        soft_child_shift=h[0,1],adjusted_child_shift=h[0,1]-.8*h[0,0],
        marginal_or_partial_min=mincorr(.2),cancel_min=mincorr(-.4),
        near_cancel_min=mincorr(-.399),lambda_threshold=.01)

def forecast(x):
    # Known chain. Fit each coefficient on observational data only.
    z=x-x.mean(0)
    fit=np.zeros_like(I)
    for j in (1,2):
        u=z[:,j-1]
        fit[j-1,j]=u@z[:,j]/(u@u)
    return np.linalg.inv(I-fit)[0,1:]

def score(seed,confounded):
    rng=np.random.default_rng(seed)
    def noise():
        e=rng.normal(size=(2048,3))
        if confounded:e[:,:2]+=rng.normal(size=(len(e),1))
        return e
    h=np.linalg.inv(I-sem())
    pred=forecast(noise()@h)
    # Independent new control and intervention samples. Score descendants only.
    obs=((noise()+I[0])@h-noise()@h).mean(0)[1:]
    return np.mean((pred-obs)**2),np.mean(obs**2)

def summary():
    out=audit()
    for name,c in [('independent',False),('shared_noise',True)]:
        a=np.array([score(s,c) for s in range(680,685)])
        for j,k in enumerate(['oracle_graph','zero_shift']):
            out[name+'_'+k+'_mse']=a[:,j].mean()
    return out

if __name__=='__main__':
    import sys
    with Path(sys.argv[1]).open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['check','value'])
        w.writerows(summary().items())
