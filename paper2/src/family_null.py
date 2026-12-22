"""Diagnostic family-label permutations conditional on fixed folds. No predictions stored."""
from v4_probe import *
def macro(a,b):
    t=np.bincount(6*a+b,minlength=36).reshape(6,6)
    return (2*np.diag(t)/(t.sum(0)+t.sum(1))).mean()
def run_null(gitdir):
    x,y,f,h=read(gitdir)
    fy=y[np.unique(f,return_index=True)[1]]
    assert np.array_equal(fy[f],y)
    rng=np.random.default_rng(42)
    nulls=[rng.permutation(fy) for _ in range(1000)]
    rows=[]
    for name,g in [('row',None),('connected',connected(f,h))]:
        cv=StratifiedKFold if g is None else StratifiedGroupKFold
        nn=np.full_like(f,-1)
        for tr,te in cv(n_splits=5,shuffle=True,random_state=42).split(x,y,g):
            nn[te]=nearest(x,f,tr,te)
        assert nn.min()>=0
        vals=np.array([macro(z[f],z[nn]) for z in nulls])
        rows.append(dict(scheme=name,same_family_rate=np.mean(nn==f),actual=macro(y,fy[nn]),shuffles=len(vals),mean=vals.mean(),low=np.quantile(vals,.025),high=np.quantile(vals,.975)))
    pd.DataFrame(rows).to_csv(OUT/'family_null.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):run_null(sys.argv[1])
