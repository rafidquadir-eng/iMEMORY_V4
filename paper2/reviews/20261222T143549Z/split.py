"""Post hoc frozen probe diagnostics. Emit only aggregate tables."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from v4_probe import (read, connected, nearest, SEEDS, StratifiedKFold,
    StratifiedGroupKFold, make_pipeline, StandardScaler, RidgeClassifier)


def cm(y, p, w=None):
    return np.bincount(6*y+p, weights=w, minlength=36).reshape(6, 6)


def macro(t):
    return (2*np.diag(t)/(t.sum(0)+t.sum(1))).mean()


def fmt(v):
    return '|'.join(f'{a:.8g}' for a in v)


def main(git, out):
    out.mkdir(mode=0o700)
    def save(name, cols, rows):
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/(name+'.csv'),index=False,float_format='%.9g')

    z = connected(np.array([0,1,1,2]), [0,0,1,2])
    assert z[0] == z[2] != z[3]
    q = np.array([[1.,2.**-28],[1.,0.],[1.,0.],[1.,0.]])
    assert nearest(q,np.arange(4),np.arange(3),np.array([3])).item() == 1
    assert macro(np.eye(6)) == 1
    x,y,f,h = read(git)
    n = len(y)
    groups = connected(f,h)
    _,g = np.unique(groups,return_inverse=True)
    size = np.bincount(f)
    fy = y[np.unique(f,return_index=True)[1]]
    assert np.array_equal(fy[f],y)
    k = int(g.max()+1)
    assert k == 798
    rng = np.random.default_rng
    rs = rng(5050)
    draws = np.array([np.bincount(rs.integers(k,size=k),minlength=k)
                      for _ in range(2000)],dtype=float)
    def counts(a,mask=slice(None)):
        return np.bincount((6*g+a)[mask],minlength=6*k).reshape(k,6)
    support = draws @ counts(y)
    valid = (support>0).all(1)
    distinct = (draws>0).sum(1)
    draws,support = draws[valid],support[valid]
    assert len(draws)
    metrics,nulls,checks,ci,boot,point = [],[],[],[],{},{}
    base = pd.read_csv('results/paper2/probe/scores.csv').set_index(['seed','scheme','model'])
    for seed in SEEDS:
        u = rng(10000+seed).random(n)
        for design,split in [('row',None),('family',f),('connected',groups)]:
            cv = StratifiedKFold if split is None else StratifiedGroupKFold
            names = ['majority','prior','shortcut','ridge','nearest']
            pred = {m:np.full(n,-1,int) for m in names}
            hits = np.zeros(n,int)
            nn = np.full(n,-1,int)
            for j,(tr,te) in enumerate(cv(5,shuffle=True,random_state=seed).split(x,y,split)):
                hits[te] += 1
                seen = np.isin(f[te],f[tr]).sum()
                exact = np.isin(h[te],h[tr]).sum()
                assert split is None or not (seen or np.intersect1d(split[tr],split[te]).size)
                assert design!='connected' or not exact
                levels = np.bincount(y[tr],minlength=6)
                mode = levels.argmax()
                pred['majority'][te] = mode
                pred['prior'][te] = np.searchsorted(levels.cumsum()/len(tr),u[te],side='right')
                lookup = np.full(len(size),mode)
                lookup[f[tr]] = y[tr]
                pred['shortcut'][te] = lookup[f[te]]
                ridge = make_pipeline(StandardScaler(),RidgeClassifier(alpha=1.,solver='cholesky'))
                pred['ridge'][te] = ridge.fit(x[tr],y[tr]).predict(x[te])
                nn[te] = nearest(x,f,tr,te)
                pred['nearest'][te] = fy[nn[te]]
                checks.append([seed,design,j,seen,exact,np.bincount(f[te]).max()/len(te),len(te)])
                save('leakage_checks','seed split fold family_seen exact_seen max_test_family_share coverage',checks)
            assert (hits==1).all() and (nn>=0).all()
            for m,p in pred.items():
                assert (p>=0).all() and (p<6).all()
                for weight,w in [('row',None),('family',1/size[f])]:
                    t = cm(y,p,w)
                    rec = np.diag(t)/t.sum(1)
                    metrics.append([seed,design,m,weight,macro(t),rec.mean(),fmt(t.sum(1)),
                                    fmt(rec),fmt(t.ravel()) if w is not None else ''])
                key = seed,design,m
                point[key] = macro(cm(y,p))
                if key in base.index:
                    assert abs(point[key]-base.loc[key,'macro_f1']) < 1e-10
                tp = draws @ counts(y,y==p)
                scores = (2*tp/(support+draws@counts(p))).mean(1)
                boot[design,m] = boot.get((design,m),0)+np.r_[point[key],scores]/len(SEEDS)
            save('split_metrics','seed split model weights macro_f1 balanced_accuracy support recall weighted_confusion_true_by_pred',metrics)
            if seed==42 and design!='family':
                for kind,bins,rs in [('original',np.zeros_like(size),rng(42)),
                                      ('stratified',np.floor(np.log2(size)),rng(505))]:
                    strata = [np.flatnonzero(bins==j) for j in np.unique(bins)]
                    movable = sum(len(a) for a in strata if len(np.unique(fy[a]))>1)
                    vals,delta,change = [],[],[]
                    for _ in range(1000):
                        perm = fy.copy()
                        for a in strata:
                            perm[a] = rs.permutation(fy[a])
                        vals.append(macro(cm(perm[f],perm[nn])))
                        delta.append(np.bincount(perm[f],minlength=6)-np.bincount(y))
                        change.append((perm!=fy).mean())
                    nulls.append([design,kind,len(strata),sum(len(a)==1 for a in strata),
                        movable/len(fy),np.mean(change),fmt(np.mean(delta,axis=0)),
                        fmt(np.max(np.abs(delta),axis=0)),(nn==f).mean(),
                        macro(cm(y,fy[nn])),np.mean(vals),*np.quantile(vals,[.025,.975])])
    for design in ['family','connected']:
        down = {m:boot['row',m]-boot[design,m] for m in names}
        for model,v in down.items():
            for kind in (['drop'] if model=='majority' else ['drop','excess']):
                d = v if kind=='drop' else v-down['majority']
                def diff(s,m):
                    return point[s,'row',m]-point[s,design,m]
                ci.append([design,model,kind,d[0],*np.quantile(d[1:],[.025,.975]),
                           k,distinct[valid].mean(),int((~valid).sum()),
                           *(diff(s,model)-(diff(s,'majority') if kind=='excess' else 0) for s in SEEDS)])
    save('paired_uncertainty','split model contrast estimate low high components mean_distinct invalid seed42 seed43 seed44',ci)
    save('label_controls','split null bins singletons movable changed mean_class_delta max_abs_class_delta same_family actual mean low high',nulls)
    diagnostics = []
    for name,a in [('signed_zero',x.copy()),('rounded_6',np.round(x,6))]:
        a[a==0]=0
        diagnostics.append([name,len({v.tobytes() for v in a})])
    save('equality','sensitivity distinct',diagnostics)


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
