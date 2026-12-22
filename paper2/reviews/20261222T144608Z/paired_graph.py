"""Recover paired CPDAG uncertainty absent from the marginal summary."""
import random
import csv
import sys
import causaldag as cd
import numpy as np
from audit import review
import pandas as pd

def exact(s,shortcut):
    x=np.random.default_rng(s).normal(size=(500,4))
    for j in range(1,4):
        x[:,j]+=.7*x[:,j-1]
        if j==2 and shortcut: x[:,j]-=.49*x[:,0]
    random.seed(s)
    np.random.seed(s)
    ci=cd.MemoizedCI_Tester(cd.partial_correlation_test,
                            cd.partial_correlation_suffstat(x-x.mean(0)),alpha=.01)
    graph=cd.gsp(set(range(4)),ci,nruns=3,depth=4).cpdag()
    target={(0,1),(1,2),(2,3)}
    if shortcut: target.add((0,2))
    return int(not graph.arcs and {tuple(sorted(e)) for e in graph.edges}==target)

if __name__=='__main__':
    x=np.array([[exact(s,b) for b in (False,True)] for s in range(6200,6230)])
    prior=pd.read_csv(review('06')/'graph_recovery.csv').set_index('case')
    np.testing.assert_allclose(x.mean(0),prior.loc[['chain','cancel'],'exact_cpdag'])
    rows=[('exact CPDAG chain minus cancellation',x[:,0]-x[:,1])]
    # When one side is constant, the paired change is invariant to ordering.
    d=pd.read_csv(review('06')/'null_calibration.csv',keep_default_na=False).query('chosen==1').set_index('case')
    assert d.loc['delete','tp']==30 and d.loc['null','extra']==0 and d.valid.eq(30).all()
    for label,hits in [('deletion hits clean minus latent',30-d.loc['latent_delete','tp']),
                       ('false alarm noise minus unchanged',round(30*d.loc['noise','any_fp']))]:
        rows.append((label,np.arange(30)<hits))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['contrast','seeds','difference','mcse'])
    for name,v in rows: w.writerow([name,len(v),v.mean(),v.std(ddof=1)/np.sqrt(len(v))])
