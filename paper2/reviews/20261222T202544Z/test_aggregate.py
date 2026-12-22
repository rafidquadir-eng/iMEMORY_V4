"""Independent checks of public aggregates, no external inputs."""
import pandas as pd
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def load(f):return pd.read_csv(root/(f+'.csv'))

def test_pairs():
    score=load('view_metrics').set_index(['direction','model','pairs'])
    for r in load('batch_controls').itertuples():
        a=score.loc[r.direction,r.model,'true']
        b=score.loc[r.direction,r.model,r.control]
        np.testing.assert_allclose([a.mse-b.mse,(a.mse-b.mse)/a.ref],[r.true_minus_control,r.relative],atol=1e-7)
        assert r.min<=r.true_minus_control<=r.max
    np.testing.assert_allclose(1-score.mse/score.ref,score.r2,atol=1e-7)

def test_error_decomposition():
    v=load('ood_metrics').set_index('method')
    a=load('ablation')
    b=(a.cells*a.mse).groupby(a.method).sum()/44
    np.testing.assert_allclose(b,v.loc[b.index,'mse'],atol=1e-8)
    d=load('paired_effects').set_index('method')
    np.testing.assert_allclose(v.mse-v.loc['ridge','mse'],d.loc[v.index,'minus_ridge'],atol=1e-8)
    assert d.loc['intersection0.05','wins']+d.loc['intersection0.05','losses']==8

def test_path_counts():
    m=load('reachability')
    assert len(m)==44 and (m.forward+m.reverse+m.unresolved<=1).all()
    h=load('heldout_scores').set_index('gate')
    assert (m.path_fraction<1).sum()==h.loc['intersection','suppressed']
    assert (m.path_fraction==0).sum()==h.loc['union','suppressed']
    s=load('orientation_evidence')
    assert len(s)==132 and s.path_fraction.isin([0,1]).all()
