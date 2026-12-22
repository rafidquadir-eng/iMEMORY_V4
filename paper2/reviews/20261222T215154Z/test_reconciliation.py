"""Review-branch regression checks for the compiled outcome ledger."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[2]
rev=root/'reviews'
def read(k,n):return pd.read_csv(rev/k/(n+'.csv'),keep_default_na=False,na_values=['NA'])
def test_policy():
    p=read('20261222T202306Z','policy_comparison')
    for name,t in p.groupby('likelihood'):
        g=t.set_index('policy')
        np.testing.assert_allclose(g.exact_area-g.loc['random','exact_area'],g.exact_minus_random,atol=1e-9)
        assert -.005<g.loc['information','exact_minus_random']<0
    h=read('20261222T151502Z','supplement/policy_exact')
    assert (h[h.method=='information'].vs_random<0).all()

def test_calibration():
    g=read('20261222T202306Z','calibration').set_index(['method','case'])
    for r in read('20261222T202306Z','contrasts').itertuples():
        gap=g.loc[r.method,r.left][r.metric]-g.loc[r.method,r.right][r.metric]
        np.testing.assert_allclose(gap,r.difference,atol=1e-10)
    f=read('20261222T202306Z','fit_status')
    assert f.attempts.sum()==2520 and f.failed.sum()==0

def test_eligibility():
    m=read('20261222T202835Z','ln_eligibility')
    s=read('20261222T202835Z','exposure').set_index('test')
    assert len(m)==4 and m.export_alias_hit.sum()==2
    assert (m.export_alias_hit.values==s.loc[m.accession,'count'].values).all()
    for status in m.verdict:assert status in ('exclude','conditional triangulation')

def test_folds():
    m=read('20261222T202835Z','ablation_metrics').set_index('model')
    v=read('20261222T202544Z','view_metrics')
    r=v[(v.direction=='gene_lipid')&(v.pairs=='true')].set_index('model')
    np.testing.assert_allclose(m.loc[['raw','pca'],'mse'],r.loc[['ridge','pcr'],'mse'])
    np.testing.assert_allclose(m.mse-m.loc['raw','mse'],m.minus_raw,atol=1e-7)
    assert m.loc['mlp','warnings']==5

def test_support():
    s=read('20261222T203615Z','angle_support')
    assert s.levels.tolist()==[39,39] and not s.nominal_upper_present.any()
    c=read('20261222T203615Z','colors')
    assert len(c)==39
    for _,t in c.groupby('window'):
        z=t.set_index('method')
        np.testing.assert_allclose(z.mse-z.loc['ridge','mse'],z.difference,atol=1e-8)
        assert z.loc['gated','difference']==0

def test_primary_independently():
    s=read('20261222T202544Z','ablation').set_index(['method','retained_under_primary'])
    a=s.loc['ridge',1];b=s.loc['intersection0.05',1]
    assert a.mse==b.mse and a.cells==b.cells==12
    diff=(s.loc['intersection0.05',0].mse-s.loc['ridge',0].mse)*32/44
    np.testing.assert_allclose(diff,.03206655669,atol=1e-10)
