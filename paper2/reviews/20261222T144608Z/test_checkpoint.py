"""Run with pytest against the reviewed paper2 directory."""
import importlib.util
from pathlib import Path
import csv, json, sys
import numpy as np
import pandas as pd
import audit

def module(wp, name):
    path=audit.review(wp)/(name+'.py')
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def test_reconcile():
    audit.main()

def test_fault_fixture():
    assert audit.fault_tests()==5

def test_synthetic_paths():
    r=module('01','routing')
    assert r.pool('gene')>r.pool()
    assert r.pool('module',True)==r.pool('module')
    assert r.pool('disease_state')==r.pool()

def test_pairing_and_calibration():
    v=module('09','views')
    x,y,z,w,part,full=v.generate(919,'mismatch')
    assert (part!=np.arange(len(part))).sum()==50
    assert (full!=np.arange(len(full))).all()
    for m in ['CCA','PCA','shuffleCCA']:
        assert np.isfinite(v.evaluate((x,y,z,w,part,full),m)).all()

def test_design():
    p=module('10','policy')
    y=np.arange(13)%2==0
    p.invariants(p.actual,y,np.arange(13))
    assert len(p.orders)==1680
    b=pd.read_csv(audit.review('10')/'learning_curves.csv')
    a=pd.read_csv(audit.review('10')/'policy_comparison.csv')
    for name,sub in a.groupby('likelihood'):
        ref=sub[sub.policy=='random'].area.item()
        np.testing.assert_allclose(sub.area-ref,sub.difference,atol=2e-8)
        assert b[b.likelihood==name].groupby('policy').budget.nunique().eq(5).all()

def test_signed_calibration():
    c=pd.read_csv(audit.review('10')/'calibration.csv')
    np.testing.assert_allclose(c.brier-c.expected_brier,c.gap,atol=2e-8)
    assert len(c)==50

def test_protocol():
    spec=json.loads((audit.review('04')/'protocol.json').read_text())
    assert spec['version']==1
    assert all('WP%02d'%j in spec for j in range(5,12))
    s=json.loads((audit.review('06')/'selection.json').read_text())
    d=pd.read_csv(audit.review('06')/'simulation_grid.csv',keep_default_na=False)
    assert d.failed.sum()==0 and d.attempts.sum()==180
    for method,k in s.items():
        assert d[d.method==method].groupby('alt').shd.mean().idxmin()==k
