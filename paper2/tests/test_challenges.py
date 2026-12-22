"""Synthetic release challenges plus aggregate independent checks."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
import pytest
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from independent import evaluate
from exploration import diffuse
from check_review_index import path_check

def validate(train,test,record):
    if any(set(a)&set(b) for a,b in zip(train,test,strict=True)):raise ValueError('group collision')
    if len(record['well'])!=len(set(record['well'])):raise ValueError('duplicate')
    if record['views']!=('x','y') or record['unit']!='mg' or set(record['features'])-{'pre'}:raise ValueError('schema')
    if hashlib.sha256(record['data']).digest()!=record['pin']:raise ValueError('digest')

def test_challenges(tmp_path):
    tr=[['a'],['b'],['c'],['d']]
    te=[['q'],['r'],['s'],['t']]
    rec=dict(well=[0,1],views=('x','y'),unit='mg',features=['pre'],data=b'ok',pin=hashlib.sha256(b'ok').digest())
    validate(tr,te,rec)
    for i in range(4):
        bad=te.copy()
        bad[i]=tr[i]
        with pytest.raises(ValueError):validate(tr,bad,rec)
    for k,v in dict(well=[0,0],views=('y','x'),unit='g',features=['post'],data=b'bad').items():
        with pytest.raises(ValueError):validate(tr,te,dict(rec,**{k:v}))
    f=tmp_path/'f'
    f.write_text('clean')
    (tmp_path/'bad').symlink_to(f)
    for name in ['bad','../f']:
        with pytest.raises(ValueError):path_check(tmp_path,name)
    p=tmp_path/'fake.npz'
    np.savez(p,val=['b'],test=['a'],gallery=['a'])
    with pytest.raises(ValueError):evaluate(p)

def test_diffusion():
    a=np.arange(40).reshape(4,10)
    g=np.eye(10)
    z=diffuse(a,g)
    a[2:]+=100
    np.testing.assert_array_equal(z[:2],diffuse(a,g)[:2])

def test_reconciliation():
    d=root/'reviews/20261222T230648Z'
    f=pd.read_csv(d/'paired_effects.csv')
    r=pd.read_csv(d/'ood_metrics.csv')
    for task,x in f.groupby('task'):
        a=x.set_index('method').sort_index()
        assert set(a.index)==set('ridge disabled message zero mean neighbor permuted pcr'.split())
        b=r[r.task==task].groupby('method').mse.mean()
        np.testing.assert_allclose(a.mse,b,atol=1e-10,rtol=0)
        np.testing.assert_allclose(a.minus_ridge,b-b['ridge'],atol=1e-10,rtol=0)
    v=pd.read_csv(d/'retrieval_primary.csv')
    n=pd.read_csv(d/'matched_nulls.csv').set_index('split')
    for k,t in v.groupby('split'):
        b=t.set_index('model')
        assert b.at['fusion','macro_AP']-b.at['structure','macro_AP']==pytest.approx(n.at[k,'delta'],abs=1e-9)
    for folder in ['20261222T230004Z','20261222T230648Z']:
        for name,h in json.loads((root/'reviews'/folder/'evidence.json').read_text())['modules'].items():
            assert hashlib.sha256(path_check(root,name).read_bytes()).hexdigest()==h
