"""Synthetic fixtures only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pytest
import paired_transfer as p

def test_indirect_linkage():
    g=p.blocks([{1},{2,3},{1,2},{4},{5},{4}])
    assert g.tolist()==[0,0,0,1,2,1]
    k=p.permute(g,682)
    assert np.array_equal(k==np.arange(6),[0,0,0,0,1,0])
    assert np.array_equal(g[k],g)
    with pytest.raises(ValueError):p.blocks([{1},set()])

def test_principal_components():
    rng=np.random.default_rng(15)
    a=rng.normal(size=(60,28))
    a-=a.mean(0)
    u,v=p.compress(a)
    assert np.max(abs((a@u).T@(a@u)/60-np.eye(12)))<1e-10
    _,q=np.linalg.eigh(a.T@a)
    assert np.max(abs(u@v-q[:,-12:]@q[:,-12:].T))<1e-10
    with pytest.raises(ValueError):p.compress(a*0)

def test_prediction_boundary():
    rng=np.random.default_rng(610)
    x=rng.normal(size=(50,16))
    y=rng.normal(size=(50,24))
    q=rng.normal(size=(8,16))
    def score():
        return [(k,z[0].copy()) for k,z in p.transfer(x,y,q,np.arange(50)%5) if k!='qc']
    first=score()
    q[1:]=rng.normal(size=(7,16))*99
    second=score()
    assert len(first)==22
    for (k,v),(j,w) in zip(first,second,strict=True):
        assert j==k and np.isfinite(v).all() and np.max(abs(v-w))<1e-9
        if k=='private':assert (v==0).all()
