import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intervention_models import rewire,candidates,validate,REV
from independent_score import endpoints

def test_closed_revision():
    validate(REV)
    with pytest.raises(ValueError):validate(REV[:-1]+'0')

def test_degrees_and_self():
    a=np.ones((14,10))
    np.fill_diagonal(a,0)
    a[0,3]=a[1,4]=a[11,3]=a[12,1]=0
    b=rewire(a,10)
    assert np.array_equal(a.sum(1),b.sum(1))
    assert not b[:10].trace()
    a[3,3]=1
    with pytest.raises(ValueError):rewire(a,10)

def test_hidden_outcome(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng=np.random.default_rng(42)
    x=rng.integers(2,size=(18,6)).astype(float)
    y=rng.normal(size=(18,14))
    q=x[:4].copy()
    def fixture():
        return {(k,r):p for k,r,p in candidates(x,q,y) if k!='mlp' or r==32}
    a=fixture()
    np.save('test.npy',rng.normal(size=(4,14)))
    b=fixture()
    assert a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a)
    q[:]=0
    c=fixture()
    assert not np.array_equal(a['graph',1],c['graph',1])

def test_downstream():
    y=np.ones((2,11))
    m=y.astype(bool)
    m[:,0]=False
    y[:,0]=np.nan
    z=np.zeros_like(y)
    a=endpoints(y,z,m)
    assert np.all(a[:,:2]==1) and np.isnan(a[:,2:5]).all()
    m[0,1]=False
    with pytest.raises(ValueError):endpoints(y,z,m)
