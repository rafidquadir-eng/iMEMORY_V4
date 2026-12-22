import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pytest
from retrieval import scores,norm,orders
from response import models,graph

def test_rank():
    a=scores(np.ones((2,3)),np.array([1,2]),np.array([1,0,1]))
    np.testing.assert_allclose(a,[[5/6,1,1,1],[0,0,0,0]])
    with pytest.raises(AssertionError):orders(np.array([[np.nan]]))

def test_control():
    x=np.array([[0.,1],[0.,2],[0.,3],[100.,9]])
    v,m=norm(x,x[:3])
    x[-1]+=1e5
    u,n=norm(x,x[:3])
    assert np.array_equal(m,n) and m.tolist()==[False,True]
    np.testing.assert_array_equal(v[:-1],u[:-1])

def test_inductive():
    rng=np.random.default_rng(42)
    x=rng.integers(0,2,(14,6)).astype(float)
    y=rng.normal(size=(14,4))
    def fit():return models(x[:10],x[10:],y[:10])
    a=fit()
    y[10:]=np.nan
    x[11:]=10000
    b=fit()
    for k in a:np.testing.assert_allclose(a[k][0],b[k][0],atol=1e-10)
    assert not np.diag(graph(x[:10],x[10:])).any()
