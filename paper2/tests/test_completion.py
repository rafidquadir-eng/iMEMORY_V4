from pathlib import Path
import sys,itertools
import pytest,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from verify_completion import validate
from chemical_overlap import chance
from library_audit import sparse,losses
from offline_extension import subsets
from check_review_index import verify_index

def test_inventory_guards():
    d=dict(current=['a'],matched=['h'],raw=['a','h'])
    validate(d,d,['a'])
    for v in [[],['a','a']]:
        with pytest.raises(ValueError):validate(d,dict(d,current=v),['a'])
    with pytest.raises(ValueError):verify_index(Path(__file__).resolve().parents[1],'reviews/20261222T144608Z/INDEX.csv')

def test_uniform_ranking():
    for n in range(1,8):
        assert np.isnan(chance(n,0))
        for r in range(1,n+1):
            expected=np.mean([np.mean(np.arange(1,r+1)/np.array(s)) for s in itertools.combinations(range(1,n+1),r)])
            assert chance(n,r)==pytest.approx(expected)
    with pytest.raises(ValueError):chance(2,3)

def test_cross_arm():
    a=np.arange(9.).reshape(3,3,1).transpose(1,0,2)
    assert losses(a)[1,0,0]==36 and losses(a)[2,0,0]==20.25
    a[1:,0]+=20
    a[0,1:]+=30
    assert losses(a)[1,0,0]==36

def test_counts():
    for v,k in [([1,2],[0,0]),([1.5,2],[0,1])]:
        with pytest.raises(ValueError):sparse(np.array(v),np.array(k),np.array([0,2]),(1,2))
    assert sparse(np.array([1,2]),np.array([1,0]),np.array([0,2]),(1,2)).sum()==3

def test_actions():
    assert len(subsets((1,),(2,3,4),2))==3
    for pool in [(1,2),(2,2)]:
        with pytest.raises(ValueError):subsets((1,),pool,1)
