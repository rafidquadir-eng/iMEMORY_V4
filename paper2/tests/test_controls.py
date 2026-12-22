from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pytest
from contracts import eligible,toy
from offline import trajectory,gates

def test_contract_extension():
    base=(0,'g/g',1,False)
    end=(168,'g/g',1,False)
    a=dict(donor='a',owner='a',specimen=1,feature_day=0,modalities={'A','B'},visits=[base,end])
    b=dict(a,donor='b',owner='b',specimen=2)
    assert eligible([a,b])
    assert not eligible([a,a])
    for changes in [dict(owner='a'),dict(specimen=1),dict(feature_day=None),dict(feature_day=np.nan),dict(feature_day=-np.inf),dict(feature_day=1),
                    dict(modalities={'A'}),dict(visits=[base]),dict(visits=[base,end,end])]:
        assert not eligible([a,dict(b,**changes)])
    for v in [(167,'g/g',1,False),(168,'mg/g',1,False),(168,'g/g',1,True),(168,'g/g',1,None),
              (168,'g/g',None,False),(168,'g/g',np.nan,False)]:
        assert not eligible([a,dict(b,visits=[base,v])])

def test_route():
    rng=np.random.default_rng(42)
    a=rng.normal(size=(5,8))
    order=np.arange(8)
    f=toy(a,order,0)
    assert f==toy(a,order,1)
    assert toy(a,rng.permutation(order),0)==pytest.approx(f)
    for j,delta in enumerate([.5,.5,.5,.75,1.]):
        b=a.copy()
        b[j]+=1
        assert toy(b,order,0)-f==pytest.approx(delta)
    a[0,0]=np.nan
    with pytest.raises(ValueError):toy(a,order,0)

def test_no_lookahead():
    rng=np.random.default_rng(42)
    x,y,h=rng.normal(size=(11,5)),rng.normal(size=(11,4)),rng.uniform(size=(11,4))
    order=np.arange(11)
    for method in ['random','variance','energy','diversity','disagreement']:
        run=lambda z:trajectory(x,z,h,order,method,1)[1]
        a=run(y)
        for i in range(4):
            b=y.copy()
            b[list(set(range(3,11))-set(a[:i]))]+=1e4
            assert run(b)[:i+1]==a[:i+1]
    b=y.copy()
    b[0]+=100
    for i,j in zip(gates(x,y,h),gates(x,b,h)):np.testing.assert_array_equal(i[0],j[0])
    with pytest.raises(AssertionError):trajectory(x,y,h,np.zeros(11,int),'random',1)
