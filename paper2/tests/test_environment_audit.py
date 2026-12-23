import sys
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import environment_audit as a

def test_split_failures():
    b=a.generate(False,42)
    for bad in [{**b,0:b[1],1:b[0]},{**b,2:b[0]},{**b,1:b[1][:,:2]},
                {**b,-1:b[-1][:,::-1]},{**b,1:b[-1]}]:
        with pytest.raises(ValueError): a.fit(bad,[0,1],False,'igsp')
    for order in [[0,0],[-1],[3]]:
        with pytest.raises(ValueError): a.fit(b,order,False,'ut')
    with pytest.raises(ValueError): a.exact(np.ones(10)*.5,np.ones(10),[])
    with pytest.raises(ValueError): a.exact(np.zeros(10),np.ones(10),[np.zeros(10)])

def test_conditioning_and_cache():
    for binary in [False,True]:
        b=a.generate(binary,42)
        c,i=a.testers(b[-1],[b[0],b[1]],binary)
        assert not c.is_ci(0,2) and c.is_ci(0,2,{1})
        assert not i.is_invariant(1,0) and i.is_invariant(1,0,{0})
        assert not i.is_invariant(1,1,{0}) and i.is_invariant(1,0,{0})
        assert len(c.ci_dict)==2 and len(i.invariance_dict)==3

def test_gaussian_start():
    x=a.generate(False,42)[-1]
    direct=a.testers(x,[],False,True)[0]
    native=a.testers(x,[],False)[0]
    p=a.cd.partial_correlation_test(direct.suffstat,0,2,{1},alpha=.01)['p_value']
    assert p/2<.01<p
    assert (0,2) in a.cd.permutation2dag([0,1,2],native).arcs
    assert (0,2) not in a.cd.permutation2dag([0,1,2],direct).arcs

def test_orientation():
    truth={(0,1),(1,2)}
    assert a.extensions(truth,[])==(3,set())
    assert a.extensions(truth,[{0}])==(1,truth)
    for binary in [True,False]:
        b=a.generate(binary,42)
        args=dict(discrete=binary,direct=not binary)
        assert a.fit(b,[],method='gsp',**args)[1][:2]==[3,0]
        for algorithm in ['igsp','ut']:
            z=a.fit(b,[0,1,2],method=algorithm,**args)
            assert z==a.fit(b,[2,1,0],method=algorithm,**args)
            assert z[0][0]==truth and z[1][:4]==[1,2,0,0]
            if algorithm=='ut': assert z[1][-1]==3
