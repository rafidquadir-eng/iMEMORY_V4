from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import rosetta_transfer as r

def test_isolation():
    g=np.random.default_rng(9)
    a=[g.normal(size=(30,n)) for n in (7,4,5,5)]
    a[2]=(a[2]>0).astype(float)
    t,e=np.arange(20),np.arange(20,30)
    before=r.losses(*a,t,e)
    assert np.allclose(before.structure,before.duplicate)
    for v in a:v[-1]=777
    after=r.losses(*a,t,e)
    np.testing.assert_allclose(before.iloc[:-1],after.iloc[:-1])
    assert before.shape==(10,9)

def test_plates():
    z=np.arange(50)//2
    c=[{1}]*50
    for t,e in r.splits(z,c,c,True):assert not len(t)
    for t,e in r.splits(z,c,c,False):
        assert len(t)==40 and len(e)==10 and not set(z[t])&set(z[e])
