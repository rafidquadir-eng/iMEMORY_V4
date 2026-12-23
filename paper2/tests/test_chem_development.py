import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from chem_development import fit,ap,support,models,cosine

def test_unknown_replacement():
    rng=np.random.default_rng(42)
    z=rng.normal(size=(32,8))
    f=models(cosine(z)[:,:26],cosine(z[:,::-1])[:,:26],z[:,0],26)
    y=np.r_[np.ones(10),np.zeros(10),np.full(6,np.nan),[1,1,0,0,1,np.nan]]
    ok=np.isfinite(y)
    old=fit(f,y,ok,26)
    y[~ok]=999
    y[26:]=-1
    other=fit(f,y,ok,26)
    for k in old:np.testing.assert_array_equal(old[k],other[k])

def test_query_replacement():
    rng=np.random.default_rng(7)
    x=rng.normal(size=(32,6));y=rng.normal(size=(32,9))
    def run():return models(cosine(x)[:,:24],cosine(y)[:,:24],x[:,0],24)
    f=run()
    x[24:]*=-2;y[24:]*=-5
    g=run()
    for k in f:np.testing.assert_array_equal(f[k][:24],g[k][:24])

def test_floor_and_ties():
    q=np.r_[np.ones(10),np.zeros(10),1,0]
    assert support(q[:,None],20)[0]
    assert not support(q[:,None],19)[0]
    assert not support(q[:,None],21)[0]
    assert ap(q,np.ones_like(q))==.5
    assert ap(q,q)==1
    q[0]=np.nan
    assert not support(q[:,None],20)[0]

if __name__=='__main__':
    test_floor_and_ties()
    test_query_replacement()
    test_unknown_replacement()


def test_weighted_ties():
    from chem_uncertainty import weighted
    v=np.array([0,1,0,1])
    p=np.array([.25,.25,.5,.75])
    r=np.array([[2,4,0,1],[0,1,1,0]])
    for k,val in zip(r,weighted(v,p,r)):
        assert abs(ap(np.repeat(v,k),np.repeat(p,k))-val)<1e-12
