import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import apparatus_design as a

def fixture():
    x=np.c_[np.ones(6),np.arange(-2,4)/4]
    return (x[:,:1],x),[0,2],np.array([.2,-.1])

def test_posterior():
    pair,ix,y=fixture()
    m,c,w=a.posterior(pair,ix,y,1.)
    ll=[]
    for i,x in enumerate(pair):
        t=x[ix]
        h=t@t.T+np.eye(2)
        ref=x@t.T@np.linalg.solve(h,y)
        assert np.max(abs(m[i]-ref))<1e-12
        ll.append(-.5*(np.log(np.linalg.det(h))+y@np.linalg.solve(h,y)))
    assert abs(np.log(w[0]/w[1])-ll[0]+ll[1])<1e-12

def test_gain():
    pair,ix,y=fixture()
    args=a.posterior(pair,ix,y,1.)
    val=a.utilities(pair,*args,1.)
    assert np.allclose(val,a.utilities(pair,*args,1.,64),atol=1e-10,rtol=0)
    assert np.all(val[0]>=-1e-12) and np.all(val[0]<=a.entropy(args[-1])+1e-12)
    assert np.all(val[1]>=0) and np.all(val[1]<=val[2].mean()+1e-12)
    p=[pair[1]]*2
    m,c,w=a.posterior(p,ix,y,1.)
    info,gain,marginal=a.utilities(p,m,c,w,1.)
    assert np.max(abs(info))<1e-12
    assert np.allclose(gain,((c[0]@p[0].T)**2).mean(1)/(1+marginal))

def test_no_hidden_outcomes():
    pair,ix,y=fixture()
    def policy(hidden):
        z=np.full(6,hidden,dtype=float)
        z[ix]=y
        return a.forecast([pair],ix,z[ix,None],1.,True)
    for x,y in zip(policy(100),policy(np.nan)):
        assert np.array_equal(x,y)
