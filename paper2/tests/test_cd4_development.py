import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from cd4_development import design,edges,shuffle,primal,matched,loss,close

def test_direct_mask():
    rng=np.random.default_rng(42)
    y=rng.normal(size=(12,6))
    z=rng.normal(size=(20,7))
    keep=np.arange(12)[:,None]==np.arange(6)[None,:]
    for r in (1.,100.):
        base,masked=primal(z,y,r,keep)
        for k in range(6):
            take=np.arange(len(y))!=k
            a=z[:12][take]
            m=a.mean(0)
            v=y[take,k]
            coef=np.linalg.lstsq(np.vstack([a-m,np.sqrt(r)*np.eye(7)]),
                               np.r_[v-v.mean(),np.zeros(7)],rcond=None)[0]
            close(masked[:,k],(z[12:]-m)@coef+v.mean())
        other=y+keep*50
        new,rem=primal(z,other,r,keep)
        close(rem,masked)
        assert not np.allclose(base,new)
    keep[7,3]=True
    try:primal(z,y,1.,keep)
    except ValueError:return
    raise AssertionError

def test_pairing():
    rng=np.random.default_rng(137)
    y=rng.normal(size=(3,5,6))
    omit=np.eye(5,6,dtype=bool)
    assert matched(y,y,omit)[3]==1
    assert matched(y*0,y,omit)[3]==.5
    assert matched(y,-y,omit)[3]==0
    z=y.copy()
    z[:,omit]=1e5
    close(matched(y,y,omit),matched(y,z,omit))
    assert loss(y,z,omit)[0].sum()==0 and loss(y,z,omit)[1]>0
    close(matched(y[:,:2],y[:,:2],omit[:2])[-1],np.square(y[:,0,2:]-y[:,1,2:]).mean())
    for m in [np.ones_like(omit),omit[:2]]:
        try:loss(y,y,m)
        except ValueError:continue
        raise AssertionError

def test_no_query_edges():
    rng=np.random.default_rng(271)
    x=rng.binomial(1,.25,size=(40,15)).astype(float)
    x[-1]=0
    a=edges(x,24)
    assert a.shape==(40,24) and not a[:24].trace()
    b=shuffle(a,24)
    assert (b.sum(0)==(a>0).sum(0)).all() and (b.sum(1)==(a>0).sum(1)).all()
    z=design(x,a)['graph']
    assert z[-1,-1]==1 and np.count_nonzero(z[-1])==1
    x[25]+=2
    close(design(x,edges(x,24))['graph'][:25],z[:25])

if __name__=='__main__':
    test_pairing()
    test_no_query_edges()
    test_direct_mask()
