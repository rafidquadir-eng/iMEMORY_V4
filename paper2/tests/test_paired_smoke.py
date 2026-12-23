from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import paired_smoke as p

def sample():
    raw,b,*_=p.synthetic('mixed',681)
    v=[(x-x[:p.N].mean(0))/x[:p.N].std(0) for x in raw]
    t=[x[:p.N] for x in v]
    z,d,h=p.train_stage1(t,2,681)
    old=z.copy()
    e=p.train_stage2(t,z,2)
    assert np.array_equal(z,old) and h[-1]<h[0]
    return v,b,z,d,e

def test_heldout(tmp_path):
    v,b,z,d,e=sample()
    a=p.predict(v[0][p.N:],0,(e,d))[0]
    v[1][p.N:]=np.nan
    v[0][p.N+1:]=1e6
    np.savez(tmp_path/'weights.npz',e=e,d=d)
    with np.load(tmp_path/'weights.npz') as r:
        u=p.predict(v[0][p.N:],0,(r['e'],r['d']))[0]
    assert np.max(abs(a[0]-u[0]))<1e-10
    order=p.shuffle(b,681)
    assert np.array_equal(b[order],b[:p.N]) and (order!=np.arange(p.N)).all()
    assert np.array_equal(np.sort(order),np.arange(p.N))

def test_masks():
    v,b,z,d,e=sample()
    for i in [0,1]:
        excluded=list(set(range(6))-set(p.masks(2)[i]))
        assert not d[i,excluded].any() and not e[i][:,excluded].any()
        assert np.max(abs(e[i]@d[1-i]-e[i,:,:2]@d[1-i,:2]))<1e-11

def test_derivatives():
    x,b,z,d,e=sample()
    rng=np.random.default_rng(675)
    for u,y in [(np.vstack([w.T for w in d]),np.vstack([a[:p.N].T for a in x])),
                (z[:,:4],x[0][:p.N]),(x[0][:p.N],z[:,:4])]:
        w=rng.normal(size=(u.shape[1],y.shape[1]))*.01
        a,g=p.objective(u,y,w)
        direction=rng.normal(size=w.shape)
        eps=1e-5
        fd=(p.objective(u,y,w+eps*direction)[0]-p.objective(u,y,w-eps*direction)[0])/(2*eps)
        assert abs(fd-np.sum(direction*g))<1e-5
        assert p.objective(u,y,w-g/(2*(1+np.sum(u**2))))[0]<a
        target=np.vstack([y,np.zeros_like(w)])
        ref=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])]),target,rcond=None)[0]
        assert np.max(abs(p.solve(u,y)-ref))<1e-10

def test_pair_loss():
    # In a low-noise two-coordinate shared-only toy, shuffling should destroy held-out alignment.
    scores,_=p.run('shared',680,noise=.01)
    assert np.mean(scores['partial'])<np.mean(scores['shuffled'])
    assert np.allclose(scores['private'],[np.mean((v[p.N:]-v[:p.N].mean(0))**2/v[:p.N].var(0))
                      for v in p.synthetic('shared',680,.01)[0][::-1]])

def test_one_iteration_reference():
    # Four antithetic, two-view samples. Separate augmented least-squares solves.
    a=np.zeros((4,12))
    a[:,0]=[-2,2,-2,2]
    v=[a,-a]
    z0=np.random.default_rng(5680).normal(size=(4,6))
    def ref(x,y):
        return np.linalg.lstsq(np.vstack([x,np.eye(x.shape[1])]),
                               np.vstack([y,np.zeros((x.shape[1],y.shape[1]))]),rcond=None)[0]
    d0=np.zeros((2,6,12))
    d0[0,:4]=ref(z0[:,:4],a)
    d0[1,[0,1,4,5]]=ref(z0[:,[0,1,4,5]],-a)
    z1=ref(np.hstack(d0).T,np.hstack(v).T).T
    z,d,h=p.train_stage1(v,2,680,steps=1)
    assert np.max(abs(z-z1))<1e-10 and np.max(abs(d-d0))<1e-10
    e=p.train_stage2(v,z,2)
    y=p.predict(a,0,(e,d))[0]
    assert np.max(abs(y-a@ref(a,z1[:,:2])@d0[1,:2]))<1e-10
