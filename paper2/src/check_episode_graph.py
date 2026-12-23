"""Run manually with the optional torch interpreter. Synthetic inputs only."""
from unittest.mock import patch
import episode_graph as g
from episode_graph import require, t

def checks():
    g.setup()
    report=g.verify()
    require(report['cpu_reload'])
    a,b=g.edges(False),g.edges(True)
    require(not t.equal(a,b))
    for i in (1,2):require(t.equal(a.sum(i),b.sum(i)))
    require(t.equal(a,a.transpose(1,2)))
    require(not t.diagonal(a,dim1=1,dim2=2).any())
    raw=g.toy
    original=g.one(680)
    def tamper(seed,n):
        x,y=raw(seed,n)
        if n==48:y+=10000
        return x,y
    with patch.object(g,'toy',tamper):
        altered=g.one(680)
    require(all(t.equal(original[k],altered[k]) for k in original))
    for v in original.values():
        require(t.equal(v[::4],original['baseline'][::4]))
    u,_=raw(680,96)
    z=g.scale(u,g.stats(u))
    require(t.all(z[::4,2:]==0))
    require(z[:,:10].sum(0).abs().max()<1e-4)
    t.manual_seed(680)
    net=g.Episode(2)
    require(sum(w.numel() for w in net.parameters())==629)
    with t.no_grad():
        first=net(z)
        perm=t.randperm(96)
        t.testing.assert_close(net(z[perm]),first[perm],atol=g.ATOL,rtol=g.RTOL)
        probe=z.clone()
        probe[-1,2]+=10
        revised=net(probe)
        require(t.equal(revised[:-1],first[:-1]) and first[-1]!=revised[-1])
    print('Synthetic graph controls passed. CUDA:',report['cuda_status'])

if __name__=='__main__': checks()
