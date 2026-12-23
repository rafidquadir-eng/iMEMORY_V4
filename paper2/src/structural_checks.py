"""Small observed graph enumeration and known-truth stress checks, no biological inference."""
import argparse,random,itertools
from pathlib import Path
import pandas as pd
import numpy as np

def orientations(edges):
    sk={frozenset(e) for e in edges}
    for bits in itertools.product([0,1],repeat=len(edges)):
        arcs=[e[::-1] if b else e for e,b in zip(edges,bits)]
        if any(y==v and frozenset([x,u]) not in sk for (x,y),(u,v) in itertools.combinations(arcs,2)):continue
        remain=arcs
        while remain:
            ends={y for x,y in remain}
            tmp=[e for e in remain if e[0] in ends]
            if len(tmp)==len(remain):break
            remain=tmp
        if not remain:yield set(arcs)

def verify(sachs):
    a=pd.read_csv(sachs).query('alpha==0.01 and selected')
    assert len(a)==7 and a.reference.all() and (a.orientation=='undirected').all()
    dags=list(orientations(list(zip(a.a,a.b))))
    assert len(dags)==54 and not set.intersection(*dags)

def stress(name,n=100):
    import causaldag as cd
    stats=[]
    for seed in range(54000,54000+n):
        rng=np.random.default_rng(seed)
        random.seed(seed)
        np.random.seed(seed)
        def sample(second):
            count=40 if second and name=='unequal' else 100
            x=rng.normal(size=(count,4))
            arcs={(0,1),(1,2)}
            if name=='null':arcs=set()
            elif name=='fork':
                x[:,[0,2]]+=.7*x[:,[1]]
                arcs={(1,0),(1,2)}
            elif name=='collider':
                x[:,1]+=.7*(x[:,0]+x[:,2])
                arcs={(0,1),(2,1)}
            else:
                x[:,1]+=(.08 if name=='weak' else .7)*x[:,0]
                if name=='edge' and second:arcs.remove((1,2))
                else:x[:,2]+=.7*x[:,1]
                if name=='cancel':
                    x[:,2]-=.48*x[:,0]
                    arcs.add((0,2))
                if name=='confound':x[:,[0,2]]+=rng.normal(size=(count,1))
                if name=='mixture':x[:,2]*=rng.choice([-1,1],size=count)
                if second and name=='batch':x[:,1:3]+=rng.choice([-1,1],size=(count,1))
                if name=='measurement':x[:,1]+=rng.normal(size=count)
                if name=='missing':x=x[x[:,1]<.7]
            return x-x.mean(0),arcs
        x,t=sample(False)
        z,u=sample(True)
        ci=cd.MemoizedCI_Tester(cd.partial_correlation_test,cd.partial_correlation_suffstat(x),alpha=.01)
        graph=cd.gsp(set(range(4)),ci,nruns=3,depth=4)
        true=cd.DAG(nodes=set(range(4)),arcs=t).cpdag()
        orient=set(graph.cpdag().arcs)
        sk=lambda a:{tuple(sorted(e)) for e in a}
        s,ts=sk(graph.arcs),sk(t)
        diff=cd.dci(x,z,alpha_ug=.01,alpha_skeleton=.05,alpha_orient=.05,max_set_size=2)
        dirs={(i,j) for i,j in zip(*np.nonzero(diff)) if i!=j}
        fixed={(i,j) for i,j in dirs if (j,i) not in dirs}
        ds,truth=sk(dirs),sk(t^u)
        stats.append([len(x),len(z),s==ts,len(s-ts),len(ts-s),s==ts and orient==set(true.arcs),
                      len(orient-t),len(s)-len(orient),bool(ds-truth),len(ds-truth),ds==truth,
                      len(fixed-(t^u)),len(ds)-len(fixed)])
    return [name,n,*np.mean(stats,0)]

def latent():
    # Known permutation alignment and oracle single-node mean shifts, no learned inverse.
    rows=[]
    for case in ('oracle','rank_loss','mixed','uncovered','two_targets','cancellation','redundant','thin_support'):
        b=np.zeros((3,3))
        b[0,1]=b[1,2]=.7
        if case=='cancellation':b[0,2]=-.49
        if case=='redundant':b[0,2]=.3
        truth=b!=0
        closure=truth|(truth@truth)
        errors=[]
        for seed in range(100):
            r=np.random.default_rng(seed)
            def observe(j):
                e=r.normal(size=(500,3))
                if case=='thin_support':e[:,2]=0
                if j>=0:
                    e[:,j]+=1
                    if case=='two_targets':e[:,(j+1)%3]+=1
                v=e@np.linalg.inv(np.eye(3)-b)
                if case=='mixed':v[:,1]+=np.sin(v[:,0])
                if case=='rank_loss':v[:,1]=0
                return v[:,[2,0,1]].mean(0)[[1,2,0]]
            ref=observe(-1)
            pred=np.stack([abs(observe(j)-ref)>.25 for j in range(3)])
            np.fill_diagonal(pred,False)
            if case=='uncovered':pred[1]=False
            reduced=pred&~(pred@pred)
            errors.append([np.sum(pred^closure),np.sum(reduced^truth),np.sum(reduced&truth.T),np.array_equal(pred,closure)])
        rows.append([case,*np.mean(errors,0)])
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('edges',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    verify(a.edges)
    a.out.mkdir()
    names='null edge chain fork collider weak cancel confound mixture measurement batch unequal missing'.split()
    cols='case draws n1 n2 exact_sk fp fn exact_class wrong_arrows unresolved dci_any_extra dci_extra dci_exact dci_wrong_arrows dci_unresolved'
    pd.DataFrame([stress(k) for k in names],columns=cols.split()).to_csv(a.out/'graph_calibration.csv',index=False)
    pd.DataFrame(latent(),columns='case closure_errors reduction_errors reversed exact_closure'.split()).to_csv(a.out/'latent.csv',index=False)
