"""Observed Sachs GSP and known-truth synthetic DCI. No patient inputs."""
import random, json
from pathlib import Path
import numpy as np,pandas as pd,causaldag as cd
from scipy.stats import rankdata
from itertools import combinations
root=Path('data_public/sachs')
out=Path('results/paper2');out.mkdir(exist_ok=True,parents=True)
obs=pd.read_csv(root/'sachs.data.txt',sep='\t')
assert obs.shape==(853,11) and (obs>0).all().all()
names=list(obs)
pairs=list(combinations(range(11),2))
def canon(i,j):return tuple(sorted((i,j)))
def edges(file):
    d=pd.read_csv(root/file)
    return {canon(names.index(i),names.index(j)) for i,j in d.values}
def fit(x,alpha,seed):
    random.seed(seed);np.random.seed(seed)
    tester=cd.MemoizedCI_Tester(cd.partial_correlation_test,cd.partial_correlation_suffstat(x),alpha=alpha)
    dag=cd.gsp(set(range(x.shape[1])),tester,nruns=3,depth=4)
    cp=dag.cpdag()
    sk={canon(*a) for a in dag.arcs}
    assert len(sk)==len(cp.edges)+len(cp.arcs)
    return sk,set(cp.arcs)
def observed(B=100):
    scores=[];rows=[];x=np.log(obs.values)
    for alpha in (.001,.01,.05):
        graph,arcs=fit(x,alpha,42)
        print(alpha,len(graph),len(arcs),flush=True)
        for f in ['edges.csv','edges_full.csv']:
            ref=edges(f)
            scores.append(dict(alpha=alpha,reference=f,n=len(x),learned=len(graph),compelled=len(arcs),matches=len(ref&graph),precision=len(ref&graph)/len(graph),recall=len(ref&graph)/len(ref),skeleton_shd=len(graph^ref)))
        rng=np.random.default_rng(42)
        boot=[fit(x[rng.integers(len(x),size=len(x))],alpha,43+i) for i in range(B)]
        for i,j in pairs:
            rows.append(dict(alpha=alpha,a=names[i],b=names[j],selected=(i,j) in graph,reference=(i,j) in edges('edges.csv'),
                orientation='forward' if (i,j) in arcs else 'reverse' if (j,i) in arcs else 'undirected' if (i,j) in graph else 'absent',
                frequency=np.mean([(i,j) in g for g,a in boot]),forward=np.mean([(i,j) in a for g,a in boot]),reverse=np.mean([(j,i) in a for g,a in boot]),replicates=B))
    pd.DataFrame(rows).to_csv(out/'gsp_edges.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'gsp_summary.csv',index=False)
def diff():
    rows=[]
    for n in [50,500]:
        for changed in [False,True]:
            for seed in range(42,92):
                rng=np.random.default_rng(seed)
                def sample(b):
                    x=rng.normal(size=(n,4))
                    x[:,1]+=.7*x[:,0]
                    x[:,2]+=b*x[:,1]
                    x[:,3]+=.6*x[:,2]
                    return x-x.mean(axis=0)
                a=cd.dci(sample(.8),sample(0 if changed else .8),alpha_ug=.01,alpha_skeleton=.05,alpha_orient=.05,max_set_size=2)
                sk={canon(i,j) for i,j in zip(*np.nonzero(a)) if i!=j}
                rows.append(dict(n=n,changed=changed,seed=seed,hit=(1,2) in sk,extras=len(sk-({(1,2)} if changed else set())),any_edge=bool(sk)))
    pd.DataFrame(rows).to_csv(out/'dci.csv',index=False)
if __name__=='__main__':
    diff();observed()
