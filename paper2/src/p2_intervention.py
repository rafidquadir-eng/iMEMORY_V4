"""Exact enumeration on the observational forest. No individual-level exports."""
from itertools import product
import numpy as np,pandas as pd,networkx as nx
from pathlib import Path
from collections import Counter
from scipy.stats import entropy
from scipy.special import logsumexp
out=Path('results/paper2')
raw=pd.read_csv('data_public/sachs/sachs.interventional.txt',sep=r'\s+')
names=list(raw.columns[:-1])
edges=pd.read_csv(out/'gsp_edges.csv').query('alpha==0.01 and selected')
assert edges.orientation.eq('undirected').all()
g=nx.Graph();g.add_nodes_from(range(11));g.add_edges_from((names.index(t.a),names.index(t.b)) for t in edges.itertuples())
assert nx.is_forest(g)
# Every collider-free tree orientation has exactly one root.
dags=[]
for roots in product(*[sorted(c) for c in nx.connected_components(g)]):
    parent={v:None for v in roots}
    for r in roots:
        for i,j in nx.bfs_edges(g,r):parent[j]=i
    assert len(parent)==11
    dags.append(parent)
train=raw.loc[raw.INT==0,names].values-1
assert len(train)==1800 and raw.shape==(5400,12)
def local(j,i):
    if i is None:
        count=np.bincount(train[:,j],minlength=3)+1/3
        return np.log(count/count.sum())
    count=np.bincount(3*train[:,i]+train[:,j],minlength=9).reshape(3,3)+1/9
    return np.log(count/count.sum(axis=1,keepdims=True))
params={(j,i):local(j,i) for d in dags for j,i in d.items()}
def loglik(d,x,skip=None):
    return sum(params[j,i][x[:,j]] if i is None else params[j,i][x[:,i],x[:,j]] for j,i in d.items() if j!=skip)
def mix(a):return logsumexp(a,axis=0)-np.log(len(a))
rows=[]
for code,frame in raw[raw.INT>0].groupby('INT'):
    j=int(code)-1;x=frame[names].values-1
    # Identical observational likelihood across Markov-equivalent orientations.
    assert np.allclose([loglik(d,x) for d in dags],loglik(dags[0],x))
    pred=np.stack([loglik(d,x,j) for d in dags])
    terms=[]
    for k in range(3):
        temp=x.copy();temp[:,j]=k
        terms.append(loglik(dags[0],temp))
    baseline=logsumexp(terms,axis=0)
    gain=pred.mean(1)-baseline.mean()
    rows.append(dict(code=code,target=names[j],n=len(x),orientations=len(dags),ideal_bits=entropy(list(Counter(d[j] for d in dags).values()),base=2),
                     baseline_nll=-baseline.mean(),truncated_nll=-mix(pred).mean(),gain=(mix(pred)-baseline).mean(),min_gain=gain.min(),max_gain=gain.max()))
pd.DataFrame(rows).to_csv(out/'intervention.csv',index=False)
