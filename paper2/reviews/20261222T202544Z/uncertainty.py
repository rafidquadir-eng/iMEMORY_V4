"""Retrospective alternative to restricted star graphs, same control boundary."""
import sys,random,json
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
import causaldag as cd
from light import read,describe,predict,inputs,outputs

def reach(x,seed):
    random.seed(seed);np.random.seed(seed)
    ci=cd.MemoizedCI_Tester(cd.partial_correlation_test,cd.partial_correlation_suffstat(x-x.mean(0)),alpha=.01)
    cp=cd.gsp(set(range(5)),ci,nruns=3,depth=4).cpdag()
    dags=sorted(tuple(sorted(d)) for d in cp.all_dags())
    assert 0<len(dags)<=120
    rows=[]
    for arcs in dags:
        g=nx.DiGraph()
        g.add_nodes_from(range(5));g.add_edges_from(arcs)
        assert nx.is_directed_acyclic_graph(g)
        rows.append([j in nx.descendants(g,0) for j in range(1,5)])
    return np.array(rows,float),cp

def main(path,out):
    ref,y=read(path)
    x,c=describe(ref)
    r=predict(x,y)[0]['ridge']
    rows=[];ensemble=[]
    for i,key in enumerate(inputs):
        a=ref[:,[i,11,12,13,14]]
        paths,cp=reach(a,81+i)
        ensemble.append(paths)
        rng=np.random.default_rng(81+i)
        bs=[reach(a[rng.integers(len(a),size=len(a))],1000+j)[0] for j in range(20)]
        np.testing.assert_allclose((paths*r[i]).mean(0),paths.mean(0)*r[i],atol=1e-12)
        for j,name in enumerate(outputs):
            rows.append([key,name,len(paths),int((0,j+1) in cp.arcs),int((j+1,0) in cp.arcs),
              int(frozenset((0,j+1)) in cp.edges),paths[:,j].mean(),
              np.mean([v[:,j].min() for v in bs]),np.mean([v[:,j].max() for v in bs])])
    out.mkdir()
    pd.DataFrame(rows,columns='actuator output dags forward reverse unresolved path_fraction boot_necessary boot_possible'.split()).to_csv(out/'reachability.csv',index=False,float_format='%.9g')
    data=[]
    for name,f in [('intersection',np.min),('union',np.max),('frequency',np.mean),('selected',lambda p,axis:p[0])]:
        mask=np.stack([f(p,axis=0) for p in ensemble])
        err=(r*mask-y)**2
        delta=(err-(r-y)**2).mean(1)
        data.append([name,err.mean(),delta.mean(),delta.min(),delta.max(),(delta<0).sum(),(delta>0).sum(),(mask==0).sum()])
    pd.DataFrame(data,columns='gate mse minus_ridge min max wins losses suppressed'.split()).to_csv(out/'heldout_scores.csv',index=False,float_format='%.10g')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
