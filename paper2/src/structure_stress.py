"""Post hoc GSP fixtures. Three observed Gaussian nodes."""
import random
import causaldag as cd
import pandas as pd
import numpy as np
def run():
    rows=[]
    chain=cd.DAG(nodes=set(range(3)),arcs={(0,1),(1,2)}).cpdag()
    fork=cd.DAG(nodes=set(range(3)),arcs={(1,0),(1,2)}).cpdag()
    assert chain.all_dags()==fork.all_dags() and len(chain.all_dags())==3
    for case,n in [('fork',500),('fork',30),('near_cancel',500),('collider',30)]:
        records=[]
        for seed in range(41000,41100):
            random.seed(seed)
            np.random.seed(seed)
            x=np.random.default_rng(seed).normal(size=(n,3))
            truth={(0,1),(1,2)}
            if case=='fork':x[:,[0,2]]+=.7*x[:,[1]]
            elif case=='collider':x[:,1]+=.7*(x[:,0]+x[:,2])
            else:
                x[:,1]+=.7*x[:,0]
                x[:,2]+=.7*x[:,1]-.47*x[:,0]
                truth.add((0,2))
            ci=cd.MemoizedCI_Tester(cd.partial_correlation_test,cd.partial_correlation_suffstat(x-x.mean(0)),alpha=.01)
            graph=cd.gsp(set(range(3)),ci,nruns=3,depth=4)
            sk={tuple(sorted(e)) for e in graph.arcs}
            marks=set(graph.cpdag().arcs)
            records.append([len(sk&truth),len(sk),len(truth),len(sk^truth),sk==truth,
                            marks==({(0,1),(2,1)} if case=='collider' else set()),len(marks)])
        r=np.array(records).mean(0)
        rows.append([case,n,len(records),r[0]/r[1],r[0]/r[2],*r[3:]])
    pd.DataFrame(rows,columns='case n draws precision recall skeleton_shd exact_skeleton exact_arrow_set arrows'.split()).to_csv('graph_calibration.csv',index=False)
if __name__=='__main__':run()
