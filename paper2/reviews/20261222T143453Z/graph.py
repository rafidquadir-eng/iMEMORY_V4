"""Four-node simulations and retrospective coded forecasts. CPU, no model service."""
import sys, random, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import causaldag as cd
from scipy.special import logsumexp

out, root = map(Path,sys.argv[1:3])
def save(name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.9g',na_rep='NA')

def edge(a,b):
    return tuple(sorted((int(a),int(b))))

chain=[(0,1),(1,2),(2,3)]
matrix={'GSP':'chain fork collider empty cancel weak t5 small'.split(),
        'DCI':'null delete reduce noise latent latent_delete unequal unequal_delete small small_delete'.split()}

def run(method,case,seed,alt):
    rng=np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)
    arcs={'fork':[(1,0),(1,2)],'collider':[(0,1),(2,1)],'empty':[],
          'cancel':chain+[(0,2)]}.get(case,chain)
    arcs=sorted(arcs,key=lambda a:a[1])
    def sample(second):
        n=50 if case.startswith('small') or (second and case.startswith('unequal')) else 500
        x=rng.standard_t(5,(n,4))*np.sqrt(.6) if case=='t5' else rng.normal(size=(n,4))
        if case.startswith('latent'): x[:,1:3]+=rng.normal(size=(n,1))
        if case=='noise' and second: x[:,2]*=2
        for i,j in arcs:
            b=-.49 if (i,j)==(0,2) else .15 if case=='weak' else .7
            if second and (i,j)==(1,2):
                b=0 if case.endswith('delete') else .35 if case=='reduce' else b
            x[:,j]+=b*x[:,i]
        return x-x.mean(axis=0)
    x=sample(False)
    compelled=set()
    called=set()
    if method=='GSP':
        ci=cd.MemoizedCI_Tester(cd.partial_correlation_test,cd.partial_correlation_suffstat(x),
                                alpha=.05 if alt else .01)
        dag=cd.gsp(set(range(4)),ci,nruns=3,depth=2 if alt else 4)
        sk={edge(*a) for a in dag.arcs}
        called=set(dag.cpdag().arcs)
        truth={edge(*a) for a in arcs}
        compelled=set(arcs) if case=='collider' else set()
    else:
        z=cd.dci(x,sample(True),alpha_ug=.05 if alt else .01,
                 alpha_skeleton=.05,alpha_orient=.05,max_set_size=1 if alt else 2)
        sk={edge(i,j) for i,j in zip(*np.nonzero(z)) if i!=j}
        truth={(1,2)} if case.endswith('delete') or case=='reduce' else set()
    return dict(shd=len(sk^truth),miss=len(truth-sk),extra=len(sk-truth),tp=len(truth&sk),
                any_fp=int(bool(sk-truth)),pred=len(sk),true=len(truth),arrows=len(called),
                compelled=len(compelled),correct_dir=len(called&compelled),
                reverse=sum((b,a) in compelled for a,b in called),
                wrong_or_unidentified=len(called-compelled),unresolved=len(sk)-len(called),
                cpdag_exact=int(sk==truth and called==compelled))

def ratio(a,b):
    return a/b if b else np.nan

def batch(m,c,alt,seeds):
    rows=[]
    errors=[]
    start=time.monotonic()
    for s in seeds:
        try: rows.append(run(m,c,s,alt))
        except Exception as err: errors.append(type(err).__name__)
    r=dict(method=m,case=c,alt=int(alt),attempts=len(seeds),valid=len(rows),
           failed=len(errors),error='|'.join(sorted(set(errors))),seconds=time.monotonic()-start)
    if not rows: return r
    d=pd.DataFrame(rows)
    z=d.sum()
    r.update(shd=d.shd.mean(),shd_mcse=d.shd.sem(),miss=z.miss,extra=z.extra,tp=z.tp,
             precision=ratio(z.tp,z.pred),recall=ratio(z.tp,z.true),fdp=ratio(z.extra,z.pred),
             any_fp=d.any_fp.mean(),fp_mcse=d.any_fp.sem())
    if m=='GSP':
        r.update(arrows=z.arrows,coverage=ratio(z.arrows,z.pred),
                 dir_error=ratio(z.wrong_or_unidentified,z.arrows),reverse=z.reverse,
                 identified_recall=ratio(z.correct_dir,z.compelled),
                 abstain=z.unresolved,exact_cpdag=d.cpdag_exact.mean())
    return r

if sys.argv[3]=='dev':
    out.mkdir(mode=0o700)
    dev=[batch(m,c,a,range(6100,6105)) for m in matrix for a in (False,True) for c in matrix[m]]
    save('simulation_grid',dev)
    choices={}
    for m in matrix:
        candidates=[]
        for a in (0,1):
            rows=[v for v in dev if v['method']==m and v['alt']==a]
            if not any(v['failed'] for v in rows):
                candidates.append((np.mean([v['shd'] for v in rows]),a))
        if candidates: choices[m]=min(candidates)[1]
    (out/'selection.json').write_text(json.dumps(choices)+'\n')
    assert set(choices)==set(matrix)
    sys.exit()

assert sys.argv[3]=='eval'
choices=json.loads((out/'selection.json').read_text())
for m,a in choices.items():
    results=[dict(batch(m,c,k,range(6200,6230)),chosen=int(k==a))
             for k in sorted({0,a}) for c in matrix[m]]
    save('graph_recovery' if m=='GSP' else 'null_calibration',results)

res=root/'results/paper2'
edges=pd.read_csv(res/'gsp_edges.csv')
prior=pd.read_csv(res/'conditional_check.csv').set_index('code')
data=pd.read_csv(root/'data_public/sachs/sachs.interventional.txt',sep=r'\s+')
names=list(data.columns[:-1])
train=data.loc[data.INT==0,names].values-1
assert train.shape==(1800,11) and np.isin(train,[0,1,2]).all()
settings=[(.01,s,False) for s in (.1,1.,10.)]+[(.001,1.,False),(.05,1.,False),(.01,1.,True)]
scores=[]
unresolved=[]
for alpha,s,flat in settings:
    e=edges[(edges.alpha==alpha)&edges.selected]
    g=nx.empty_graph(11)
    g.add_edges_from((names.index(a),names.index(b)) for a,b in zip(e.a,e.b))
    assert nx.is_forest(g) and e.orientation.eq('undirected').all()
    if s==1 and not flat:
        unresolved.append(dict(alpha=alpha,unresolved=len(e),compelled=0,
                              models=np.prod([len(c) for c in nx.connected_components(g)])))
    one={i:np.log((np.bincount(train[:,i],minlength=3)+s/3)/(len(train)+s)) for i in g}
    two={}
    for i,j in g.edges:
        two[i,j]=np.log((np.bincount(3*train[:,i]+train[:,j],minlength=9).reshape(3,3)+s/9)/(len(train)+s))
        two[j,i]=two[i,j].T
    def joint(y):
        return (sum((1-g.degree[i])*one[i][y[:,i]] for i in g)
                +sum(two[i,j][y[:,i],y[:,j]] for i,j in g.edges))
    for code,df in data[data.INT>0].groupby('INT'):
        t=int(code)-1
        x=df[names].values-1
        lp=joint(x)
        cond=lp-one[t][x[:,t]]
        ind=sum(one[i][x[:,i]] for i in g if i!=t)
        vals=[]
        for k in range(3):
            y=x.copy()
            y[:,t]=k
            vals.append(joint(y))
        marg=logsumexp(vals,axis=0)
        parts=[cond]
        weights=[1]
        h=g.copy()
        h.remove_node(t)
        for j in g[t]:
            parts.append(lp-two[j,t][x[:,j],x[:,t]]+one[j][x[:,j]])
            weights.append(1 if flat else len(nx.node_connected_component(h,j)))
        mix=logsumexp(parts,axis=0,b=np.array(weights)[:,None])-np.log(sum(weights))
        dm=(mix-marg).mean()
        dc=(mix-cond).mean()
        if (alpha,s,flat)==(.01,1.,False):
            p=prior.loc[code]
            np.testing.assert_allclose([dm,dc,-mix.mean()],
                [p.gain_vs_marginal,p.gain_vs_conditional,p.truncated_nll],atol=1e-10,rtol=0)
        scores.append(dict(alpha=alpha,ess=s,weight='parent' if flat else 'root',code=code,n=len(x),
          blind_ind=ind.mean(),blind_marg=marg.mean(),aware_cond=cond.mean(),aware_mix=mix.mean(),
          aware_gain=dc,mixed_info_gain=dm,blind_gain=(marg-ind).mean(),
          min_orientation=min(a.mean() for a in parts),max_orientation=max(a.mean() for a in parts)))
save('forecast_by_setting',scores)
save('unresolved_orientations',unresolved)
