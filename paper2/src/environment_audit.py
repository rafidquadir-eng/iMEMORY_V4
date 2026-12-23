"""Sachs source inventory only. IGSP operates exclusively on synthetic three-node chains."""
import argparse, csv, hashlib, io, itertools, random, zipfile
from pathlib import Path
import numpy as np
import causaldag as cd
from scipy.stats import fisher_exact

def check(v):
    if not v: raise ValueError("invalid environment or unsupported comparison")

def inventory(path):
    b=path.read_bytes()
    check(hashlib.sha256(b).hexdigest()=='42d3c5eef7804ce065dec7e16edebb606e0e5b4ae6298310e55e1ca053b959b2')
    header=None
    panels=[[],[]]
    seen=set()
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        for item in z.infolist():
            if not item.filename.endswith('.csv') or item.file_size<10000: continue
            check(item.file_size<1<<20)
            fields,*data=csv.reader(io.StringIO(z.read(item).decode()))
            if header is None: header=fields
            check(fields==header and len(set(fields))==len(fields)==11)
            a=np.array(data,dtype=float)
            check(np.isfinite(a).all() and a.shape[1]==11)
            seen.update(map(tuple,a))
            tag=Path(item.filename).stem.lower()
            sim='icam' in tag and any(k in tag for k in ['akt','0076','psi','0126','ly'])
            panels[int(sim)].append((len(a),min(len(set(col)) for col in a.T)))
            if tag=='cd3cd28': check(len(a)==853)
    check(list(map(len,panels))==[9,5] and len(seen)==sum(x for p in panels for x,_ in p))
    for role,records in zip(['standard','catalog_simulated'],panels):
        counts,nunique=zip(*records)
        yield role,len(records),sum(counts),min(counts),max(counts),11,0,min(nunique)

def generate(discrete,seed,n=1200):
    rng=np.random.default_rng(seed)
    blocks={}
    for k in [-1,0,1,2]:
        if discrete:
            a=np.empty((n,3),int)
            for j in range(3):
                p=.85 if k==j else .5 if j==0 else .15+.7*a[:,j-1]
                a[:,j]=rng.random(n)<p
        else:
            a=rng.normal(size=(n,3))
            for j in range(3):
                if k==j: a[:,j]+=1.5
                elif j: a[:,j]+=a[:,j-1]
        blocks[k]=a
    return blocks

def exact(x,y,conditioning,alpha=.01):
    # Exact two-sided binary tests within every finite conditioning stratum.
    check(np.isin(x,[0,1]).all() and np.isin(y,[0,1]).all())
    code=np.zeros(len(x),int)
    for v in conditioning:
        check(np.isin(v,[0,1]).all())
        code=2*code+v.astype(int)
    check(len(np.unique(code))==2**len(conditioning))
    pv=[]
    for k in np.unique(code):
        use=code==k
        table=np.bincount((2*x[use]+y[use]).astype(int),minlength=4).reshape(2,2)
        check(table.sum(0).min()>0 and table.sum(1).min()>0)
        pv.append(fisher_exact(table).pvalue)
    return {'reject':min(pv)<alpha/len(pv)}

def binary_ci(a,i,j,cond_set):
    return exact(a[:,i],a[:,j],[a[:,k] for k in cond_set])

def binary_iv(blocks,context,i,cond_set):
    a,b=blocks[0],blocks[context+1]
    z=np.vstack([a,b])
    return exact(z[:,i],np.repeat([0,1],[len(a),len(b)]),[z[:,k] for k in cond_set])

def two_sided(*args,**kwargs):
    # Separate adapter to avoid the native precision shortcut for Gaussian starts.
    return cd.partial_correlation_test(*args,**kwargs)

def testers(obs,contexts,discrete,direct=False):
    if discrete:
        return cd.MemoizedCI_Tester(binary_ci,obs),cd.MemoizedInvarianceTester(binary_iv,[obs,*contexts])
    ci=cd.MemoizedCI_Tester(two_sided if direct else cd.partial_correlation_test,cd.partial_correlation_suffstat(obs),alpha=.01)
    inv=cd.MemoizedInvarianceTester(cd.gauss_invariance_test,cd.gauss_invariance_suffstat(obs,contexts),alpha=.01)
    return ci,inv

def calibration(discrete):
    scores=[]
    for seed in range(60000,60200):
        b=generate(discrete,seed)
        ci,iv=testers(b[-1],[b[0]],discrete)
        scores.append([not ci.is_ci(0,2,{1}),not ci.is_ci(0,1,{2}),
                       not iv.is_invariant(1,0,{0}),not iv.is_invariant(0,0,{1})])
    return [int(discrete),len(scores),*np.sum(scores,axis=0)]

def extensions(arcs,targets):
    adj={frozenset(e) for e in arcs}
    fixed={(i,j) for i,j in arcs if any((i in t)!=(j in t) for t in targets)}
    coll=lambda a:{(j,frozenset([i,k])) for (i,j),(k,l) in itertools.combinations(a,2)
                   if j==l and frozenset([i,k]) not in adj}
    options=set()
    for p in itertools.permutations(range(3)):
        a=frozenset((i,j) if p.index(i)<p.index(j) else (j,i) for i,j in arcs)
        if fixed<=a and coll(a)==coll(arcs): options.add(a)
    check(bool(options))
    return len(options),set.intersection(*map(set,options))

def fit(blocks,order,discrete,method,permuted=False,direct=False):
    expected=generate(discrete,42)
    check(set(blocks)==set(expected) and all(np.array_equal(blocks[k],expected[k]) for k in blocks))
    check(len(set(order))==len(order) and set(order)<={0,1,2} and method in ['gsp','igsp','ut'])
    obs=blocks[-1]
    contexts=[blocks[k] for k in order]
    ci,iv=testers(obs,contexts,discrete,direct)
    random.seed(42)
    np.random.seed(42)
    starts=list(itertools.permutations(range(3)))
    args=dict(nodes=set(range(3)),ci_tester=ci,initial_permutations=starts,depth=4,nruns=len(starts))
    targets=[{(k+int(permuted))%3} for k in order]
    if method=='gsp':
        check(not order)
        graph=cd.gsp(**args)
    elif method=='igsp':
        graph=cd.igsp([dict(interventions=t) for t in targets],invariance_tester=iv,**args)
    else:
        graph,targets=cd.unknown_target_igsp([dict(known_interventions=[]) for k in order],
                                            invariance_tester=iv,no_targets=True,**args)
    check((frozenset({0,2}),frozenset({1})) in ci.ci_dict)
    check(all(len(s)<=1 for pair,s in ci.ci_dict))
    check({k for _,k,_ in iv.invariance_dict}==set(range(len(order))))
    if method=='ut': check(any(s for _,_,s in iv.invariance_dict))
    nx,d=extensions(graph.arcs,targets)
    signature=(frozenset(d),frozenset(map(frozenset,graph.arcs)),
               frozenset((k,frozenset(t)) for k,t in zip(order,targets)))
    truth={(0,1),(1,2)}
    corr=len(d&truth)
    return signature,[nx,len(d),len(graph.arcs)-len(d),len(d-truth),2*corr/(len(d)+2),
            2*corr/(len(d)+sum(e in truth or e[::-1] in truth for e in d)) if d else None,
            sum(t=={k} for t,k in zip(targets,order)) if method=='ut' else None]

def experiments():
    for mode in ['native','binary','two_sided']:
        discrete=mode=='binary'
        b=generate(discrete,42)
        def estimate(order,method,wrong=False):
            return fit(b,order,discrete,method,wrong,direct=mode=='two_sided')
        yield [mode,'gsp','none',*estimate([],'gsp')[1]]
        for method in ['igsp','ut']:
            for order in [[0],[0,1],[0,1,2],[1,2],[0,2]]:
                z=estimate(order,method)
                check(z==estimate(order[::-1],method))
                yield [mode,method,'+'.join(map(str,order)),*z[1]]
        yield [mode,'igsp','wrong_map',*estimate([0,1,2],'igsp',True)[1]]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ['source','out']: parser.add_argument(k,type=Path)
    args=parser.parse_args()
    args.out.mkdir(mode=0o700)
    def save(name,cols,rows):
        with (args.out/(name+'.csv')).open('x') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(cols.split())
            w.writerows(rows)
    save('sachs_inventory','catalog panels rows low high fields missing min_distinct',inventory(args.source))
    save('conditional_check','binary trials ci_null ci_detect inv_null inv_detect',map(calibration,[False,True]))
    save('synthetic_environments','mode method contexts dags compelled unresolved wrong f1 f1_decided ut_correct',experiments())
