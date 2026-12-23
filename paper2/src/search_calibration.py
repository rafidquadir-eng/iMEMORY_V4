"""Synthetic only. Disjoint banks. Binary events count at most once per draw."""
import csv,random,sys,itertools,multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.stats import beta,pearsonr
import causaldag as cd

cases='null chain cut collider noise weak cancel cluster count nonlinear latent instrument site small wide'.split()
def draw(seed,case):
    random.seed(seed)
    np.random.seed(seed)
    rng=np.random.default_rng(seed)
    n,p=(40,6) if case=='small' else (160,8) if case=='wide' else (100,4)
    common=rng.normal(size=(n//4,p)) if case=='cluster' else None
    def one(second):
        x=rng.normal(size=(n,p))
        arcs=set()
        if case!='null':
            if case=='cluster':x+=np.repeat(common,4,axis=0)
            if case=='noise' and second:x[:,1]*=2
            if case=='site':x[:20 if second else 70,:2]+=2
            if case=='latent':x[:,[0,2]]+=rng.normal(size=(n,1))
            x[:,1]+=(.18 if case=='weak' else .9)*x[:,0]
            arcs.add((0,1))
            if case=='collider':
                x[:,1]+=.9*x[:,2]
                arcs.add((2,1))
            elif not (second and case in ('cut','weak','small','wide')):
                x[:,2]+=.9*(np.sin(2*x[:,1]) if case=='nonlinear' else x[:,1])
                arcs.add((1,2))
            if case=='cancel':
                x[:,2]-=.81*x[:,0]
                arcs.add((0,2))
            if case=='instrument':x[:,1]+=rng.normal(size=n)
            if case=='count':x=rng.poisson(np.exp(.4*x)).astype(float)
        return x-x.mean(0),arcs
    return one(False)+one(True)

def sk(edges):return {tuple(sorted(e)) for e in edges}
def fit(x,z,a,b,c,depth,cap):
    nodes=set(range(x.shape[1]))
    ci=cd.MemoizedCI_Tester(cd.partial_correlation_test,cd.partial_correlation_suffstat(x),alpha=a)
    g=cd.gsp(nodes,ci,nruns=3,depth=depth)
    d=cd.dci(x,z,alpha_ug=a,alpha_skeleton=b,alpha_orient=c,max_set_size=cap)
    ij={(i,j) for i,j in zip(*np.nonzero(d)) if i!=j}
    return (sk(g.arcs),set(g.cpdag().arcs)),(sk(ij),{(i,j) for i,j in ij if (j,i) not in ij})

def metrics(pair,t,fixed):
    edges,arr=pair
    s=sk(t)
    return np.array([bool(edges-s),edges==s,len(edges&s),len(edges),len(s),len(s^edges)+
                     sum((e in sk(arr))!=(e in sk(fixed)) for e in s&edges)+
                     sum((j,i) in fixed for i,j in arr),len(edges)-len(arr),int(bool(arr-fixed)),
                     len(arr&fixed),len(arr),len(fixed),0])
def trial(args):
    seed,case,config=args
    x,t,z,u=draw(seed,case)
    true=set(cd.DAG(nodes=set(range(x.shape[1])),arcs=t).cpdag().arcs)
    delta=t^u
    try:
        if config=='fixed':
            rows=[(set(),set()),(set(),set())]
            for i,j in itertools.combinations(range(x.shape[1]),2):
                r=[pearsonr(m[:,i],m[:,j]).statistic for m in (x,z)]
                if abs(np.arctanh(r[0]))*np.sqrt(len(x)-3)>3.5:rows[0][0].add((i,j))
                if abs(np.diff(np.arctanh(r))[0])*np.sqrt((len(x)-3)/2)>3.5:rows[1][0].add((i,j))
        elif config=='oracle':rows=[(sk(t),true),(sk(delta),delta)]
        elif config=='empty':rows=[(set(),set())]*2
        else:
            *par,freq=config
            rows=fit(x,z,*par)
            if freq:
                idx=np.array_split(np.random.permutation(len(x)//4),2)
                halves=[]
                for h in idx:
                    ix=(h[:,None]*4+np.arange(4)).ravel()
                    halves.append(fit(x[ix],z[ix],*par))
                rows=[tuple({e for e in s if sum(e in r[i][j] for r in [rows]+halves)>=freq*3}
                            for j,s in enumerate(pair)) for i,pair in enumerate(rows)]
        return np.array([metrics(rows[0],t,true),metrics(rows[1],delta,delta)])
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        return np.array([[1,0,0,0,len(s),0,0,1,0,0,0,1] for s in (t,delta)])

def upper(k,n,m):return 1. if k==n else beta.ppf(1-.05/m,k+1,n-k)
def run(mode,out):
    old=(.01,.05,.05,4,2,0)
    grid=[(a,a,a,4,2,0) for a in [1e-5,.0001,.001,.01]]+[old,(.001,.01,.05,2,1,0),
        (.001,.001,.05,4,2,0),(.01,.01,.01,4,2,.85)]
    start,n,sub,settings={
        'prior':(887700,4000,['null'],[old]),'tune':(1100000,100,cases[:5],grid),
        'pilot':(1200000,100,cases,[grid[5]]),
        'audit':(1300000,1000,cases,[grid[5],'fixed','empty','oracle'])}[mode]
    with mp.Pool(7) as pool,Path(out).open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('bank family setting case draws extra exact tp selected truth shd unresolved wrong_direction_draws arrow_tp arrows compelled failures upper_extra upper_wrong lower_exact'.split())
        for par,case in itertools.product(settings,sub):
            counts=sum(pool.imap(trial,[(start+j,case,par) for j in range(n)],chunksize=8))
            for family,row in zip(('GSP','DCI'),counts):
                k=n-row[1]
                m=6*len(sub)
                w.writerow([mode,family,par,case,n,*row,upper(row[0],n,m),upper(row[7],n,m),1-upper(k,n,m)])
            f.flush()
if __name__=='__main__':run(*sys.argv[1:])
