"""Independent-seed topology control, paired contrasts and stability."""
import sys,random,json
from itertools import combinations
import numpy as np
import pandas as pd
import causaldag as cd
from scipy.stats import pearsonr
seeds={'dev':range(33000,33005),'eval':range(33100,33200)}[sys.argv[1]]
G=['chain','shortcut','cancel','collider','weak','empty']
D=['null','delete','reduce','noise','latent','latent_delete']
pairs=list(combinations(range(4),2))
def generate(seed,c,second=False):
    r=np.random.default_rng(seed)
    def draw():
        x=r.normal(size=(500,4))
        if c.startswith('latent'):x[:,1:3]+=r.normal(size=(500,1))
        return x
    x=draw()
    if second:x=draw()
    if second and c=='noise':x[:,2]*=2
    if c=='empty':return x,set(),set()
    if c=='collider':
        x[:,1]+=.7*(x[:,0]+x[:,2])
        return x,{(0,1),(1,2)},{(0,1),(2,1)}
    sk={(0,1),(1,2),(2,3)}
    for j in range(1,4):
        b=.15 if c=='weak' else .7
        if second and j==2:b=0 if c.endswith('delete') else .35 if c=='reduce' else b
        x[:,j]+=b*x[:,j-1]
        if j==2 and c in ('shortcut','cancel'):
            sk.add((0,2))
            x[:,j]+=(.49 if c=='shortcut' else -.49)*x[:,0]
    return x,sk,set()
def gsp(x,s):
    random.seed(s);np.random.seed(s)
    ci=cd.MemoizedCI_Tester(cd.partial_correlation_test,cd.partial_correlation_suffstat(x-x.mean(0)),alpha=.01)
    g=cd.gsp(set(range(4)),ci,nruns=3,depth=4)
    return {tuple(sorted(e)) for e in g.arcs},set(g.cpdag().arcs)
def fit(m,c,s):
    x,truth,dirs=generate(s,c);arcs=set();oriented=m=='GSP'
    if oriented:sk,arcs=gsp(x,s)
    elif m=='Pearson':sk={e for e in pairs if pearsonr(x[:,e[0]],x[:,e[1]]).pvalue<.01}
    else:
        random.seed(s);np.random.seed(s);y=generate(s,c,True)[0];chosen=m=='DCI'
        z=cd.dci(x-x.mean(0),y-y.mean(0),alpha_ug=.05 if chosen else .01,alpha_skeleton=.05,alpha_orient=.05,max_set_size=1 if chosen else 2)
        sk={tuple(sorted((i,j))) for i,j in zip(*np.nonzero(z)) if i!=j}
        truth={(1,2)} if c.endswith('delete') or c=='reduce' else set()
    return dict(shd=len(sk^truth),miss=len(truth-sk),extra=len(sk-truth),tp=len(sk&truth),pred=len(sk),true=len(truth),any_fp=int(bool(sk-truth)),exact_sk=int(sk==truth),cpdag=int(sk==truth and arcs==dirs) if oriented else np.nan,arrows=len(arcs),dir_wrong=len(arcs-dirs),reverse=sum((j,i) in dirs for i,j in arcs),unresolved=len(sk)-len(arcs) if oriented else np.nan)
def save(name,d):pd.DataFrame(d).to_csv(name+'.csv',index=False,float_format='%.9g',na_rep='NA')
records=[];fail=[];stability=[]
for m in ['GSP','Pearson','DCI','DCI_prior']:
    for c in (G if m in ('GSP','Pearson') else D):
        errs=[]
        for s in seeds:
            try:records.append(dict(method=m,case=c,seed=s,**fit(m,c,s)))
            except Exception as e:errs.append(type(e).__name__)
        fail.append((m,c,len(seeds),len(errs),'|'.join(sorted(set(errs)))))
for c in G:
    x,truth,dirs=generate(seeds[0],c);fits=[];errs=[]
    for b in range(20):
        k=seeds[0]+100000+b;r=np.random.default_rng(k)
        try:fits.append(gsp(x[r.integers(500,size=500)],k))
        except Exception as e:errs.append(type(e).__name__)
    fail.append(('bootstrap',c,20,len(errs),'|'.join(sorted(set(errs)))))
    for i,j in pairs:
        adj=sum((i,j) in sk for sk,a in fits);fw=sum((i,j) in a for sk,a in fits);rv=sum((j,i) in a for sk,a in fits)
        stability.append(dict(case=c,i=i,j=j,valid=len(fits),true_adj=int((i,j) in truth),true_dir=int((i,j) in dirs)-int((j,i) in dirs),selected=adj,frequency=adj/len(fits) if fits else np.nan,forward_given_adj=fw/adj if adj else np.nan,reverse_given_adj=rv/adj if adj else np.nan,unresolved=adj-fw-rv))
failed=pd.DataFrame(fail,columns='method case attempts failed errors'.split())
save('fit_status',failed);save('edge_stability',stability)
d=pd.DataFrame(records);g=d.groupby(['method','case']);z=g.mean(numeric_only=True).drop(columns='seed')
z['n']=g.size();z['shd_mcse']=g.shd.sem();z['fp_mcse']=g.any_fp.sem();z['exact_mcse']=g.cpdag.sem()
z['precision']=z.tp/z.pred;z['recall']=z.tp/z.true;z['coverage']=z.arrows/z.pred;z['dir_error']=z.dir_wrong/z.arrows
z.loc[z.index.get_level_values(0)!='GSP',['coverage','arrows','dir_wrong','reverse']]=np.nan
save('calibration',z.reset_index())
assert not failed.failed.any(), 'Fit failures. Withhold downstream graph claims.'
contrasts=[]
for m,a,b,col in [('GSP','shortcut','cancel','cpdag'),('DCI','noise','null','any_fp'),('DCI','delete','latent_delete','tp'),('GSP','chain','weak','exact_sk')]:
    p=d[d.method==m].pivot(index='seed',columns='case',values=col);v=p[a]-p[b]
    assert v.notna().all() and len(v)==len(seeds)
    contrasts.append(dict(method=m,left=a,right=b,metric=col,n=len(v),difference=v.mean(),mcse=v.sem()))
save('contrasts',contrasts)
checks=dict(chain=bool(z.loc[('GSP','chain'),'cpdag']>=.75),empty=bool(z.loc[('GSP','empty'),'any_fp']<=.15),null=bool(z.loc[('DCI','null'),'any_fp']<=.15),deletion=bool(z.loc[('DCI','delete'),'recall']>=.75))
print(json.dumps(dict(checks=checks,calibrated=all(checks.values()))))
