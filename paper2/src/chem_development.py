"""Exposed JUMP development only. Data attribution JUMP, ChEMBL 33 CC BY-SA 3.0."""
import argparse,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
RDLogger.DisableLog('rdApp.*')

def check(ok):
    if not ok: raise ValueError('development contract')

def sources(root,manifest):
    files={}
    for line in manifest.read_text().splitlines():
        h,name=line.split()
        if name.startswith(('compound','plate','well','gallery','controls','annotation')) or '_pert_info' in name or '_sig_info' in name:
            check(Path(name).name==name)
            p=root/'inputs'/name
            with p.open('rb') as f:check(hashlib.file_digest(f,'sha256').hexdigest()==h)
            files[name]=p
    def table(k):
        v=pd.read_csv(files[k],dtype=str,keep_default_na=False)
        v.columns=v.columns.str.removeprefix('Metadata_')
        return v
    a=table('annotation.csv').set_index('JUMP_ID',verify_integrity=True).iloc[:,:-1]
    check(a.shape==(17892,102) and a.columns.is_unique and a.isin(['1.0','0.0','']).all().all())
    a=a.replace('',np.nan).astype(float)
    c=table('compound.csv.gz').set_index('JCP2022',verify_integrity=True)
    controls=table('controls.csv')
    w=table('well.csv.gz').merge(table('plate.csv.gz'),on=['Source','Plate'],validate='m:1')
    check(not w.duplicated(['Source','Plate','Well']).any())
    p=next(v for k,v in files.items() if k.startswith('compound_') and k.endswith('.gct'))
    with p.open() as stream:
        header=[next(stream).rstrip().split('\t') for _ in range(11)]
        old=next(row[2:] for row in header if row[0]=='JCP2022')
    check(len(set(old))==6149)
    with np.load(root/'blind.npz',allow_pickle=False) as d:
        g,v,t=[d[k] for k in ('gallery','val','test')]
        check((len(g),len(v),len(t))==(200,57,51) and np.array_equal(t,d['same']))
        locked=np.r_[g,v,t]
        check(len(set(locked))==308)
    return files,c,a,w,controls,old,g,v,t

def scaffold(s):
    m=Chem.MolFromSmiles(s)
    return MurckoScaffoldSmiles(mol=m) if m else None

def overlap(files,c,a,w,controls,old,g,v,t):
    locked=np.r_[g,v,t]
    union=set()
    flows=[]
    for code in ['92742','70138']:
        def read(k,cols):
            p=next(p for name,p in files.items() if name.startswith('GSE'+code) and '_'+k+'_info' in name)
            return pd.read_csv(p,sep='\t',dtype=str,usecols=cols.split(),keep_default_na=False)
        p=read('pert','pert_id pert_type inchi_key')
        s=read('sig','sig_id pert_id pert_type cell_id')
        p=p[(p.pert_type=='trt_cp')&p.inchi_key.str.fullmatch('[A-Z]{14}-[A-Z]{10}-[A-Z]')].drop_duplicates()
        check(s.sig_id.is_unique)
        hits=s[s.pert_type=='trt_cp'].merge(p,on='pert_id',validate='m:1')
        hits=hits[hits.inchi_key.isin(c.InChIKey)]
        keys=set(hits.inchi_key)
        union|=keys
        flows.append([code,len(keys),len(hits),len(keys&set(c.loc[locked].InChIKey)),hits.cell_id.str.upper().str.replace('-','').eq('U2OS').sum()])
    m=w[(w.PlateType=='COMPOUND')&~w.JCP2022.isin(controls.JCP2022)]
    mult=m.groupby('JCP2022').Source.nunique()
    pool=c[c.InChIKey.isin(union)]
    multi=pool.loc[mult.reindex(pool.index).fillna(0)>=2]
    known=c.loc[list(set(old)|set(locked))]
    scaff=set(known.SMILES.map(scaffold))
    novel=multi[~multi.InChIKey.str[:14].isin(known.InChIKey.str[:14])]
    sc=novel.SMILES.map(scaffold)
    sc=sc[sc.notna()&(sc!='')&~sc.isin(scaff)]
    single=a.reindex(sc.index).eq(1)
    labels=single[single.sum(1)==1].idxmax(1)
    support=sc.loc[labels.index].groupby(labels).nunique()
    summary=[len(union),len(multi),len(sc),len(labels),sum(support>=2)]
    check(summary==[1693,1134,669,101,17])
    return flows,summary,dict(overlap=pool.index,multisite=multi.index,clean=sc.index,single=labels.index)

def gate(a,sets):
    rows=[]
    for k,s in sets.items():
        y=a.reindex(s).values
        p=(y==1).sum(0)
        n=(y==0).sum(0)
        ok=(p>=10)&(n>=10)
        rows.append([k,len(s),np.isfinite(y).any(1).sum(),p.sum(),n.sum(),np.isnan(y).sum(),ok.sum(),sum(ok&(p>10)),sum(ok&(p>10)&(n>10))])
    return pd.DataFrame(rows,columns='pool compounds measured positive negative unknown eligible spare_positive spare_both'.split())

def profiles(files,w,controls,sets):
    keys=['Source','Plate','Well']
    raw=['Metadata_'+k for k in keys]
    neg=controls.loc[(controls.modality=='compound')&(controls.pert_type=='negcon'),'JCP2022']
    values=[];columns=None
    for index,(wanted,plates) in enumerate(zip(sets,[(0,2,4),(9,),(8,)])):
        batches=[];masks=[]
        for i in plates:
            path=files[f'gallery{i}.parquet']
            header=pd.read_parquet(path,columns=raw)
            header.columns=keys
            check(len(header)==384 and not header.duplicated().any())
            selected=w[w.Plate.isin(header.Plate)&w.Source.isin(header.Source)]
            links=header.merge(selected,on=keys,validate='1:1')
            links=links[links.JCP2022.isin(neg)|links.JCP2022.isin(wanted)]
            a=pd.read_parquet(path,filters=[(raw[-1],'in',links.Well.tolist())])
            a=a.rename(columns=dict(zip(raw,keys)))
            feat=[c for c in a if c not in keys]
            if columns is None: columns=feat
            check(columns==feat and len(a)==len(links))
            v=links.merge(a,on=keys,validate='1:1')
            x=v[feat].to_numpy(float)
            ctrl=v.JCP2022.isin(neg).values
            check(ctrl.sum()==32)
            mu=np.nanmedian(x[ctrl],0)
            mad=np.nanmedian(abs(x[ctrl]-mu),0)
            good=np.isfinite(mad)&(mad>0)
            masks.append(good)
            z=np.zeros_like(x)
            z[:,good]=(x[:,good]-mu[good])/mad[good]
            z=np.nan_to_num(z,nan=0,posinf=0,neginf=0).clip(-5,5)
            batches.append(pd.DataFrame(z[~ctrl],index=v.JCP2022.values[~ctrl]))
        if index==0: common=np.logical_and.reduce(masks)
        profile=pd.concat(batches)
        check(len(profile)==len(wanted) and profile.index.is_unique)
        values.append(profile.loc[wanted].values[:,common])
    return values

def fingerprints(c):
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fs=[gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in c.SMILES]
    return np.array([DataStructs.BulkTanimotoSimilarity(f,fs) for f in fs])

def families(c,t):
    from scipy.sparse.csgraph import connected_components
    sc=c.SMILES.map(scaffold).values
    k=c.InChIKey.str[:14].values
    check(all(sc) and np.isfinite(t).all())
    edges=(t>=.70)|(k[:,None]==k)|(sc[:,None]==sc)
    return connected_components(edges,directed=False)[1]

def cosine(x):
    n=np.linalg.norm(x,axis=1,keepdims=True)
    check((n>0).all())
    return (x/n)@(x/n).T

def ap(y,v):
    """Tied thresholds, verified by direct comparison."""
    from sklearn.metrics import average_precision_score
    check(set(y)=={0.,1.} and np.isfinite(v).all())
    taken=v[None,:]>=v[y==1,None]
    value=(taken@y/taken.sum(1)).mean()
    check(abs(value-average_precision_score(y,v))<1e-12)
    return value

def historical(root,a,g,t):
    from scipy.stats import rankdata
    with np.load(root/'blind.npz',allow_pickle=False) as d:
        s,m=d['test_structure'],d['test_morphology']
    labels=a.loc[t].eq(1)
    check(labels.sum(1).eq(1).all())
    targets=labels.idxmax(1).values
    y=a.loc[g,targets].values.T
    mask=np.isfinite(y)
    ok=((y==1).sum(1)>=10)&((y==0).sum(1)>=10)
    fusion=-sum(rankdata(-v,axis=1,method='ordinal') for v in (s,m))
    rows=[]
    for name,v in [('structure',s),('morphology',m),('rank_fusion',fusion)]:
        scores=[]
        for i in np.flatnonzero(ok):
            use=np.flatnonzero(mask[i])
            ix=sorted(use,key=lambda k:-v[i,k])
            p=y[i,ix].cumsum()/np.arange(1,len(ix)+1)
            score=p[y[i,ix]==1].mean()
            order=np.argsort(-v[i,use],kind='stable')
            check(abs(score-ap(y[i,use][order],-np.arange(len(order))))<1e-12)
            scores.append(score)
        macro=pd.Series(scores).groupby(targets[ok]).mean()
        rows.append([name,len(y),sum(ok),len(macro),(y==1).sum(),(y==0).sum(),(~mask).sum(),macro.mean()])
    check(rows[0][1:7]==[51,27,4,1331,815,8054] and abs(rows[0][-1]-.5645365761288214)<1e-12)
    return pd.DataFrame(rows,columns='model queries eligible labels active inactive unknown macro_AP'.split())

def models(s,m,act,n):
    def norm(z):
        a=z-z[:n].mean(0)
        scale=np.sqrt((a[:n]**2).sum()/n)
        return a/max(scale,1e-12)
    def knn(z):
        a=z.copy()
        np.fill_diagonal(a[:n],-np.inf)
        r=np.argsort(-a,axis=1,kind='stable')[:,:5]
        b=np.zeros_like(a)
        np.put_along_axis(b,r,.2,axis=1)
        return b
    rng=np.random.default_rng(42)
    def scramble(b):
        z=b.copy()
        for lo,hi in ((0,n),(n,len(z))):
            ix=np.argwhere(b[lo:hi]>0)+[lo,0]
            stream=np.random.default_rng(42+lo)
            for i,j in stream.integers(len(ix),size=(10*len(ix),2)):
                (u,v),(r,t)=ix[[i,j]]
                if u==t or r==v or z[u,t] or z[r,v]:continue
                z[u,v]=z[r,t]=0
                z[u,t]=z[r,v]=.2
                ix[i,1],ix[j,1]=t,v
            check(np.allclose(z[lo:hi].sum(0),b[lo:hi].sum(0)))
        check(not z[:n].trace() and all(np.allclose(z.sum(k),b.sum(k)) for k in (0,1)))
        return z
    x,y=norm(s),norm(m)
    early=np.c_[x,y]/np.sqrt(2)
    u,v=knn(s),knn(m)
    def graph(u,v):
        return np.c_[early,norm(np.c_[u@x[:n],v@y[:n]])]/np.sqrt(2)
    return dict(morgan=x,morphology=y,activity=norm(act[:,None]),early=early,
                disabled=np.c_[early,early]/np.sqrt(2),graph=graph(u,v),
                rewired=graph(scramble(u),scramble(v)),shuffle=np.c_[x,y[np.r_[rng.permutation(n),n+rng.permutation(len(y)-n)]]]/np.sqrt(2))

def fit(f,y,mask,n):
    obs=np.flatnonzero(mask[:n])
    v=y[obs]
    check(np.isin(v,[0.,1.]).all() and min((v==1).sum(),(v==0).sum())>=10)
    out=dict(prevalence=np.full(len(y)-n,v.mean()))
    for name,z in f.items():
        x=z[obs]-z[obs].mean(0)
        q=z[n:]-z[obs].mean(0)
        out[name]=v.mean()+q@x.T@np.linalg.solve(x@x.T+np.eye(len(x)),v-v.mean())
    out['late']=(out['morgan']+out['morphology'])/2
    check(np.allclose(out['early'],out['disabled']))
    return out

def support(y,n):
    return ((y[:n]==1).sum(0)>=10)&((y[:n]==0).sum(0)>=10)&((y[n:]==1).sum(0)>0)&((y[n:]==0).sum(0)>0)

def evaluate(y,f,n):
    rows=[]
    for h in np.flatnonzero(support(y,n)):
        v=y[:,h]
        known=np.isfinite(v)
        pick=known[n:]
        scores=fit(f,v,known,n)
        for name,p in scores.items():
            obs=v[n:][pick]
            rows.append([name,len(obs),sum(obs),ap(obs,p[pick]),np.mean((p[pick].clip(0,1)-obs)**2)])
    if not rows:return []
    out=[]
    for name,t in pd.DataFrame(rows).groupby(0):
        scores=t[3].values
        loo=(scores.sum()-scores)/(len(scores)-1) if len(scores)>1 else [np.nan]
        out.append([name,len(scores),t[1].sum(),t[2].sum(),scores.mean(),t[4].mean(),min(loo),max(loo)])
    return out

def broad(a,c,ix,out):
    # Feasibility only. A qualifying holdout can require two disjoint chemical clusters.
    from itertools import combinations
    cohort=c.loc[ix]
    group=families(cohort,fingerprints(cohort))
    y=a.reindex(ix).to_numpy()
    ids=np.flatnonzero(((y==1).sum(0)>=10)&((y==0).sum(0)>=10))
    good=[]
    for j in ids:
        p=np.bincount(group[y[:,j]==1],minlength=len(ix))
        q=np.bincount(group[y[:,j]==0],minlength=len(ix))
        good.append(any(p.sum()-p[k].sum()>=10 and q.sum()-q[k].sum()>=10
            for i in np.flatnonzero(p) for h in np.flatnonzero(q) for k in [list({i,h})]))
    pairs=[]
    for i,j in combinations(ids,2):
        both=np.isfinite(y[:,[i,j]]).all(1)
        u,v=y[both,i]==1,y[both,j]==1
        if u.any() and v.any():
            pairs.append([(u&v).sum()/(u|v).sum(),(u&v).sum()/min(u.sum(),v.sum())])
    d=np.asarray(pairs)
    row=[len(ix),len(set(group)),len(ids),sum(good),len(ids)*(len(ids)-1)//2,len(pairs),*(d>=.9).sum(0)]
    cols='screened clusters labels split_possible pairs comparable jaccard_ge90 either_containment_ge90'
    pd.DataFrame([row],columns=cols.split()).to_csv(out/'broad_gate.csv',mode='x',index=False)

def main(root,manifest,out):
    parts=sources(root,manifest)
    files,c,a,w,controls,old,g,v,t=parts
    flows,summary,pools=overlap(*parts)
    broad(a,c,pools['clean'],out)
    historical(root,a,g,t).to_csv(out/'chemical_replay.csv',mode='x',index=False)
    x,b,d=profiles(files,w,controls,[g,t,t])
    data=c.loc[np.r_[g,t]]
    s=fingerprints(data)
    groups=families(data,s)
    g0=len(g)
    keep=~np.isin(groups[:g0],groups[g0:])
    labels=a.loc[data.index].values
    checks=[];scores=[]
    with np.load(root/'blind.npz',allow_pickle=False) as z:
        for role,q in [('test',b),('same',d)]:
            h=np.vstack([x,q])
            m=cosine(h)
            check(np.allclose(m[g0:,:g0],z[role+'_morphology'],rtol=0,atol=1e-10))
            check(np.allclose(s[g0:,:g0],z[role+'_structure'],rtol=0,atol=1e-10))
            for key,sel in [('scaffold',np.ones(g0,bool)),('cluster',keep)]:
                ids=np.r_[np.flatnonzero(sel),np.arange(g0,len(h))]
                n=sel.sum()
                def view(k):return k[np.ix_(ids,ids[:n])]
                f=models(view(s),view(m),np.linalg.norm(h[ids],axis=1),n)
                y=labels[ids]
                result=evaluate(y,f,n)
                checks.append([role,key,n,len(t),len(set(groups[ids[:n]])&set(groups[g0:])),len(set(groups[g0:])),support(y,n).sum(),view(s)[n:].max()])
                for r in result:scores.append([role,key,*r])
    pools.update(gallery=g,query=t,cluster_train=g[keep])
    gate(a,pools).to_csv(out/'label_support.csv',index=False,mode='x')
    for name,rows,cols in [
        ('chemical_coverage',flows,'release keys signatures overlap308 u2os'),
        ('pairing_checks',checks,'site gate train test shared_clusters query_clusters eligible max_tanimoto'),
        ('chemical_benchmark',scores,'site gate model labels measured_test_pairs positives macro_AP macro_brier_clipped omit_label_low omit_label_high')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/(name+'.csv'),index=False,mode='x')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','manifest','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    main(a.root,a.manifest,a.out)
