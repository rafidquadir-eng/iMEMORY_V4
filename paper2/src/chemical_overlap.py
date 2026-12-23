"""Retrospective catalogue study and measured-pair reanalysis."""
import argparse,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from jump_replay import table,pilot,layout
from development import labels

def chance(n,r):
    if not 0<=r<=n:raise ValueError('invalid counts')
    if r==0:return np.nan
    if n==1:return 1.
    h=sum(1/i for i in range(1,n+1))
    return (h+(r-1)*(n-h)/(n-1))/n

def flow(out):
    RDLogger.DisableLog('rdApp.*')
    c=table('compound.csv.gz').set_index('JCP2022',verify_integrity=True)
    old=pilot('compound')[0]
    used=pd.read_csv('private_split.csv',dtype=str)
    locked=set(used[used.role.isin(['test','gallery','val'])].JCP2022)
    assert len(locked)==308
    union=set();rows=[]
    for acc in ['92742','70138']:
        read=lambda k:pd.read_csv(next(Path('inputs').glob('GSE'+acc+'*_'+k+'_info*.gz')),sep='\t',dtype=str,keep_default_na=False)
        a=read('pert');s=read('sig')
        a=a[(a.pert_type=='trt_cp')&a.inchi_key.str.fullmatch('[A-Z]{14}-[A-Z]{10}-[A-Z]')][['pert_id','inchi_key']].drop_duplicates()
        assert a.pert_id.is_unique and s.sig_id.is_unique
        v=s[s.pert_type=='trt_cp'].merge(a,on='pert_id',validate='m:1')
        q=v[v.inchi_key.isin(c.InChIKey)]
        keys=set(q.inchi_key)
        rows.append([acc,len(keys),len(q),q.cell_id.nunique(),q.pert_itime.nunique(),q.pert_idose.nunique(),
          (q.cell_id.str.upper().str.replace('-','')=='U2OS').sum(),len(keys&set(c.loc[list(locked)].InChIKey)),
          len(set(v.inchi_key.str[:14])&set(c.InChIKey.str[:14]))])
        union|=keys
    pd.DataFrame(rows,columns='release exact signatures lines times doses U2OS locked connectivity'.split()).to_csv(out/'chemical_flow.csv',index=False)
    w=layout()
    w=w[(w.PlateType=='COMPOUND')&~w.JCP2022.isin(table('controls.csv').JCP2022)]
    ids=c[c.InChIKey.isin(union)]
    src=w.groupby('JCP2022').Source.nunique()
    mult=ids[src.reindex(ids.index).fillna(0)>=2]
    def sc(i):
        m=Chem.MolFromSmiles(c.at[i,'SMILES'])
        return MurckoScaffoldSmiles(mol=m) if m else None
    exposed=set(old.index)|locked
    history=list(map(sc,exposed))
    first=set(c.loc[list(exposed)].InChIKey.str[:14])
    clean={i:sc(i) for i in mult.index if c.at[i,'InChIKey'][:14] not in first}
    oldsc=set(history)
    filtered={i:a for i,a in clean.items() if a and a not in oldsc}
    ann=labels().reindex(list(filtered)).dropna()
    families=pd.Series(filtered).loc[ann.index].groupby(ann).nunique()
    row=[len(union),len(ids),len(mult),len(filtered),len(ann),len(families),(families>=2).sum(),
         history.count(None),len(set(filtered)&set(used.JCP2022)),w.JCP2022.isin(mult.index).sum()]
    cols='union jump multisite chemistry single labels recurrent missing_prior extra_plate_exposure multisite_wells'
    pd.DataFrame([row],columns=cols.split()).to_csv(out/'scaffold_flow.csv',index=False)
    p=Path('mito.parquet')
    assert hashlib.md5(p.read_bytes()).hexdigest()=='6c86f7ad63836ca2c662744fe013e54d'
    m=pd.read_parquet(p)
    keys={Chem.MolToInchiKey(a) for s in m.smiles.dropna() if (a:=Chem.MolFromSmiles(s)) is not None}
    match=c[c.InChIKey.isin(keys)]
    row=[len(m),len(keys),len(match),len(keys&union),w.JCP2022.isin(match.index).sum(),len(set(match.index)&locked)]
    pd.DataFrame([row],columns='rows keys jump common wells locked'.split()).to_csv(out/'toxicity_coverage.csv',index=False)

def measured(out):
    z=np.load('blind.npz')
    y=labels()
    g=y.loc[z['gallery']].values
    t=y.loc[z['test']].values
    v=table('annotation.csv').set_index('JUMP_ID').loc[z['gallery'],t].T.replace('',np.nan).astype(float).values
    coverage=[]
    for k in sorted(set(t)):
        a=v[t==k][0]
        coverage.append([(t==k).sum(),(a==1).sum(),(a==0).sum(),np.isnan(a).sum()])
    pd.DataFrame(sorted(coverage),columns='queries active inactive unknown'.split()).to_csv(out/'assay_coverage.csv',index=False)
    from scipy.stats import rankdata
    s,m=z['test_structure'],z['test_morphology']
    rows=[]
    for scope,target in [('old',(g[None,:]==t[:,None]).astype(float)),('measured',v)]:
        use=np.isfinite(target)
        n=use.sum(1);r=np.nansum(target,1)
        good=(r>0)&((n>r) if scope=='measured' else True)
        if scope=='measured':good&=(r>=10)&(n-r>=10)
        group=lambda a:pd.Series(a[good]).groupby(t[good]).mean()
        rand=group(np.array([chance(int(i),int(j)) for i,j in zip(n,r)])).mean()
        for name in ['structure','morphology','fusion','frequency','activity']:
            values=[]
            for seed in range(43):
                order=np.arange(len(g)) if seed==0 else np.random.default_rng(seed).permutation(len(g))
                a,b=s[:,order],m[:,order]
                f=-(rankdata(-a,axis=1,method='ordinal')+rankdata(-b,axis=1,method='ordinal'))
                freq=np.array([(g==k).sum() for k in g[order]])
                sim=dict(structure=a,morphology=b,fusion=f,frequency=np.broadcast_to(freq,a.shape),activity=z['test_activity'][:,order])[name]
                rank=np.argsort(-np.where(use[:,order],sim,-np.inf),axis=1,kind='stable')
                h=np.take_along_axis(target[:,order],rank,axis=1)==1
                ap=(h*h.cumsum(1)/np.arange(1,len(g)+1)).sum(1)/r.clip(1)
                groups=group(ap)
                values.append(groups.mean())
                if seed==0:
                    loo=(groups.sum()-groups)/(len(groups)-1)
                    record=[scope,name,len(t),good.sum(),len(groups),rand,groups.mean(),loo.min(),loo.max(),
                        h[good,0].mean(),(h[good,:5].sum(1)/r[good]).mean(),h[good,:5].mean(),
                        np.isnan(v[np.arange(len(t)),sim.argmax(1)]).mean()]
            rows.append(record+[min(values),max(values)])
    cols='scope method queries eligible labels random macro_AP loo_min loo_max top1 recall5 precision5 raw_top_unknown tie_low tie_high'
    pd.DataFrame(rows,columns=cols.split()).to_csv(out/'retrieval.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    out=p.parse_args().output
    out.mkdir()
    flow(out);measured(out)
