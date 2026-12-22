"""Noncommercial historical development check. Corsello et al., doi:10.1038/nm.4306."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from jump_replay import table,pilot
from development import cosine,chemical

def source():
    def hub(k,pin):
        path=Path('follow')/f'repurposing_{k}_20200324.txt'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pin
        return pd.read_csv(path,sep='\t',skiprows=9,dtype=str,keep_default_na=False)
    d=hub('drugs','9c3a08b9d4369fe4257dc9aa763d682fc5ef6b7dd0615534bb44f92b48bc287b')
    s=hub('samples','3324dfac93d19ceaeafbe7d9e466127709328777cb2f6c5a465740cd327088e9')
    valid=s[s.InChIKey.str.fullmatch('[A-Z]{14}-[A-Z]{10}-[A-Z]')][['InChIKey','pert_iname']].drop_duplicates()
    c=table('compound.csv.gz')
    joined=valid.merge(d[['pert_iname','target']],on='pert_iname').merge(c,on='InChIKey')
    j=joined.drop_duplicates(['JCP2022','InChIKey','pert_iname','target'])
    m,x=pilot('compound')
    unambiguous=j[~j.JCP2022.duplicated(keep=False)]
    f=unambiguous.merge(m.reset_index()[['JCP2022','InChIKey']],on=['JCP2022','InChIKey'],validate='1:1')
    use=f.target.str.fullmatch('[A-Z0-9][A-Z0-9.-]*')
    a=f[use].reset_index(drop=True)
    rows=[]
    for k in ['BCL2','TLR2','TW-37','gossypol','lenalidomide','belzutifan']:
        def count(z):
            if k in ['TLR2','BCL2']:idx=z.target.str.split('|',regex=False).apply(lambda v:k in v)
            else:idx=z.pert_iname.str.lower()==k.lower()
            return z.loc[idx,'pert_iname'].nunique()
        rows.append([k,*[count(z) for z in (d,j,unambiguous,f,a)]])
    pd.DataFrame(rows,columns='comparator hub joined unique_tuple filtered single_string'.split()).to_csv('hub_coverage.csv',index=False)
    print('source counts',len(d),len(s),len(valid),len(j),len(unambiguous),len(f),len(a),a.target.nunique())
    return a,m,x,f

def run():
    a,m,x,f=source()
    rows=[]
    both=[f.loc[f.pert_iname.str.lower()==k,'JCP2022'] for k in ['tw-37','gossypol']]
    assert all(len(i)==1 for i in both)
    u,v=[m.index.get_loc(i.iloc[0]) for i in both]
    assert (np.linalg.norm(x,axis=1)>0).all()
    normalized=x/np.linalg.norm(x,axis=1,keepdims=True)
    for i,j in [(u,v),(v,u)]:
        z=normalized@normalized[i]
        z[i]=-np.inf
        rows.append([len(z)-1,1+(z>z[j]).sum(),(z>=z[j]).sum(),z[j]])
    pd.DataFrame(rows,columns='gallery first_rank last_rank cosine'.split()).to_csv('hub_ranks.csv',index=False)
    sc,t=chemical(a)
    prof=cosine(x[m.index.get_indexer(a.JCP2022)])
    y=a.target.values
    distinct=lambda k:k[:,None]!=k
    mask=distinct(a.InChIKey.str[:14].values)&distinct(a.pert_iname.values)
    rows=[]
    for rule,z in [('identity',mask),('scaffold',mask&distinct(sc)),('distant',mask&distinct(sc)&(t<.5))]:
        pos=z&(y[:,None]==y)
        r=pos.any(1)
        assert z.any(1).all()
        def hit(v):
            first=z&(v==np.where(z,v,-np.inf).max(1)[:,None])
            h=(first&pos).sum(1)/first.sum(1)
            return h,pd.Series(h[r]).groupby(y[r]).mean().mean()
        h,hm=hit(t)
        b,bm=hit(prof)
        rows.append([rule,len(y),len(set(y)),r.sum(),len(set(y[r])),(pos.sum(1)/z.sum(1)).sum(),
                    h.sum(),b.sum(),h@b,h@(1-b),b@(1-h),hm,bm])
    names='rule all labels retrievable targets uniform structure morphology both structure_only morphology_only macro_structure macro_morphology'
    pd.DataFrame(rows,columns=names.split()).to_csv('hub_retrieval.csv',index=False)
if __name__=='__main__':run()
