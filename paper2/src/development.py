"""Development only. Targets mean one recorded active accession among 102 assays."""
from jump_replay import table,pilot
import pandas as pd
import numpy as np
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

def labels():
    a=table('annotation.csv').set_index('JUMP_ID',verify_integrity=True).iloc[:,:-1]
    assert a.shape==(17892,102)
    b=a=='1.0'
    assert b.values.sum()==24029 and (a=='0.0').values.sum()==44182
    return b.idxmax(axis=1)[b.sum(axis=1)==1]

def chemical(c):
    RDLogger.DisableLog('rdApp.*')
    fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    mol=[Chem.MolFromSmiles(s) for s in c.SMILES]
    assert all(mol)
    sc=np.array([MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mol])
    f=[fp.GetFingerprint(m) for m in mol]
    return sc,np.array([DataStructs.BulkTanimotoSimilarity(x,f) for x in f])

def cosine(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(norm>0)
    return (x/norm)@(x/norm).T

def run():
    meta,x=pilot('compound')
    a=table('compound.csv.gz').set_index('JCP2022').loc[meta.index]
    assert (a.InChIKey==meta.InChIKey).all()
    y=labels().reindex(a.index)
    use=y.notna()
    a,x,y=a[use],x[use],y[use].to_numpy()
    sc,t=chemical(a)
    m=cosine(x)
    k=a.InChIKey.str[:14].to_numpy()
    mask=k[:,None]!=k
    rows=[]
    for name,z in [('connectivity',mask),('scaffold',mask&(sc[:,None]!=sc)),('distant',mask&(sc[:,None]!=sc)&(t<.5))]:
        pos=(y[:,None]==y)&z
        ret=pos.any(1)
        assert z.any(1).all()
        def hit(s):
            top=z&(s==np.where(z,s,-np.inf).max(1)[:,None])
            h=(top&pos).sum(1)/top.sum(1)
            return h,pd.Series(h[ret]).groupby(y[ret]).mean().mean()
        a1,am=hit(t)
        b1,bm=hit(m)
        rows.append([name,len(y),len(set(y)),ret.sum(),len(set(y[ret])),(pos.sum(1)/z.sum(1)).sum(),
                     a1.sum(),b1.sum(),a1@b1,a1@(1-b1),b1@(1-a1),am,bm])
    pd.DataFrame(rows,columns='rule all labels retrievable recurrent uniform structure morphology both structure_only morphology_only macro_structure macro_morphology'.split()).to_csv('pilot_retrieval.csv',index=False)

def lincs():
    p=table('compound.csv.gz')
    d=pilot('compound')[0]
    rows=[]
    for acc in ['92742','70138']:
        def read(k,cols=None):
            from pathlib import Path
            return pd.read_csv(next(Path('inputs').glob('GSE'+acc+'*_'+k+'_info*.gz')),sep='\t',keep_default_na=False,dtype=str,usecols=cols)
        g=read('gene')
        s=read('sig')
        inst=read('inst')
        a=read('pert')
        chem=a[a.pert_type=='trt_cp']
        valid=chem[chem.inchi_key.str.fullmatch('[A-Z]{14}-[A-Z]{10}-[A-Z]')]
        k=set(valid.inchi_key)
        t=s[s.pert_id.isin(valid.loc[valid.inchi_key.isin(p.InChIKey),'pert_id'])]
        u=t.distil_id.str.split('|').explode()
        rows.append([acc,len(g),(g.pr_is_lm=='1').sum(),len(s),len(inst),len(chem),len(valid),len(k),
                     len(k&set(p.InChIKey)),len(k&set(d.InChIKey)),len(set(valid.inchi_key.str[:14])&set(p.InChIKey.str[:14])),
                     len(t),t.cell_id.nunique(),t.pert_itime.nunique(),t.pert_idose.nunique(),u.nunique(),u.isin(inst.inst_id).sum(),len(u),
                     (inst.pert_type=='ctl_vehicle').sum()])
    names='GSE genes landmark signatures instances chemicals valid keys jump pilot connectivity matched_signatures lines times doses distinct_instances resolved_links links vehicle'
    pd.DataFrame(rows,columns=names.split()).to_csv('context_coverage.csv',index=False)
if __name__=='__main__':
    run()
    lincs()
