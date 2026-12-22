"""Blind group and support ledger."""
import pandas as pd
from jump_replay import table,layout,pilot
from development import labels
from plates import choose
from rdkit.Chem.Scaffolds import MurckoScaffold as ms
from rdkit import Chem,RDLogger

def cohort():
    m=layout()
    c=table('compound.csv.gz').set_index('JCP2022')
    ctrl=table('controls.csv')
    old=pilot('compound')[0].index
    seen=set(c.loc[old].InChIKey.str[:14])
    RDLogger.DisableLog('rdApp.*')
    def sc(i):
        mol=Chem.MolFromSmiles(c.at[i,'SMILES'])
        if mol is None:return None
        return ms.MurckoScaffoldSmiles(mol=mol)
    oldsc=list(map(sc,old))
    print("unknown pilot scaffold",oldsc.count(None))
    known=set(oldsc)|{None}
    eligible=set(labels().index)
    rows=[]
    parts=[]
    for j,(s,b,p) in enumerate(choose()):
        d=m[(m.Source==s)&(m.Plate==p)].copy()
        d['plate_order']=j
        d['vehicle']=d.JCP2022.isin(ctrl.loc[(ctrl.modality=='compound')&(ctrl.pert_type=='negcon'),'JCP2022'])
        d['role']='unused'
        assert d.vehicle.sum()>=4
        if j%2==0:
            left=set(d.JCP2022).intersection(eligible)-set(ctrl.JCP2022)
            unique=sorted(i for i in left if c.at[i,'InChIKey'][:14] not in seen)
            fresh=[i for i in unique if sc(i) not in known]
            keep=[]
            for i in fresh:
                k=c.at[i,'InChIKey'][:14]
                if k not in seen:
                    keep.append(i)
                    seen.add(k)
            known.update(map(sc,keep))
            role=['gallery']*3+['val','test']
            d.loc[d.JCP2022.isin(keep),'role']=role[j//2]
        else:
            assert set(keep)<=set(d.JCP2022)
            d.loc[d.JCP2022.isin(keep),'role']='repeat'
        rows.append([j,s,len(d),d.vehicle.sum(),len(left),len(unique),len(fresh),len(keep)])
        parts.append(d)
    pd.DataFrame(rows,columns='plate source wells dmso annotated new_connectivity new_scaffold selected'.split()).to_csv('assay_flow.csv',index=False)
    pd.concat(parts).to_csv('private_split.csv',index=False)
if __name__=='__main__':cohort()
