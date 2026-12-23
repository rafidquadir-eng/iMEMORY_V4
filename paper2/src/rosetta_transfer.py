"""A549 cross-assay transfer only. Aggregate output. No disease or target labels."""
from pathlib import Path
import hashlib,sys
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.model_selection import GroupKFold
from scipy.sparse.csgraph import connected_components

def check(x):
    if not x:raise ValueError('profile eligibility or numerical check failed')

def source(root,cp):
    name,h=('cp_normalized_variable_selected','5468813f6223490ed9fd5c31d3af4f0f67c0ad96a6a6bc3033a4e5603b790b51') if cp else ('l1k','2a61f399e9fea382a0ae4f8f517f2c689182a695fdda2e5a5844768de92af411')
    p=root/('replicate_level_'+name+'.csv.gz')
    with p.open('rb') as f:check(hashlib.file_digest(f,'sha256').hexdigest()==h)
    cols=pd.read_csv(p,nrows=0).columns
    feats=[c for c in cols if c.startswith(('Cells_','Nuclei_','Cytoplasm_'))] if cp else [c for c in cols if c.endswith('_at')]
    check(cp or len(feats)==978)
    keys='Metadata_Plate Metadata_Well Metadata_pert_id Metadata_pert_id_dose Metadata_InChIKey14 Metadata_dose_recode Metadata_cell_id' if cp else 'rna_plate rna_well pert_id pert_id_dose x_smiles pert_dose cell_id'
    d=pd.read_csv(p,low_memory=False,usecols=feats+keys.split()+['pert_type','control_type'])
    d=d.rename(columns=dict(zip(keys.split(),'plate well id dose_id chem dose cell'.split(),strict=True)))
    check(d.cell.eq('A549').all() and not d.duplicated(['plate','well']).any())
    if cp:
        feats=[k for k in feats if np.isfinite(d[k].values).all()]
        check(len(feats)==58)
    ctr=d.control_type.eq('negcon')
    neg=d.loc[ctr].groupby('plate')[feats].median()
    use=d.pert_type.eq('trt')&d.dose.eq(3.33 if cp else 3.33333)
    a=d.loc[use].copy()
    check(not ctr[use].any() and a.plate.isin(neg.index).all())
    values=a[feats].to_numpy()-neg.loc[a.plate].to_numpy()
    finite=np.isfinite(values).all(1)
    g=a.loc[finite].groupby('id',sort=True)
    mat=pd.DataFrame(values[finite],index=a.loc[finite,'id']).groupby(level=0).median()
    table=g.agg(dict(plate=frozenset,well=tuple,chem='first',dose_id='first'))
    ok=(g.size()>=2)&g.chem.nunique().eq(1)&g.dose_id.nunique().eq(1)
    return table[ok],mat,[len(d),int(ctr.sum()),len(feats),len(a),int(finite.sum()),len(table[ok])]

def groups(bits,keys,scaff):
    n=len(bits)
    links=np.eye(n,dtype=bool)
    for i in range(1,n):
        sims=DataStructs.BulkTanimotoSimilarity(bits[i],bits[:i])
        for j,t in enumerate(sims):
            links[i,j]=t>=.7 or keys[i]==keys[j] or bool(scaff[i] and scaff[i]==scaff[j])
    labels=connected_components(links,directed=False)[1]
    return np.array([np.flatnonzero(labels==v)[0] for v in labels])

def prepare(root):
    RDLogger.DisableLog('rdApp.*')
    c,x,xc=source(root,True)
    l,y,yc=source(root,False)
    pairs=c.join(l,lsuffix='_c',rsuffix='_l',how='inner').sort_index()
    pairs=pairs[pairs.dose_id_c==pairs.dose_id_l]
    keep=[];bits=[];keys=[];scaff=[]
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    for k,row in pairs.iterrows():
        sm=row.chem_l
        if '.' in sm:continue
        m=Chem.MolFromSmiles(sm)
        if m is None:continue
        key=Chem.MolToInchiKey(m)
        if len(key)!=27 or key[:14]!=row.chem_c:continue
        keep.append(k)
        bits.append(gen.GetFingerprint(m))
        keys.append(key[:14])
        scaff.append(MurckoScaffoldSmiles(mol=m))
    a=pairs.loc[keep]
    z=groups(bits,keys,scaff)
    well=[]
    for view in [a.well_c,a.well_l]:
        vocabulary=sorted(set().union(*view))
        well.append(np.array([[v.count(k)/len(v) for k in vocabulary] for v in view]))
    return (x.loc[keep].values,y.loc[keep].values,np.array(bits,dtype=float),np.column_stack(well),
            a.plate_c.to_list(),a.plate_l.to_list(),z,xc,yc,len(pairs),len(set(keys)))

def splits(z,c,l,strict):
    for tr,te in GroupKFold(5,shuffle=True,random_state=325).split(z,groups=z):
        check(not set(z[tr])&set(z[te]))
        for plate in (c,l):
            used=set().union(*(plate[j] for j in te))
            if strict:tr=np.array([i for i in tr if not used&plate[i]],int)
        yield tr,te

def center(x,tr,scale=True):
    s=x[tr].std(0) if scale else np.ones(x.shape[1])
    return (x-x[tr].mean(0))/np.where(s>1e-10,s,1.)

def losses(x,y,b,w,tr,te):
    rng=np.random.default_rng(325)
    check(not set(tr)&set(te) and len(tr)>=6)
    a=center(x,tr)
    t=center(y,tr)
    def kernel(v):
        k=v@v[tr].T
        scale=np.trace(k[tr])/len(tr)
        check(scale>0)
        return k/scale
    s=kernel(center(b,tr,False))
    m=kernel(a)
    d=a.copy()
    d[tr]=a[rng.permutation(tr)]
    dot=b@b[tr].T
    sim=dot/(b.sum(1)[:,None]+b[tr].sum(1)-dot).clip(1)
    def graph(q):
        q[tr,np.arange(len(tr))]=-1
        ix=tr[np.argsort(-q,axis=1,kind='stable')[:,:5]]
        check(not (ix==np.arange(len(a))[:,None]).any() and not np.isin(ix,te).any())
        return kernel(center(a+a[ix].mean(1),tr,False))
    models=dict(structure=s,cp=m,fusion=(m+s)/2,duplicate=(s+s)/2,shuffled=(kernel(d)+s)/2,
                well=kernel(center(w,tr,False)),graph=(s+graph(sim))/2,random=(s+graph(rng.random(sim.shape)))/2)
    res={'mean':(t[te]**2).mean(1)}
    for name,k in models.items():
        pred=k[te]@np.linalg.solve(k[tr]+np.eye(len(tr)),t[tr])
        res[name]=np.square(t[te]-pred).mean(1)
    return pd.DataFrame(res,index=te)

def summarize(d,z):
    check(np.array_equal(d.index,np.arange(len(z))) and np.isfinite(d.values).all())
    g=d.groupby(z).sum()
    idx=np.random.default_rng(871).integers(0,len(g),size=(2000,len(g)))
    summary=d.mean().to_frame('mse')
    for k in ['mean','structure','fusion']:
        baseline=g[k].values[idx].sum(1)
        summary[k+'_gain']=1-d.mean()/d[k].mean()
        summary[k+'_lo'],summary[k+'_hi']=np.array([np.quantile(
            1-g[j].values[idx].sum(1)/baseline,[.025,.975]) for j in d]).T
    return summary

def run(root,out):
    out.mkdir(mode=0o700)
    x,y,b,w,c,l,z,xc,yc,n,unique=prepare(root)
    pd.DataFrame([['cp',*xc,n,len(x),unique,len(set(z))],['l1k',*yc,n,len(x),unique,len(set(z))]],
        columns='view rows controls features dose_rows finite eligible paired retained connectivity components'.split()).to_csv(out/'profile_counts.csv',index=False)
    check(len(set(z))>=5)
    support=[]
    for strict in [True,False]:
        folds=list(splits(z,c,l,strict))
        support.extend([strict,i,len(tr),len(te)] for i,(tr,te) in enumerate(folds))
        if all(len(tr)>=50 and len(te)>=10 for tr,te in folds):
            d=pd.concat([losses(x,y,b,w,tr,te) for tr,te in folds]).sort_index()
            summarize(d,z).to_csv(out/('strict.csv' if strict else 'shared_plate.csv'),index_label='model')
    pd.DataFrame(support,columns=['purge_plates','fold','train','test']).to_csv(out/'plate_gate.csv',index=False)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
