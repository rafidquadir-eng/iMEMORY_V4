"""Run from directory with both pinned files. Writes aggregate stdout only."""
from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
print('view,rows,controls,features,dose_rows,finite,eligible,min_fields,max_fields,common_all')
for cp in [True,False]:
    name,h=('cp_normalized_variable_selected','5468813f6223490ed9fd5c31d3af4f0f67c0ad96a6a6bc3033a4e5603b790b51') if cp else ('l1k','2a61f399e9fea382a0ae4f8f517f2c689182a695fdda2e5a5844768de92af411')
    p=Path('replicate_level_'+name+'.csv.gz')
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=h:raise ValueError('wrong input')
    plate,dose,key=('Metadata_Plate','Metadata_dose_recode','Metadata_pert_id') if cp else ('rna_plate','pert_dose','pert_id')
    cols=pd.read_csv(p,nrows=0).columns
    feats=[c for c in cols if c.startswith(('Cells_','Nuclei_','Cytoplasm_'))] if cp else [c for c in cols if c.endswith('_at')]
    d=pd.read_csv(p,usecols=feats+[plate,dose,key,'pert_type','control_type'],low_memory=False)
    ctr=d.control_type.eq('negcon')
    neg=d.loc[ctr].groupby(plate)[feats].median()
    a=d[d.pert_type.eq('trt')&d[dose].eq(3.33 if cp else 3.33333)]
    mask=np.isfinite(a[feats].to_numpy()-neg.loc[a[plate]].to_numpy())
    complete=mask.all(1)
    keep=a[complete].groupby(key).size().ge(2).sum()
    print('cp' if cp else 'l1k',len(d),ctr.sum(),len(feats),len(a),complete.sum(),keep,
          mask.sum(1).min(),mask.sum(1).max(),np.isfinite(d[feats].values).all(0).sum(),sep=',')
