"""Bounded LINCS Phase I delta panel. No duplicate consensus or inferred features."""
from pathlib import Path
from urllib.request import urlopen
import gzip,hashlib,shutil
import h5py
name='GSE92742_Broad_LINCS_Level2_GEX_delta_n49216x978.gctx.gz'
def get():
    p=Path('inputs')/name
    if not p.exists():
        with urlopen('https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/'+name,timeout=90) as r:
            n=int(r.headers['Content-Length'])
            assert n<105<<20
            b=r.read(n+1)
            assert len(b)==n
            p.write_bytes(b)
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='d7b5dfb1c76ebf5ce20b295902906223b0aaef074dd37d6cdde2c576a54bc100'
    if not Path('delta.h5').exists():
        with gzip.open(p) as r,open('delta.h5','xb') as w:
            while chunk:=r.read(1<<20):
                w.write(chunk)
                assert w.tell()<=256<<20
if __name__=='__main__':get()

def qualify():
    import numpy as np
    import pandas as pd
    from jump_replay import table
    def read(k):
        return pd.read_csv(next(Path('inputs').glob('GSE92742*_'+k+'_info*.gz')),dtype=str,keep_default_na=False,sep='\t')
    with h5py.File('delta.h5','r') as f:
        ids=f['0/META/COL/id'].asstr()[:]
        genes=f['0/META/ROW/id'].asstr()[:]
        x=f['0/DATA/0/matrix']
        assert x.shape==(len(set(ids)),len(set(genes)))==(49216,978)
        missing=sum((~np.isfinite(x[i:i+512])).sum() for i in range(0,len(ids),512))
    g=read('gene')
    a=read('inst')
    v=a[a.inst_id.isin(ids)]
    p=read('pert')
    m=v.merge(p[['pert_id','inchi_key']],on='pert_id',how='left',validate='m:1')
    cp=m[m.pert_type=='trt_cp']
    keys=set(cp.inchi_key.dropna())&set(table('compound.csv.gz').InChIKey)
    keys={k for k in keys if len(k)==27}
    d=pd.read_csv('private_split.csv')
    h=table('compound.csv.gz')
    n=[len(keys&set(h[h.JCP2022.isin(d[d.role==role].JCP2022)].InChIKey)) for role in ['gallery','val','test']]
    rows=[len(ids),len(genes),len(set(genes)&set(g[g.pr_is_lm=='1'].pr_gene_id)),missing,len(v),
        (v.pert_type=='ctl_vehicle').sum(),len(cp),cp.cell_id.nunique(),cp.pert_time.nunique(),len(keys),*n]
    pd.DataFrame([rows],columns='instances genes current_landmarks missing mapped vehicle chemicals lines times jump_keys gallery val test'.split()).to_csv('delta_coverage.csv',index=False)
if __name__=='__main__':qualify()
