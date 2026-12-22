"""Pinned range reads of public, non-donor CD4 summary statistics. Keep all outputs private."""
import sys,hashlib,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
import pandas as pd
import h5py
from ranges import Reader
URL='https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data/GWCD4i.DE_stats.h5ad'
ETAG='"c9ff52fcc6d6ce8a387a76dc757a5b97-2002"'
def design():
    r=Reader(URL,'cache')
    assert r.tag==ETAG and r.size==16786240107
    with h5py.File(r,'r') as f:
        def read(key):
            s=f[key]
            if isinstance(s,h5py.Dataset):return s.asstr()[:].astype(str)
            a=s['codes'][:]
            assert a.min()>=0
            return s['categories'].asstr()[:][a].astype(str)
        t,c,g=map(read,['obs/target_contrast','obs/culture_condition','var/gene_ids'])
        for k in ['lfcSE','log_fc','zscore']:
            u=f['layers'][k]
            assert u.shape==(33983,10282) and u.chunks is None and u.dtype=='<f8'
            print(k,u.id.get_offset())
    h=pd.read_csv('inputs/hgnc.tsv',sep='\t',dtype=str,keep_default_na=False)
    h=h[(h.gene_group_id!='')&(h.ensembl_gene_id!='')].set_index('ensembl_gene_id')
    h=h[~h.index.duplicated(keep=False)]
    levels=sorted(set(c))
    common=set.intersection(*(set(t[c==a]) for a in levels))&set(h.index)
    ids=sorted(common,key=lambda a:hashlib.sha256(('42'+a).encode()).digest())[:128]
    lookup={k:j for j,k in enumerate(zip(t,c))}
    rows=np.array([[lookup[i,a] for i in ids] for a in levels])
    assert len(lookup)==len(t) and len(set(g))==len(g) and rows.shape==(3,128)
    x=h.loc[ids].gene_group_id.str.get_dummies('|').values.astype(float)
    print(len(common),x.shape,levels)
    np.savez('panel.npz',x=x,ids=ids,g=g,rows=rows)

def acquire(role):
    ix=np.load('panel.npz')['rows'][:,slice(96) if role=='train' else slice(96,None)]
    folder=Path(role)
    folder.mkdir(exist_ok=True)
    def fetch(row):
        for off in (8400321923,5605016275):
            dest=folder/f'{row}-{off}'
            a=off+int(row)*82256
            if dest.exists():
                assert dest.stat().st_size==82256
                continue
            req=Request(URL,headers={'If-Match':ETAG,'Range':f'bytes={a}-{a+82255}'})
            for trial in range(3):
                try:
                    with urlopen(req,timeout=40) as r:
                        assert r.status==206 and r.headers['ETag']==ETAG
                        assert r.headers['Content-Range']==f'bytes {a}-{a+82255}/16786240107'
                        b=r.read(82257)
                        assert len(b)==82256
                        dest.write_bytes(b)
                        break
                except OSError:
                    if trial==2:raise
                    time.sleep(2)
    with ThreadPoolExecutor(4) as workers:list(workers.map(fetch,ix.ravel()))
if __name__=='__main__':
    if sys.argv[1]=='design':design()
    else:
        assert sys.argv[1] in ['train','test']
        acquire(sys.argv[1])
