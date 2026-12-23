"""Parse Biosciences 20260203 CC BY-NC 4.0. One PBS-only arithmetic check."""
import argparse,hashlib,io
from pathlib import Path
import h5py,numpy as np,pandas as pd
from library_audit import sparse
from parse_subset import archive

def run(out):
    r,z,p=archive()
    r.limit=max(0,(140<<20)-sum(i.stat().st_size for i in r.root.iterdir() if i.is_file()))
    prior={v[0].filename for v in p}
    choices=[i for i in z.infolist() if len(Path(i.filename).parts)==2 and
             Path(i.filename).name.startswith('pbulk_') and i.filename.endswith('_PBS.h5ad') and
             i.filename not in prior and i.file_size<80<<20 and i.compress_size<30<<20]
    key=lambda i:hashlib.sha256(('qc42'+i.filename).encode()).digest()
    chosen=min(choices,key=key)
    def sums(i):
        with h5py.File(io.BytesIO(z.read(i)),'r') as f:
            x=f['X']
            assert x.attrs['encoding-type']=='csr_matrix'
            mat=sparse(x['data'][:],x['indices'][:],x['indptr'][:],x.attrs['shape'])
            g=f['var/_index'][:]
            assert len(set(g))==len(g)==mat.shape[1]
            supplied=f['obs/psbulk_counts'][:]
            total=np.asarray(mat.astype('int64').sum(1)).ravel()
            assert total.shape==supplied.shape and (total>0).all() and np.isfinite(supplied).all()
            return g,total,supplied
    ref,_,_=sums(p[0][0])
    g,n,t=sums(chosen)
    assert np.array_equal(ref,g)
    df=pd.DataFrame(dict(above=n>2**24,disagree=n!=t,after_cast=n.astype('float32')!=t))
    df.groupby('above').agg(rows=('disagree','size'),disagree=('disagree','sum'),after_cast=('after_cast','sum')).to_csv(out,mode='x')
    print('PBS only, eligible control files, fresh bytes',len(choices),r.total)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
