"""Range-bound Parse PBMC summary reader. No raw cells or identifier export."""
from pathlib import Path
from ranges import Reader
import io,zipfile,hashlib
import numpy as np
import h5py
from scipy.sparse import csr_matrix
def archive():
    url='https://parse-wget.s3.us-west-2.amazonaws.com/10m/pseudobulks_20260203.zip'
    r=Reader(url,'cache',bs=1<<20,limit=140<<20)
    assert r.size==6219160912 and r.tag=='"dbf70ac701313ed6c8ae833d0f2d1d20-742"'
    z=zipfile.ZipFile(r)
    maps=[]
    for k in ['CD14_Mono','B_cell']:
        pre='pbulk_'+k+'_'
        files={Path(i.filename).stem[len(pre):]:i for i in z.infolist() if len(Path(i.filename).parts)==2 and
               Path(i.filename).stem.startswith(pre) and i.filename.endswith('.h5ad')}
        assert len(files)==sum(len(Path(i.filename).parts)==2 and Path(i.filename).stem.startswith(pre) and i.filename.endswith('.h5ad') for i in z.infolist())
        maps.append(files)
    common=set(maps[0])&set(maps[1])
    order=sorted(common-{'PBS'},key=lambda s:hashlib.sha256(('42'+s).encode()).digest())
    assert 'PBS' in common
    print('catalogue',*[len(x) for x in maps],len(common))
    return r,z,[[m[k] for k in ['PBS']+order[:6]] for m in maps]

def read(z,i):
    assert i.file_size<80<<20 and i.compress_size<30<<20
    blob=z.read(i)
    with h5py.File(io.BytesIO(blob),'r') as f:
        def column(k):
            u=f['obs/'+k]
            if isinstance(u,h5py.Dataset):return u[:]
            codes=u['codes'][:]
            assert codes.min()>=0
            return u['categories'][:][codes]
        def code(a):
            return [hashlib.sha256(b'group'+str(v).encode()).digest() for v in a]
        block=code(column('donor'))
        assert len(block)==len(set(block))
        count=column('psbulk_counts')
        cells=column('psbulk_n_cells')
        s=f['X']
        if isinstance(s,h5py.Dataset):x=s[:]
        else:
            assert s.attrs['encoding-type']=='csr_matrix'
            x=csr_matrix((s['data'][:],s['indices'][:],s['indptr'][:]),shape=s.attrs['shape']).toarray()
        x=x.astype(float)
        genes=f['var/_index'][:]
        assert len(set(genes))==len(genes)
        assert x.shape==(len(block),len(genes)) and np.isfinite(x).all()
        assert (x>=0).all() and np.array_equal(x,x.round()) and np.isfinite(count).all() and (count>0).all()
        return block,cells,x,genes,count

if __name__=='__main__':
    r,z,panels=archive()
    print('compressed',sum(i.compress_size for a in panels for i in a))
    for a in panels:
        b,n,x,g,count=read(z,a[0])
        print('PBS',x.shape,(n>=20).sum(),'mismatch',np.sum(count!=x.sum(1)),'max_relative',np.max(abs(count-x.sum(1))/x.sum(1)))
    print(r.total)
