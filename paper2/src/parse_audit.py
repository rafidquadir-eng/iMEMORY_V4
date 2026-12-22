"""Aggregate design checks for Parse Biosciences public pseudobulks. CC BY-NC 4.0."""
from parse_subset import archive,read
import numpy as np
import pandas as pd
import h5py,io
def run():
    r,z,panels=archive()
    rows=[];paired=[]
    for label,files in zip(['CD14','B'],panels):
        ncell=[];depth=[];levels=set();types=set();samples=set();wells=[];maxdiff=0
        design=[]
        for i in files:
            blocks,n,x,g,total=read(z,i)
            ncell.extend(n)
            depth.extend(x.sum(1))
            maxdiff=max(maxdiff,np.max(abs(total-x.sum(1))))
            with h5py.File(io.BytesIO(z.read(i)),'r') as f:
                def field(k):
                    s=f['obs/'+k]
                    if isinstance(s,h5py.Dataset):return s[:]
                    v=s['codes'][:]
                    assert v.min()>=0
                    return s['categories'][:][v]
                names=set(field('cytokine'))
                assert len(names)==1 and len(set(field('cell_type')))==1
                design.append((names,dict(zip(blocks,field('sample'),strict=True))))
                levels.update(field('cytokine'))
                types.update(field('cell_type'))
                samples.update(field('sample'))
                if 'bc1_well' in f['obs']:wells.append(len(set(field('bc1_well'))))
        assert len(levels)==7 and len(types)==1 and len(samples)==84
        paired.append(design)
        rows.append([label,len(levels),len(types),len(samples),len(wells),int(np.median(ncell)),int(np.median(depth)),maxdiff])
    assert len(paired)==2 and paired[0]==paired[1]
    cols='panel exposure_levels cell_types sample_levels files_with_well_field median_cells_floor median_depth_floor max_discrepancy'
    pd.DataFrame(rows,columns=cols.split()).to_csv('parse_design.csv',index=False)
if __name__=='__main__':run()
