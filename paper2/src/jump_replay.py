"""Private JUMP matrices and aggregate assay checks. Run inside a private working directory."""
from pathlib import Path
import pandas as pd
import numpy as np

def table(name):
    d=pd.read_csv('inputs/'+name,dtype=str,keep_default_na=False)
    d.columns=d.columns.str.removeprefix('Metadata_')
    return d

def gct(path,kind):
    rows,n,ann=dict(compound=(737,6149,8),orf=(722,1711,33),crispr=(250,2318,33))[kind]
    with open(path) as stream:
        def line():
            v=next(stream).rstrip('\r\n').split('\t')
            assert len(v)==2+n
            return v
        assert next(stream).strip()=='#1.3'
        assert list(map(int,next(stream).split()))==[rows+(ann if ann==33 else 0),n+2*(ann==33),1,ann]
        h=line()
        assert h[0]=='id' and len(set(h[2:]))==n and all(h[2:])
        m={}
        for i in range(ann):
            v=line()
            assert v[0] not in m
            m[v[0]]=v[2:]
        data=np.empty((rows,n))
        for i in range(rows):data[i]=line()[2:]
        assert not stream.read() and np.isfinite(data).all()
    return pd.DataFrame(m).set_index('JCP2022',verify_integrity=True),data.T

def pilot(kind):
    return gct(next(Path('inputs').glob(kind+'*.gct')),kind)

def layout():
    p=table('plate.csv.gz')
    w=table('well.csv.gz')
    assert not w.duplicated(['Source','Plate','Well']).any()
    m=w.merge(p,on=['Source','Plate'],how='left',validate='m:1')
    assert m.PlateType.notna().all()
    return m

def coverage():
    m=layout()
    h=pd.read_csv('inputs/hgnc.tsv',sep='\t',dtype=str,keep_default_na=False)
    results=[]
    for kind in ['crispr','orf']:
        d=table(kind+'.csv.gz')
        if kind=='orf':d=d[d.Taxon_ID=='9606']
        g,x=pilot(kind)
        u=m[m.PlateType==kind.upper()]
        print(kind,len(d),len(u),x.shape,len(g.index.intersection(d.JCP2022)))
        for gene in 'CLEC7A TLR2 NOD2 HIF1A MTOR PFKL AKT1 KMT2A EP300 EZH2 BCL2 RELA NFKB1 TNF IL6 IL12B STAT1 IFIT1'.split():
            ref,=h[h.symbol==gene].itertuples()
            for mode,select in [('symbol',d.Symbol==gene),('aliases',d.Symbol.isin([gene]+[s for s in
                     (ref.alias_symbol+'|'+ref.prev_symbol).split('|') if s])|(d.NCBI_Gene_ID==ref.entrez_id))]:
                ids=d.JCP2022[select]
                a=u[u.JCP2022.isin(ids)]
                results.append([kind,gene,mode,len(ids),a.JCP2022.nunique(),len(a),
                    len(a[['Source','Plate']].drop_duplicates()),a.Source.nunique(),g.index.isin(ids).sum()])
    pd.DataFrame(results,columns='assay gene definition catalogue plated wells plates sources retained'.split()).to_csv('pilot_coverage.csv',index=False)
    m,x=pilot('compound')
    d=table('compound.csv.gz').set_index('JCP2022',verify_integrity=True)
    print('compound',x.shape,(m.InChIKey==d.loc[m.index].InChIKey).sum())

if __name__=='__main__':coverage()
