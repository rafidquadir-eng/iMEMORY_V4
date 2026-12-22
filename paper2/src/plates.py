from jump_replay import layout,pilot,table
import pandas as pd
from urllib.request import urlopen
from pathlib import Path
import hashlib

def choose():
    m=layout()
    d=m[(m.PlateType=='COMPOUND')&m.Source.isin(['source_'+str(i) for i in (2,3,5,6,8,10,11)])]
    keys=pd.read_csv('inputs/annotation.csv',usecols=['JUMP_ID']).JUMP_ID
    chem=table('compound.csv.gz')
    x=pilot('compound')[0]
    eligible=chem.loc[~chem.InChIKey.str[:14].isin(x.InChIKey.str[:14])&chem.JCP2022.isin(keys),'JCP2022']
    sets={k:set(v.JCP2022) for k,v in d[d.JCP2022.isin(eligible)].groupby(['Source','Batch','Plate'])}
    seen=set()
    pairs=[]
    for i in range(5):
        a=min(sets,key=lambda k:(-len(sets[k]-seen),k))
        b=min((k for k in sets if k[0]!=a[0]),key=lambda k:(-len((sets[a]-seen)&sets[k]),k))
        assert len((sets[a]-seen)&sets[b])>=20
        print(i,a[0],b[0],len(sets[a]-seen),len((sets[a]-seen)&sets[b]),flush=True)
        seen.update(sets[a]|sets[b])
        pairs.extend([a,b])
    return pairs

def fetch():
    for i,(s,b,p) in enumerate(choose()):
        name=Path('inputs')/f'gallery{i}.parquet'
        url=f'https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump/{s}/workspace/profiles/{b}/{p}/{p}.parquet'
        if not name.exists():
            with urlopen(url,timeout=90) as r:
                n=int(r.headers['Content-Length'])
                assert n<16<<20
                data=r.read(n+1)
                tag=r.headers['ETag'].strip('"')
                assert len(data)==n
                if '-' in tag:
                    size=8<<20
                    chunks=[hashlib.md5(data[j:j+size]).digest() for j in range(0,n,size)]
                    assert hashlib.md5(b''.join(chunks)).hexdigest()+'-'+str(len(chunks))==tag,tag
                else:assert hashlib.md5(data).hexdigest()==tag
                name.write_bytes(data)
        print(hashlib.sha256(name.read_bytes()).hexdigest(),name,flush=True)
if __name__=='__main__':fetch()
