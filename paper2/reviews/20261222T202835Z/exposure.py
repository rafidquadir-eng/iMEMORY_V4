"""Offline check of the public export. No row keys leave memory."""
import hashlib,subprocess,io,sys
import pandas as pd
rev='1e4771327e8526b083d658845e700addc8a2c82e'
def git(*args):return subprocess.check_output(['git','--git-dir',sys.argv[1],*args])
r=git('show',rev+':stage1/metadata_v4.csv')
assert hashlib.sha256(r).hexdigest()=='259569032a58aec4b82679dbf80845bb19fe99c703ab5ea44433fbbcacbfc3ab'
d=pd.read_csv(io.BytesIO(r))
raw=d.lmdb_key.str.partition('_')[0]
norm=raw.str.replace('^E-GEOD-','GSE',regex=True)
counts=raw.groupby(norm).nunique()
assert len(counts)==829 and d.groupby(norm).label.nunique().eq(1).all()
print('test,count')
for key,v in dict(raw_prefixes=raw.nunique(),normalized=len(counts),rewritten=(raw!=norm).sum(),
    collision_groups=(counts>1).sum(),collision_rows=norm.isin(counts[counts>1].index).sum()).items():
    print(key,v,sep=',')
for source in ['GSE200306','GSE88884','GSE113342','GSE32591']:
    print(source,int(source in set(norm)),sep=',')
names=[s.split('/')[-1] for s in git('ls-tree','-r','--name-only',rev).decode().splitlines()]
for k in ['hetero_encoder_v3','pipeline_config','gene_id_normalizer','extended_pathway_modules']:
    print(k,names.count(k+'.py'),sep=',')
