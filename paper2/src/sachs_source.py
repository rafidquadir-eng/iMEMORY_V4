"""Pinned public bnlearn benchmark source receipt and auditable DAG conversion."""
import hashlib,html,re,json,csv
from pathlib import Path
from urllib.request import urlopen
from collections import Counter
import numpy as np
base='https://www.bnlearn.com/research/sachs05/'
out=Path('data_public/sachs')
out.mkdir(parents=True,exist_ok=True)
sources={
'bnlearn.html':('', '9cccec05331c14c50f25e0be7f6e6445959d2bb1dca0c2303c144a01daa89ddd'),
'sachs-dag-from-the-paper-1.svg':('figure/sachs-dag-from-the-paper-1.svg','7492bd66377702b14aa919aeb55872de5e01b830e7312436dd3b892da9469c02'),
'sachs.data.txt':('sachs.data.txt','f780c7cb4bb92fc5fa478307f2df88ac5661787931cf4b9196a34ea059a01132'),
'sachs.interventional.txt':('sachs.interventional.txt','b4414fdc268c28cc48ecce2c38078caa57fd436dd77d78d6e778e3ab5bbadf26')}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest={}
for name,(suffix,sha) in sources.items():
    p=out/name
    raw=p.read_bytes() if p.exists() else urlopen(base+suffix,timeout=30).read()
    if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Source revision needs review: '+name)
    if not p.exists():p.write_bytes(raw)
    manifest[name]=dict(url=base+suffix,sha256=digest(p),size=len(raw))
d=html.unescape(re.sub('<[^>]*>','',(out/'bnlearn.html').read_text()))
model=d[d.index('sachs.modelstring'):d.index('dag.sachs = model2network')]
nodes=re.findall(r'\[(\w+)(?:\|([\w:]+))?\]',model)
names=(out/'sachs.data.txt').read_text().splitlines()[0].split()
assert len(names)==len(nodes)==11 and set(names)=={n for n,v in nodes}
edges=[(src,node) for node,parents in nodes if parents for src in parents.split(':')]
assert len(edges)==len(set(edges))==17
# Additional dashed arrows manually verified on the pinned bnlearn diagram.
extra=[('Plcg','PKC'),('PIP2','PKC'),('PIP3','Akt')]
for fname,arcs in [('edges.csv',edges),('edges_full.csv',edges+extra)]:
    with (out/fname).open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['source','target']);w.writerows(arcs)
    manifest[fname]={'arcs':len(arcs),'sha256':digest(out/fname)}
x=np.loadtxt(out/'sachs.data.txt',skiprows=1)
z=np.loadtxt(out/'sachs.interventional.txt',skiprows=1)
assert (out/'sachs.interventional.txt').read_text().splitlines()[0].replace('"','').split()==names+['INT']
assert x.shape==(853,11) and np.all(np.isfinite(x))
assert z.shape==(5400,12) and set(np.unique(z[:,:11]))=={1.,2.,3.}
assert Counter(z[:,11])=={0:1800,2:600,4:600,7:600,8:600,9:1200}
meta=dict(citation='Sachs et al., Science (2005)',doi='10.1126/science.1105809',provider='bnlearn',files=manifest,columns=names,continuous_rows=len(x),discrete_rows=len(z),INT={str(int(i)):dict(count=int((z[:,11]==i).sum()),target=names[int(i)-1] if i else None) for i in np.unique(z[:,11])})
(out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
