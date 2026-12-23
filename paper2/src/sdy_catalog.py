"""SDY997 public catalog only. No access to controlled tables or participant data."""
import json,collections,hashlib,urllib.request as u,sys
from pathlib import Path
def fetch(name):
    with u.urlopen('https://www.immport.org/data/query/ui/study/'+name+'/SDY997',timeout=20) as q:
        b=q.read(2000000)
        if len(b)>=2000000:raise ValueError('size')
    a=json.loads(b)
    return ([a] if type(a)==dict else a),hashlib.sha256(b).hexdigest()
def summarize():
    (s,),h=fetch('summary')
    a,k=fetch('mechanisticAssay')
    f,m=fetch('studyfile')
    if s['studyAccession']!='SDY997' or s['latestDataReleaseVersion']!='DR58':raise ValueError('version drift')
    if len({r['experimentAccession'] for r in a})!=len(a):raise ValueError('duplicate experiment')
    if len({r['studyFileAccession'] for r in f})!=len(f):raise ValueError('duplicate file')
    counts=collections.Counter(r['measurementTechnique'] for r in a)
    titles=[r['title'].lower() for r in a if r['measurementTechnique']=='RNA sequencing']
    return dict(initial=s['initialDataReleaseVersion'],current=s['latestDataReleaseVersion'],
        summary_sha=h,assays_sha=k,studyfile_sha=m,experiments=len(a),techniques=counts,
        rna_title_tokens={t:sum(t in text for text in titles) for t in ['kidney','renal','blood','pbmc','urine','skin']},
        file_catalog_entries=len(f),receipt_verified=False,eligible_units=None)
if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as f:json.dump(summarize(),f,sort_keys=True,indent=2)
