from urllib.request import urlopen
from pathlib import Path
import hashlib
def get(folder):
 for prefix,stem,suf in [('92','92742',''),('70','70138','_2017-03-06')]:
    for t in ['cell','gene','pert','sig','inst']:
        end='_2017-04-28' if suf and t=='cell' else suf
        name=f'GSE{stem}_Broad_LINCS_{t}_info{end}.txt.gz'
        url=f'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE{prefix}nnn/GSE{stem}/suppl/{name}'
        path=Path(folder)/name
        if not path.exists():
            with urlopen(url,timeout=60) as r:
                n=int(r.headers['Content-Length'])
                assert n<13000000
                content=r.read(n+1)
                assert len(content)==n
                path.write_bytes(content)
        print(hashlib.sha256(path.read_bytes()).hexdigest(),name,flush=True)
if __name__=='__main__':get('inputs')
