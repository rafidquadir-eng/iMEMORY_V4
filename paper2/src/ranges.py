"""Bounded public range reads with immutable version check."""
from urllib.request import Request,urlopen
from pathlib import Path
import io,hashlib
class Reader(io.RawIOBase):
    def __init__(self,url,root,bs=65536,limit=12<<20):
        self.url=url;self.pos=0;self.bs=bs;self.limit=limit;self.total=0
        with urlopen(Request(url,method='HEAD'),timeout=30) as r:
            self.size=int(r.headers['Content-Length']);self.tag=r.headers['ETag']
        self.root=Path(root)/hashlib.sha256((url+self.tag+str(bs)).encode()).hexdigest()
        self.root.mkdir(exist_ok=True,parents=True)
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,n,whence=0):
        self.pos=[0,self.pos,self.size][whence]+n
        if self.pos<0:raise ValueError('bad offset')
        return self.pos
    def readinto(self,b):
        x=self.read(len(b));b[:len(x)]=x;return len(x)
    def read(self,n=-1):
        end=min(self.size,self.pos+n) if n>=0 else self.size
        chunks=[]
        if end-self.pos>self.limit:raise ValueError('read too large')
        while self.pos<end:
            start=self.pos//self.bs*self.bs
            stop=min(self.size,start+self.bs)
            f=self.root/str(start)
            if not f.exists():
                if self.total+stop-start>self.limit:raise ValueError('transfer limit')
                req=Request(self.url,headers={'Range':f'bytes={start}-{stop-1}','If-Match':self.tag})
                with urlopen(req,timeout=60) as r:
                    assert r.status==206 and r.headers['ETag']==self.tag
                    assert r.headers['Content-Range']==f'bytes {start}-{stop-1}/{self.size}'
                    data=r.read(self.bs+1)
                assert len(data)==stop-start
                f.write_bytes(data);self.total+=len(data)
            v=f.read_bytes()
            assert len(v)==stop-start
            chunks.append(v[self.pos-start:end-start])
            self.pos=min(stop,end)
        return b''.join(chunks)
