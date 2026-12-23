"""Offline slot-only baseline. The owner controls the index, receipt and scoring directory.
Requires trusted local storage, no concurrent privileged writers, and external isolation.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from random import Random

def require(ok):
    if not ok:
        raise ValueError("invalid envelope")

def digest(x):
    return hashlib.sha256(x).hexdigest()

def pack(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()

def parse(data):
    def unique(items):
        require(len(items)==len(dict(items)))
        return dict(items)
    return json.loads(data.decode("ascii"),object_pairs_hook=unique)

def directory(p):
    p=p.absolute()
    require(".." not in p.parts and p.resolve()==p and p.is_dir() and not p.is_mount())
    require(p.stat().st_uid==os.getuid() and not p.stat().st_mode & 0o077)
    return p

def read(d,name):
    path=d/name
    require(not path.is_mount())
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        s=os.fstat(f.fileno())
        require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==os.getuid())
        require(s.st_size<=128*1024**2 and s.st_dev==d.stat().st_dev)
        data=f.read(s.st_size+1)
        require(len(data)==s.st_size)
        return data

def write(d,name,data,append=False):
    flags=os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW|os.O_NONBLOCK|(os.O_APPEND if append else os.O_EXCL)
    fd=os.open(d/name,flags,0o600)
    try:
        s=os.fstat(fd)
        require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==os.getuid())
        require(os.write(fd,data)==len(data))
        os.fsync(fd)
    finally:
        os.close(fd)
    fd=os.open(d,os.O_DIRECTORY|os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def table(raw,header,prefix,n):
    text=raw.decode("ascii")
    require(text.endswith("\n") and all(32<=ord(c)<127 or c=="\n" for c in text))
    rows=list(csv.reader(text.splitlines(),strict=True))
    require(len(rows)==n+1 and rows[0]==["slot"]+header)
    for i,row in enumerate(rows[1:]):
        require(len(row)==1+len(header) and row[0]==f"{prefix}{i:06}")
    return rows[1:]

def number(x):
    require(x and all(c in "0123456789+-.Ee" for c in x))
    z=float(x)
    require(math.isfinite(z) and abs(z)<=10**6)
    return z

BASE={"plan.json","train.csv","queries.csv"}
FULL=BASE|{"fit.json","predictions.csv","manifest.json"}

def validate(raw):
    p=parse(raw["plan.json"])
    limits={"train":(2,4096),"test":(10,4096),"features":(1,16),"outputs":(1,16384)}
    require(set(p)==set(limits)|{"scope","seed","contrast","metric","alpha"})
    require(p["scope"] in ("synthetic","owner_nonclinical") and p["metric"]=="masked_mse")
    require(p["contrast"]=="ridge_minus_mean" and type(p["alpha"]) is int and p["alpha"]==1)
    require(type(p["seed"]) is int and p["seed"]==42)
    for k,(a,b) in limits.items():
        require(type(p[k]) is int and a<=p[k]<=b)
    n,t,d,m=(p[k] for k in limits)
    require((n+t)*m<=4_000_000 and n*d*m<=60_000_000)
    xs=[f"x{i}" for i in range(d)]
    ys=[f"y{i}" for i in range(m)]
    train=table(raw["train.csv"],xs+ys,"T",n)
    query=table(raw["queries.csv"],xs,"Q",t)
    values=[[number(v) for v in r[1:]] for r in train]
    for r in query:
        for v in r[1:]: number(v)
    return p,values,query,ys

def prepare_development(source,bundle):
    src=directory(source)
    require({f.name for f in src.iterdir()}==BASE)
    raw={k:read(src,k) for k in BASE}
    validate(raw)
    directory(bundle.absolute().parent)
    bundle.mkdir(mode=0o700)
    for k,v in raw.items():
        write(bundle,k,v)

def model(p,train,query):
    # Centered multi-output ridge with unpenalized intercept and unit penalty.
    n,d,m=p["train"],p["features"],p["outputs"]
    mu=[math.fsum(col)/n for col in zip(*train)]
    centered=[[v-u for v,u in zip(r,mu)] for r in train]
    def cross(i,j):
        return math.fsum(r[i]*r[j] for r in centered)
    a=[[cross(i,j)+int(i==j) for j in range(d+m)] for i in range(d)]
    for i in range(d):
        require(a[i][i]>0)
        a[i]=[v/a[i][i] for v in a[i]]
        for j in range(d):
            if j!=i:
                a[j]=[v-a[j][i]*u for v,u in zip(a[j],a[i])]
    beta=[r[d:] for r in a]
    lines=[",".join(["slot"]+[f"{k}{j}" for k in ("ridge","mean") for j in range(m)])]
    for slot,*x in query:
        z=[number(v)-u for v,u in zip(x,mu)]
        fit=[mu[d+j]+math.fsum(z[i]*beta[i][j] for i in range(d)) for j in range(m)]
        require(all(math.isfinite(v) and abs(v)<=1e9 for v in fit))
        lines.append(",".join([slot,*map(str,fit+mu[d:])]))
    return {"fit.json":pack(dict(center=mu,coef=beta)),
            "predictions.csv":("\n".join(lines)+"\n").encode()}

def build(bundle):
    raw={n:read(bundle,n) for n in BASE}
    p,train,query,ys=validate(raw)
    generated=model(p,train,query)
    manifest=dict(python=sys.version,platform=sys.platform,executable=digest(Path(sys.executable).read_bytes()),
                  scorer=digest(Path(__file__).read_bytes()),files={k:digest(v) for k,v in (raw|generated).items()})
    generated["manifest.json"]=pack(manifest)
    return p,query,ys,generated

def predict_frozen(bundle):
    d=directory(bundle)
    require({p.name for p in d.iterdir()}==BASE)
    for k,v in build(d)[3].items():
        write(d,k,v)

def check_commitment(bundle,owner):
    d,o=directory(bundle),directory(owner)
    require({f.name for f in d.iterdir()}==FULL)
    receipt=parse(read(o,"approved.json"))
    require(set(receipt)=={"manifest","index","labels","eligible","isolated","network_disabled"})
    require(all(receipt[k] is True for k in ("eligible","isolated","network_disabled")))
    h=receipt["labels"]
    require(type(h) is str and len(h)==64 and all(c in "0123456789abcdef" for c in h))
    require(digest(read(d,"manifest.json"))==receipt["manifest"])
    p,query,ys,generated=build(d)
    for k,v in generated.items(): require(read(d,k)==v)
    index=read(o,"index.csv")
    require(digest(index)==receipt["index"])
    require(table(index,[],"Q",p["test"])==[[q[0]] for q in query])
    return p,ys,generated["predictions.csv"],h

def evaluate(p,ys,pred,labels):
    n,m=p["test"],p["outputs"]
    truth=table(labels,ys+[f"m{i}" for i in range(m)],"Q",n)
    results=table(pred,[f"{k}{j}" for k in ("ridge","mean") for j in range(m)],"Q",n)
    loss=[]
    count=0
    for row,fit in zip(truth,results):
        mask=row[1+m:]
        require(set(mask)<={"0","1"} and "1" in mask)
        require(all((v=="")== (flag=="0") for v,flag in zip(row[1:1+m],mask)))
        used=[j for j,v in enumerate(mask) if v=="1"]
        count+=len(used)
        loss.append([math.fsum((float(fit[j+1+k*m])-number(row[j+1]))**2 for j in used)/len(used)
                     for k in (0,1)])
    ridge,mean=[math.fsum(col)/n for col in zip(*loss)]
    delta=[a-b for a,b in loss]
    rng=Random(p["seed"])
    draws=sorted(math.fsum(rng.choices(delta,k=n))/n for _ in range(2000))
    return pack(dict(scope=p["scope"],assignments=n,measured=count,ridge=ridge,mean=mean,
                     delta=ridge-mean,fixed_fit_interval=[draws[49],draws[1949]]))

def score_blind(bundle,owner):
    d=directory(owner)
    def log(event):
        write(d,"events.jsonl",pack(dict(event=event,time_ns=time.time_ns())),True)
    try:
        require({k.name for k in d.iterdir()} in ({"approved.json","index.csv","labels.csv"},
                {"approved.json","index.csv","labels.csv","events.jsonl"}))
        p,ys,pred,h=check_commitment(bundle,d)
        write(d,"ATTEMPT",b"started\n")
    except BaseException:
        log("rejected")
        raise
    try:
        log("opening")
        labels=read(d,"labels.csv")
        require(digest(labels)==h)
        result=evaluate(p,ys,pred,labels)
        write(d,"aggregate.json",result)
        log("completed")
    except BaseException:
        write(d,"FAILED",b"failed\n")
        log("failed")
        raise

if __name__=="__main__":
    os.umask(0o077)
    try:
        require(sys.flags.isolated and sys.dont_write_bytecode)
        commands=(prepare_development,predict_frozen,check_commitment,score_blind)
        {f.__name__:f for f in commands}[sys.argv[1]](*map(Path,sys.argv[2:]))
    except BaseException:
        print("REJECT")
        sys.exit(1)
    print("OK")
