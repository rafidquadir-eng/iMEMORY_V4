"""Offline synthetic study mechanics only. This module has no service or clinical adapter."""
import hashlib
import io
import itertools
import json
import math
from pathlib import PurePosixPath
import sqlite3
import stat
import sys
from zipfile import ZipFile
from collections import Counter
from dataclasses import dataclass

def require(test):
    if not test:
        raise ValueError("synthetic contract violated")

PERMISSIONS = frozenset('source version user study_use ethics privacy host encryption retention removal linkage_scope derivative_scope machine_learning_scope'.split())

def gate(mode, proofs):
    # Flags can test rejection logic. They can never establish actual approval.
    if mode != 'toy' or type(proofs) is not dict or set(proofs) != PERMISSIONS or any(v is not True for v in proofs.values()):
        raise PermissionError('no approval or unsupported mode')

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def archive_checks(payload):
    # Only called with in-memory, generated ZIP fixtures. Never extracts.
    with ZipFile(io.BytesIO(payload)) as z:
        names=set()
        size=0
        members=[]
        for member in z.infolist():
            name=member.filename
            path=PurePosixPath(name)
            mode=stat.S_IFMT(member.external_attr >> 16)
            size+=member.file_size
            require(name and str(path)==name and not path.is_absolute() and '..' not in path.parts)
            require(':' not in name and chr(92) not in name and name not in names)
            require(mode in (0,stat.S_IFREG) and not member.flag_bits & 1)
            require(size<=8192 and member.file_size<=50*max(1,member.compress_size))
            names.add(name)
            raw=z.read(member)
            require(len(raw)==member.file_size)
            members.append((name,len(raw),digest(raw)))
        return members

def verify_object(expected,raw):
    require(type(raw) is bytes and expected==(len(raw),digest(raw)))

def inventory():
    # Separate version namespaces. Transport integrity and logical content are distinct.
    raw=b'generated only'
    handle=io.BytesIO()
    with ZipFile(handle,'w') as z: z.writestr('toy.csv',raw)
    outer=handle.getvalue()
    ledger=Counter()
    seen=set()
    accounted=set()
    def check(version,key,expected,present,kind):
        require((version,key) not in accounted)
        accounted.add((version,key))
        if kind in ('external','unapproved','failed_transfer','unsupported'):
            require(present is None)
            ledger[kind]+=1
            return
        if present is None:
            ledger['missing']+=1
            return
        verify_object(expected,present)
        ledger['verified_objects']+=1
        contents=archive_checks(present) if kind=='package' else [(key,*expected)]
        for _,n,h in contents:
            if (version,n,h) in seen: ledger['duplicate_bytes']+=1
            else: ledger['distinct_per_version']+=1
            seen.add((version,n,h))
    for k in ('toy0','toy1'):
        check(k,'copy',(len(raw),digest(raw)),raw,'plain')
        check(k,'archive',(len(outer),digest(outer)),outer,'package')
    for status in ('external','unapproved','failed_transfer','missing','unsupported'):
        check('toy1',status,None,None,status)
    require(len(accounted)==9 and ledger['verified_objects']==4)
    require(ledger['duplicate_bytes']==ledger['distinct_per_version']==2)
    return dict(ledger)

# Synthetic codes are generated in memory. No record values are written or printed.
@dataclass(frozen=True)
class Event:
    unit:int
    episode:int
    phase:str
    day:int
    support:bool
    treatment:bool
    withdrawn:bool=False

@dataclass(frozen=True)
class Run:
    unit:int
    episode:int
    phase:str
    day:int
    assay:str
    technical:int
    measured:bool
    passed:bool

ASSAYS=('A','B','C','D')
VISITS=('screen','start','later','last')
PANEL=tuple(itertools.chain.from_iterable(itertools.combinations(ASSAYS,r) for r in (2,3)))

def fixture():
    events=[]
    assays=[]
    for i in range(1,13):
        for episode in (1,2) if i==2 else (1,):
            for v,(phase,day) in enumerate(zip(VISITS,[0,0,31,79],strict=True)):
                # Include same-day screening, repeated episodes, absent follow-up and failed assays.
                if i==12 and phase=='last': continue
                events.append(Event(i,episode,phase,day,(i+v)%5!=0,(i*2+v)%4!=0,i==11 and v>1))
                for k,a in enumerate(ASSAYS):
                    if (i+k+v)%6==0: continue
                    for tech in range(1+int((i+k+v)%3==0)):
                        assays.append(Run(i,episode,phase,day,a,tech,(i*k+v)%7!=1,(i+k*2+v)%5!=0))
    return events,assays

def key(x): return x.unit,x.episode,x.phase

def validate(events,runs):
    require(events and runs)
    by_key={}
    for x in events:
        require(type(x) is Event and type(x.unit) is int and type(x.episode) is int)
        require(x.unit>0 and x.episode>0 and x.phase in VISITS and key(x) not in by_key)
        require(type(x.day) in (int,float) and math.isfinite(x.day))
        require(all(type(b) is bool for b in (x.support,x.treatment,x.withdrawn)))
        by_key[key(x)]=x
    seen=set()
    for r in runs:
        require(type(r) is Run and type(r.unit) is int and type(r.episode) is int)
        require(type(r.technical) is int and r.technical>=0 and r.assay in ASSAYS)
        require(type(r.day) in (int,float) and math.isfinite(r.day))
        require(key(r) in by_key and r.day==by_key[key(r)].day)
        require(type(r.measured) is type(r.passed) is bool)
        code=(*key(r),r.assay,r.technical)
        require(code not in seen)
        seen.add(code)
    for x in events:
        anchor=by_key.get((x.unit,x.episode,'start'))
        require(anchor is not None)
        if x.phase in ('later','last'): require(x.day>anchor.day)
        if x.phase=='screen': require(x.day<=anchor.day)
        prior=[z for z in events if key(x)[:2]==key(z)[:2] and VISITS.index(z.phase)<VISITS.index(x.phase)]
        require(all(z.day<=x.day and (not z.withdrawn or x.withdrawn) for z in prior))

def sqlite_counts(events,runs):
    db=sqlite3.connect(':memory:')
    try:
        db.executescript('''
        PRAGMA temp_store=MEMORY;
        PRAGMA foreign_keys=ON;
        CREATE TABLE e(u INTEGER,ep INTEGER,p TEXT,d REAL,ok INTEGER,tx INTEGER,stop INTEGER,
                       PRIMARY KEY(u,ep,p),UNIQUE(u,ep,p,d)) STRICT;
        CREATE TABLE r(u INTEGER,ep INTEGER,p TEXT,d REAL,a TEXT,t INTEGER,m INTEGER,q INTEGER,
                       PRIMARY KEY(u,ep,p,a,t), FOREIGN KEY(u,ep,p,d) REFERENCES e(u,ep,p,d)) STRICT;
        CREATE VIEW present AS SELECT DISTINCT u,ep,p,a FROM r WHERE m=1 AND q=1;
        ''')
        db.executemany('insert into e values(?,?,?,?,?,?,?)',[tuple(vars(x).values()) for x in events])
        db.executemany('insert into r values(?,?,?,?,?,?,?,?)',[tuple(vars(x).values()) for x in runs])
        counts={}
        for phase in VISITS[1:]:
            for outcome in VISITS[VISITS.index(phase):]:
                for combo in PANEL:
                    for require_tx in (0,1):
                        sql="""WITH qualified AS (
                           SELECT u,ep FROM present WHERE p=? AND a IN ("""+','.join('?' for _ in combo)+""")
                           GROUP BY u,ep HAVING count(*)=?)
                           SELECT count(*),count(distinct f.u)
                           FROM qualified f JOIN e h ON (f.u,f.ep)=(h.u,h.ep)
                           JOIN e t ON (f.u,f.ep)=(t.u,t.ep)
                           WHERE h.p=? AND t.p=? AND h.stop=0 AND t.stop=0
                           AND h.ok=1 AND t.ok=1 AND h.d<=t.d AND (?=0 OR (h.tx AND t.tx))"""
                        counts[phase,outcome,combo,require_tx]=db.execute(sql,(phase,*combo,len(combo),phase,outcome,require_tx)).fetchone()
        n=db.execute('select count(*) from r where m and q').fetchone()[0]
        duplicates=n-db.execute('select count(*) from present').fetchone()[0]
        return counts,duplicates
    finally: db.close()

def oracle(events,runs):
    # Independent set intersection, with no shared join material or replicate collapse.
    out={}
    slots=Counter((r.unit,r.episode,r.phase,r.assay) for r in runs if r.passed and r.measured)
    views={(p,a):{(u,e) for u,e,t,c in slots if t==p and a==c} for p in VISITS for a in ASSAYS}
    for tx in (False,True):
        valid={p:{(x.unit,x.episode) for x in events if x.phase==p and not x.withdrawn and x.support and (not tx or x.treatment)} for p in VISITS}
        for start,end in itertools.combinations_with_replacement(VISITS[1:],2):
            for combo in PANEL:
                seen=valid[start].intersection(valid[end],*(views[start,a] for a in combo))
                out[start,end,combo,int(tx)]=(len(seen),len({u for u,_ in seen}))
    return out,sum(n-1 for n in slots.values())

def run():
    gate('toy',dict.fromkeys(PERMISSIONS,True))
    inventory_result=inventory()
    e,r=fixture()
    validate(e,r)
    first=sqlite_counts(e,r)
    second=oracle(e,r)
    require(first==second and len(first[0])==120)
    counts,dup=first
    require(dup>0 and any(ne>nu for ne,nu in counts.values()))
    require(all(counts[a,b,c,1][0]<=t[0] for (a,b,c,_),t in counts.items()))
    return {'scope':'synthetic_only','import_enabled':False,'inventory':inventory_result,
            'comparisons':len(counts),'agreement':True,'technical_collapse_verified':True,
            'authorization':'unavailable','clinical_estimate':None}

if __name__=='__main__':
    if len(sys.argv)!=1: raise SystemExit('external inputs disabled')
    print(json.dumps(run(),sort_keys=True))
