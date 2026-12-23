"""Illustrative synthetic contract fixtures only. No clinical file reader."""
from math import isfinite
import numpy as np

def require(v):
    if not v:raise ValueError('inadmissible contract')

def renal(a):
    require(a['synthetic'] is True and a['permission'] and not a['withdrawal'])
    key=a['case']
    visits=a['visits']
    require(len({v['visit'] for v in visits})==len(visits))
    require(all(v['case']==key and v['site']==a['site'] for v in visits))
    by_id={v['visit']:v for v in visits}
    s=a['specimens']
    require(len(s)==len({v['id'] for v in s})==1)
    v=s[0]
    require(v['visit'] in by_id and v['case']==key and v['day']==by_id[v['visit']]['day']<=0)
    assays=a['assays']
    require(len(assays)==2 and {z['view'] for z in assays}=={'A','B'})
    require(all(z['specimen']==v['id'] and z['measured'] and v['day']<=z['available']<=0 for z in assays))
    def convert(row):
        require(row['analyte']=='UPCR' and row['unit'] in {'mg/g','mg/mg'} and not row['censored'])
        x=row['value']
        require(isinstance(x,(int,float)) and isfinite(x) and x>0)
        return x/(1000 if row['unit']=='mg/g' else 1)
    baseline=convert(by_id[v['visit']])
    eligible=[z for z in visits if 154<=z['day']<=182]
    require(bool(eligible))
    endpoint=min(eligible,key=lambda z:(abs(z['day']-168),z['day'],z['visit']))
    return baseline,convert(endpoint)

def route(x,links,modules,labels,train):
    # Row index is the node key here. Arcs point from source to receiver.
    require(set(x)=={'measured','units'} and x['units']=='synthetic')
    a=np.asarray(x['measured'],float)
    require(a.ndim==2 and np.isfinite(a).all() and len(labels)==len(a)==len(modules))
    require(len(set(links))==len(links) and len(train)>1)
    require(all(0<=i<len(a) and 0<=j<len(a) and i!=j for i,j in links))
    require(set(modules)=={0,1})
    mu=a[train].mean(0)
    z=(a-mu)/a[train].std(0).clip(1e-8)
    h=np.zeros_like(z)
    degree=np.zeros(len(z))
    for i,j in links:
        require(j not in train or i in train)
        h[j]+=z[i]
        degree[j]+=1
    h=z+h/degree[:,None].clip(1)
    return mu,np.stack([h[np.array(modules)==k].mean(0) for k in (0,1)])

def separate(train,test):
    keys={'donor','alias','scaffold','family','control','study','library','exposure'}
    require(set(train)==set(test)==keys)
    for k in keys:require(train[k] and test[k] and set(train[k]).isdisjoint(test[k]))

def paired(rows):
    require(len({v[0] for v in rows})>1)
    require(len(rows)==len({v[:3] for v in rows}))
    require(all(r[:3]==r[3:] for r in rows))

def choose(actions,visible):
    require(len(actions)==len(set(x[0] for x in actions)))
    require(all(cost==1 and active for _,cost,active in actions))
    candidates=[i for i,_,_ in actions if i not in visible]
    require(bool(candidates))
    return max(candidates,key=lambda i:min([abs(i-j) for j in visible] or [0]))

def export(p,known):
    import csv,hashlib
    require(not p.is_symlink() and p.is_file() and p.suffix=='.csv')
    require(hashlib.sha256(p.read_bytes()).hexdigest()==known)
    with p.open() as f:
        rd=csv.DictReader(f)
        require(rd.fieldnames==['task','n','loss'])
        values=list(rd)
    require(bool(values))
    for row in values:
        require(None not in row and row['task'] in {'trial','control'} and int(row['n'])>=10 and isfinite(float(row['loss'])))
