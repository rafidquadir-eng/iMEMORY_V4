"""Strict synthetic demonstrator only. No file reader. No clinical thresholds."""
from math import isfinite
from readiness import require,paired

def token(x):
    require(type(x) is str and bool(x.strip()) and x==x.strip())
    return x
def number(x):
    require(type(x) in (float,int) and isfinite(x))
    return x
def disjoint(a,b):
    require(a and b and set(map(token,a)).isdisjoint(set(map(token,b))))
def barcode(rows):
    for r in rows:
        require(len(r)==6)
        for v in r:token(v)
    paired(rows)
def signal(view,value):
    require(view in ('A','B'))
    if value is None:return None
    return value if number(value)>={'A':1,'B':2}[view] else None

def renal(a):
    require(a['synthetic'] is True and a['permission'] is True and a['withdrawal'] is False)
    k=token(a['case'])
    site=number(a['site'])
    rows=a['visits']
    require(len({number(r['visit']) for r in rows})==len({number(r['day']) for r in rows})==len(rows))
    def value(r):
        require(r['censored'] is False and r['unit'] in ('mg/g','mg/mg') and r['analyte']=='UPCR')
        require(token(r['case'])==k and number(r['site'])==site)
        x=r['value']
        if x is None:return None
        require(number(x)>0)
        return x/(1000 if r['unit']=='mg/g' else 1)
    values={r['visit']:value(r) for r in rows}
    require(len(a['specimens'])==1)
    v=a['specimens'][0]
    require(token(v['case'])==k and number(v['day'])<=0 and number(v['visit']) in values)
    require(any(r['visit']==v['visit'] and r['day']==v['day'] for r in rows))
    require(len(a['assays'])==2 and {m['view'] for m in a['assays']}=={'A','B'})
    for m in a['assays']:
        require(m['measured'] is True and number(m['specimen'])==number(v['id']))
        require(v['day']<=number(m['available'])<=0)
    eligible=[r for r in rows if 154<=r['day']<=182]
    require(eligible)
    best=min(eligible,key=lambda r:(abs(r['day']-168),r['day']))
    return values[v['visit']],values[best['visit']]
