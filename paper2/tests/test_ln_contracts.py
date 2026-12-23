"""Exhibit historical acceptance before adding a stricter synthetic-only contract."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import readiness

def toy():
    return dict(synthetic=True,case='a',site=1,permission=True,withdrawal=False,
        visits=[dict(visit=i,case='a',site=1,day=d,censored=False,analyte='UPCR',
                     value=500,unit='mg/g') for i,d in enumerate((-1,167,169))],
        specimens=[dict(id=3,visit=0,case='a',day=-1)],
        assays=[dict(view=c,measured=True,specimen=3,available=0) for c in 'AB'])

def test_old_failures():
    for k,v in [('permission','false'),('withdrawal',None)]:
        a=toy()
        a[k]=v
        assert readiness.renal(a)
    for k,i,f,v in [('visits',0,'censored',None),('visits',1,'value',True),
                    ('visits',2,'day',float('inf')),('assays',1,'measured','false')]:
        a=toy()
        a[k][i][f]=v
        assert readiness.renal(a)
    readiness.separate(*[{k:[x] for k in 'donor alias scaffold family control study library exposure'.split()} for x in [1,'1']])
    readiness.paired([('a','A',None)*2,('b','A',None)*2])

def test_strict():
    import ln_contracts as c
    for k,v in [('permission','false'),('permission',False),('withdrawal',None)]:
        a=toy()
        a[k]=v
        with pytest.raises(ValueError):c.renal(a)
    for k,i,f,v in [('visits',0,'censored',None),('visits',1,'value',True),
                    ('visits',2,'day',float('inf')),('assays',1,'measured','false'),
                    ('visits',2,'unit','mg'),('visits',1,'case','b'),('assays',0,'available',1),
                    ('visits',2,'day',167),('specimens',0,'visit',2)]:
        a=toy()
        a[k][i][f]=v
        with pytest.raises(ValueError):c.renal(a)
    a=toy()
    a['visits'][2]['value']=800
    assert c.renal(a)==(.5,.5)
    a['visits'][1]['value']=None
    assert c.renal(a)==(.5,None)
    a['specimens']*=2
    with pytest.raises(ValueError):c.renal(a)
    for bad in [1,None,'',' b']:
        with pytest.raises(ValueError):c.disjoint(['1'],[bad])
        with pytest.raises(ValueError):c.barcode([('a','A',bad)*2,('b','A','ok')*2])
    assert c.signal('A',1)==1 and c.signal('B',1) is None
    assert c.signal('B',None) is None
