from pathlib import Path
import hashlib,sys
from copy import deepcopy
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import readiness as r
from structural_checks import orientations

def example():
    visits=[dict(visit=k,case='fixture',day=d,site=1,value=v,unit=u,analyte='UPCR',censored=False)
            for k,(d,v,u) in enumerate([(-1,1000,'mg/g'),(170,1,'mg/mg'),(168,2,'mg/mg')])]
    assays=[dict(specimen=3,view=k,available=0,measured=True) for k in 'AB']
    return dict(case='fixture',site=1,synthetic=True,permission=True,withdrawal=False,visits=visits,
                specimens=[dict(id=3,visit=0,day=-1,case='fixture')],assays=assays)

def test_renal():
    d=example()
    assert r.renal(d)==(1.,2.)
    for field in ['visits','specimens','assays']:
        bad=deepcopy(d)
        bad[field].append(bad[field][0])
        with pytest.raises(ValueError):r.renal(bad)
    for key,ix,attr,val in [
        ('visits',2,'site',2),('visits',0,'day',1),('visits',2,'unit','other'),('visits',2,'analyte','albumin'),
        ('visits',2,'value',np.nan),('visits',2,'censored',True),('visits',2,'value',None),
        ('specimens',0,'visit',3),('specimens',0,'case','other'),('assays',0,'measured',False),
        ('assays',1,'available',1),('assays',1,'specimen',4),('assays',0,'view','B')]:
        bad=deepcopy(d)
        bad[key][ix][attr]=val
        with pytest.raises(ValueError):r.renal(bad)
    for k in ['permission','withdrawal','synthetic']:
        with pytest.raises(ValueError):r.renal({**d,k:not d[k]})

def test_route():
    m=np.arange(10,dtype=float).reshape(5,2)**2
    edges=[(0,1),(1,2),(0,3),(3,4)]
    modules=np.array([0,0,0,1,1])
    x=dict(measured=m,units='synthetic')
    labels=np.arange(5)
    def call(x=x,e=edges,g=modules,l=labels,t=[0,1,2]):return r.route(x,e,g,l,t)
    mu,ref=call()
    np.testing.assert_allclose(ref,call(e=edges[::-1],l=-labels)[1])
    p=np.array([1,3,4,2,0])
    inv=np.argsort(p)
    np.testing.assert_allclose(ref,call(dict(x,measured=m[p]),[(inv[i],inv[j]) for i,j in edges],modules[p],labels[p],inv[:3])[1])
    a=m.copy()
    a[-1]*=3
    changed,resp=call(dict(x,measured=a))
    assert np.array_equal(mu,changed) and not np.allclose(ref,resp)
    assert not np.allclose(ref,call(dict(x,measured=m[:,::-1]))[1])
    assert not np.allclose(ref,call(g=1-modules)[1])
    for z in [dict(x,batch=labels),dict(x,units='bad'),dict(x,measured=None),dict(x,outcome=labels)]:
        with pytest.raises(ValueError):call(z)
    for edge in [(0,0),(4,0),(3,5),(0,1)]:
        with pytest.raises(ValueError):call(e=edges+[edge])

def test_linkage():
    d={k:[1] for k in 'donor alias scaffold family control study library exposure'.split()}
    t={k:[2] for k in d}
    r.separate(d,t)
    for k in d:
        with pytest.raises(ValueError):r.separate(d,{**t,k:[1]})
    a=(0,0,1)*2
    b=(1,0,1)*2
    r.paired([a,b])
    for bad in [[a],[a,b,b],[a,(1,0,1,1,2,1)]]:
        with pytest.raises(ValueError):r.paired(bad)

def test_select():
    c=[(i,1,True) for i in range(3)]
    assert r.choose(c,{0:1})==r.choose(c,{0:2})==2
    for extra in [(0,1,True),(3,2,True),(3,1,False)]:
        with pytest.raises(ValueError):r.choose(c+[extra],{})
    assert len(list(orientations([(0,1),(1,2)])))==3

def test_fields(tmp_path):
    p=tmp_path/'out.csv'
    p.write_text('task,n,loss\ntrial,12,1\n')
    digest=lambda:hashlib.sha256(p.read_bytes()).hexdigest()
    r.export(p,digest())
    s=tmp_path/'alias.csv'
    s.symlink_to(p)
    with pytest.raises(ValueError):r.export(s,digest())
    with pytest.raises(ValueError):r.export(p,'bad')
    for v in ['id,n,loss','task,n,prediction','task,n,loss\n/path,12,1','task,n,loss\nhttps://invalid,12,1','\x00','task,n,loss\ntrial,1,1']:
        p.write_text(v)
        with pytest.raises(ValueError):r.export(p,digest())

def test_wind():
    from wind_review import choose
    obs={1:1.,21:0.,81:2.}
    pool=[3,30,60,77]
    for method in ['variance','diversity','disagreement','energy','class']:
        actions=[]
        for hidden in [0.,100.]:
            all_y={**obs,**dict.fromkeys(pool,hidden)}
            actions.append(choose({i:all_y[i] for i in obs},pool,method))
        assert actions[0]==actions[1] and actions[0] in pool
    for bad in [[],pool+[1],pool+[3]]:
        with pytest.raises(ValueError):choose(obs,bad,'variance')
