"""Synthetic fixtures only. No imports of patient data."""
import math
from dataclasses import dataclass,replace
import pytest
import numpy as np

@dataclass(frozen=True)
class Mock:
    day:int
    value:float
    unit:str='g/g'
    assay:str='UPCR'
    censor:bool=False
    observed:bool=True

def measure(x):
    factor={'g/g':1.,'mg/g':.001}.get(x.unit)
    if x.assay!='UPCR' or x.censor or not x.observed or not factor:return None
    if not math.isfinite(x.value) or x.value<=0:return None
    return math.log(x.value*factor)

def flow(visits,assays,first_treatment):
    # Illustrative windows only. Fail on a tie rather than selecting by response.
    base=[v for v in visits if -14<=v.day<=0 and v.day<first_treatment]
    if not base:return 'baseline'
    i=max(v.day for v in base)
    base=[v for v in base if v.day==i]
    if len(base)!=1 or measure(base[0]) is None:return 'ambiguous baseline'
    available={k for k,t,measured in assays if measured and i<=t<=0 and t<first_treatment}
    if len(available)<2:return 'unpaired'
    post=[v for v in visits if abs(v.day-168)<=14]
    if not post:return 'lost'
    distance=min(abs(v.day-168) for v in post)
    chosen=[v for v in post if abs(v.day-168)==distance]
    if len(chosen)!=1 or measure(chosen[0]) is None:return 'endpoint'
    return 'supported'

x=Mock(0,1.)
y=Mock(168,1000,'mg/g')
views=[('A',0,True),('B',0,True)]
def test_time_and_support():
    assert measure(x)==measure(y)
    assert flow([x,y],views,1)=='supported'
    assert flow([x,y],views,0)=='baseline'
    assert flow([x,x,y],views,1)=='ambiguous baseline'
    assert flow([x,y],views[:1]+[('B',1,True)],2)=='unpaired'
    assert flow([x,y],views[:1]+[('B',0,False)],1)=='unpaired'
    assert flow([x,replace(y,day=84)],views,1)=='lost'
    assert flow([x,y,y],views,1)=='endpoint'

@pytest.mark.parametrize('bad',[dict(value=0),dict(value=float('nan')),dict(unit='mg'),
    dict(assay='albumin'),dict(censor=True),dict(observed=False)])
def test_invalid(bad):
    assert flow([x,replace(y,**bad)],views,1)=='endpoint'

def test_absorption():
    # A linear decoder can absorb this latent action exactly.
    r=np.random.default_rng(903)
    z=r.normal(size=(30,3));decoder=r.normal(size=(3,6))
    mat=np.array([[0,.7,0],[0,0,-.5],[0,0,0]])
    transform=np.eye(3)+mat+mat@mat
    np.testing.assert_allclose((z@transform)@decoder,z@(transform@decoder),atol=1e-12)
