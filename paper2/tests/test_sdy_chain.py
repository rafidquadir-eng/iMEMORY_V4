import sys, json
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import verify_sdy as v
from orchestrate import cases,accept

def test_inventory_changes():
    text=json.dumps(dict(raw=list(v.known)+['a'],current=['a'],matched=list(v.known)+['b']))+'\n'
    text+=''.join('FAILED '+n+'\n' for n in v.known)+'1 passed\n7 passed\n1 passed'
    assert v.inventory(text)['current']==['a']
    for broken in (text+'\n1 xfailed',text.replace('FAILED','missing',1),
                   text.replace('["a"]','["a", "a"]'),text.replace('1 passed','2 passed')):
        with pytest.raises(ValueError):v.inventory(broken)

def test_review_challenges():
    rows=cases()
    assert len(rows)==15 and [j for j,t in enumerate(rows) if accept(t)]==[3,4,7,9,11]
