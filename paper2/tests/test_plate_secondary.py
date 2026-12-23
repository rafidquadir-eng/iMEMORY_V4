import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from plate_secondary import plate_splits,batch_labels

def test_no_plate_or_analog():
    assert len(set(batch_labels([{1},{1,2},{2}])))==1
    z=np.arange(150)%80
    c=[{i//3} for i in range(150)]
    l=[{i//5} for i in range(150)]
    seen=[]
    for _,tr,te in plate_splits(c,l,z):
        assert set(z[tr]).isdisjoint(z[te]) and len(tr)>0
        for view in (c,l):
            assert not any(view[a]&view[b] for a in tr for b in te)
        seen.extend(te)
    assert sorted(seen)==list(range(150))
