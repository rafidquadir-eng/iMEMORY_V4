import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from parse_development import forecast, recognition, calibrated, credit
def test_parse():
    y=np.random.default_rng(42).normal(size=(5,4,8))
    for joint in (True,False):
        assert calibrated(np.zeros_like(y),joint)==0
        assert calibrated(np.ones_like(y),joint)==1
        assert forecast(y,joint)[0]>0
        assert forecast(np.zeros_like(y),joint).sum()==0
        np.testing.assert_allclose(forecast(y,joint),forecast(y[::-1,::-1],joint))
        b=y.copy()
        b[0]+=40
        if joint:b[:,0]+=20
        assert calibrated(y[1:,int(joint):],joint)==calibrated(b[1:,int(joint):],joint)
    assert recognition(np.tile(np.eye(4),(5,1,1)))[0]==1
    assert recognition(np.zeros_like(y))[0]==.25
    assert credit(np.array([[[1,1],[0,1]]]))==.25
    assert recognition(y)[0]>=0
    for bad in [y[:2],y[:,:2],np.full_like(y,np.nan)]:
        try:forecast(bad,True)
        except ValueError:continue
        raise AssertionError
if __name__=='__main__':
    test_parse()
    print('Synthetic Parse checks passed')
