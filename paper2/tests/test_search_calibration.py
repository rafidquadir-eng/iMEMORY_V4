import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
def test_search_controls():
    from search_calibration import trial,upper
    oracle=trial((80,'cut','oracle'))
    assert list(oracle[:,1])==[1,1] and list(oracle[:,5])==[0,0]
    assert not trial((90,'cut','empty'))[:,1].any()
    assert .05>upper(0,1000,90)>upper(0,1000,1)
