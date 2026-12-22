import pytest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import run_cycle_checks as suite
from development import cosine
from jump_replay import gct

def test_wrong_board():
    h=suite.known|{suite.old+'::test_fault_fixture'}
    c={suite.extra+'::test_fault','a.py::new'}
    suite.verify(h|c,c,h,suite.known)
    for curr,wrong in [(c,h),(c,set()),(c-{'a.py::new'},suite.known)]:
        with pytest.raises(RuntimeError):suite.verify(h|c,curr,h,wrong)
    from check_review_index import verify_index
    with pytest.raises(ValueError,match='board'):verify_index(Path(__file__).resolve().parents[1],'reviews/20261222T144608Z/INDEX.csv')

def test_parser(tmp_path):
    p=tmp_path/'bad.gct'
    p.write_text('#1.3\n737\t6149\t1\t8\nid\tname\tx\n')
    with pytest.raises(AssertionError):gct(p,'compound')
    np.testing.assert_allclose(cosine(np.array([[0,1],[0,-1],[1,0]])),[[1,-1,0],[-1,1,0],[0,0,1]])
    with pytest.raises(AssertionError):cosine(np.zeros((1,3)))
