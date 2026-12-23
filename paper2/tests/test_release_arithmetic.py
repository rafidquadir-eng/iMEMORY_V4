from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reconcile_evidence import compare,rate
from latent_control import fit,one_view

def test_bad_metric():
    compare(rate(2,4),.5)
    assert rate(2,0) is None
    with pytest.raises(AssertionError):compare(.005,.5)

def test_view_dropout():
    x=np.random.default_rng(42).normal(size=(100,6))
    m,_=fit(x[:60,:3],x[:60,3:],42,'tanh')
    p=one_view(m,x[60:,:3])
    for y in [np.nan,0,99]:
        x[60:,3:]=y
        np.testing.assert_array_equal(one_view(m,x[60:,:3]),p)
    assert not np.allclose(p,one_view(m,-x[60:,:3]))
