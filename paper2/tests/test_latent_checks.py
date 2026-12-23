from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import latent_checks as l
import numpy as np

def test_structure():
    a=l.audit()
    assert a['chain_edges']==2 and a['shortcut_edges']==a['closure_pairs']==3
    assert a['closure_difference']==a['permutation_aligned_mismatch']==0
    assert a['permutation_raw_mismatch']>0 and a['missing_root_unobserved_pairs']==2
    assert a['coarse_collision_norm']==0 and a['polynomial_linear_rank']==3>a['coarse_rank']
    assert a['multitarget_environments']==1
    assert a['queries_separating_edge']==1 and a['queries_separating_reachability']==0
    np.testing.assert_allclose(a['root_output_prior_variance'],.01)
    assert a['soft_child_shift']>.5 and a['adjusted_child_shift']==0
    assert a['cancel_min']<1e-12<a['near_cancel_min']<a['lambda_threshold']<a['marginal_or_partial_min']

def test_forecast():
    h=np.linalg.inv(l.I-l.sem())
    np.testing.assert_allclose(l.forecast(np.vstack([h,-h])),[.8,.4])
    a=l.summary()
    assert a['independent_oracle_graph_mse']<a['shared_noise_oracle_graph_mse']
    assert a['independent_oracle_graph_mse']<a['independent_zero_shift_mse']
    try:l.closure(l.I)
    except ValueError:return
    raise AssertionError
