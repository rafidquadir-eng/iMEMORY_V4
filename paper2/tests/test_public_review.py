"""Public replay checks, separate from the private six-test manuscript suite."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from src.conditional_check import compare
from src.paired_deltas import differences

R = Path("results/paper2")
S = Path("data_public/sachs")


def table(name):
    return pd.read_csv(R/(name+".csv"))


def test_split_pairs():
    scores = table("probe/scores")
    result = table("probe/paired_deltas")
    pd.testing.assert_frame_equal(result, pd.DataFrame(differences(scores.to_dict("records"))))
    assert len(result) == 6
    for row in result.itertuples():
        wide = scores[scores.model == row.model].pivot(index="seed", columns="scheme", values="macro_f1")
        d = wide.row - wide[row.contrast.removeprefix("row_minus_")]
        np.testing.assert_allclose([row.seed_42,row.seed_43,row.seed_44], d)
        np.testing.assert_allclose([row.mean,row.minimum,row.maximum], [d.mean(), d.min(), d.max()])


@pytest.mark.parametrize('bad', ['duplicate', 'absent', 'unknown', 'nan', 'negative'])
def test_invalid_pairing(bad):
    data = table("probe/scores").to_dict("records")
    if bad == 'duplicate':
        data.append(data[0])
    elif bad == 'absent':
        data.pop()
    elif bad == 'unknown':
        data[0]['seed'] = 99
    else:
        data[0]['macro_f1'] = float('nan') if bad == 'nan' else -1
    with pytest.raises(ValueError):
        list(differences(data))


def test_overlap_and_summary():
    setup = json.loads((R/'probe/setup.json').read_text())
    assert setup['families_single_label'] == setup['families'] == 829
    assert not setup['independent_encoder_evaluation']
    f = table('probe/folds')
    assert len(f) == 45 and not f.duplicated(['scheme','seed','fold']).any()
    assert f.test_classes.eq(6).all() and (f.n_train+f.n_test).eq(setup['rows']).all()
    groups = f.groupby(['scheme','seed'])
    assert groups.n_test.sum().eq(setup['rows']).all()
    assert not f[f.scheme!='row'].families_shared.any()
    assert not f[f.scheme=='connected'].rows_exact_seen.any()
    pd.testing.assert_frame_equal(groups[['rows_family_seen','rows_exact_seen']].sum().reset_index(),
                                  table('probe/overlap'))
    scores = table('probe/scores')
    agg = scores.groupby(['scheme','model']).macro_f1.mean()
    np.testing.assert_allclose(agg,table('probe/summary').set_index(['scheme','model']).loc[agg.index].mean_macro_f1)
    null = table('probe/family_null')
    assert set(null.scheme) == {'row','connected'} and null.shuffles.eq(1000).all()
    for r in null.itertuples():
        expected = scores[(scores.seed==42)&(scores.model=='nearest')&(scores.scheme==r.scheme)]
        assert math.isclose(r.actual,expected.macro_f1.item())


def test_graph_references():
    e = table('gsp_edges')
    assert len(e)==165 and e.replicates.eq(100).all()
    assert ((e.forward+e.reverse)<=e.frequency+1e-12).all()
    manifest=json.loads((S/'manifest.json').read_text())
    for row in table('gsp_summary').itertuples():
        path=S/row.reference
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['files'][row.reference]['sha256']
        ref=set(map(frozenset,pd.read_csv(path).values))
        sel=e[(e.alpha==row.alpha)&e.selected]
        learned=set(map(frozenset,sel[['a','b']].values))
        assert row.learned==len(learned) and row.matches==len(learned&ref)
        assert row.skeleton_shd==len(learned^ref)
        assert row.compelled==sum(sel.orientation!='undirected')
        assert math.isclose(row.precision,row.matches/len(learned))
        assert math.isclose(row.recall,row.matches/len(ref))


def test_conditionals_normalized_and_independent_target():
    rng=np.random.default_rng(4)
    train=rng.integers(0,3,size=(35,4))
    x=np.array(list(itertools.product(range(3),repeat=4)))
    g=nx.empty_graph(4)
    g.add_edges_from([(0,1),(1,2)])
    for j in g:
        scores=compare(g,train,x,j)
        for s in scores:
            for value in range(3):
                assert math.isclose(np.exp(s[x[:,j]==value]).sum(),1,abs_tol=1e-12)
        if j==3:
            np.testing.assert_allclose(scores[0],scores[1])
            np.testing.assert_allclose(scores[0],scores[2])
    g.add_edge(0,2)
    with pytest.raises(ValueError):
        compare(g, train, x, 0)


def test_same_information_comparison():
    e=table('gsp_edges').query('alpha==0.01 and selected')
    g=nx.from_pandas_edgelist(e,'a','b')
    assert nx.is_forest(g) and e.orientation.eq('undirected').all()
    a=table('intervention')
    assert a.orientations.eq(math.prod(map(len,nx.connected_components(g)))).all()
    b=table('conditional_check')
    m=a.merge(b,on=['code','target','n'],validate='one_to_one')
    assert len(m)==len(a)==len(b)==5 and m.n.sum()==3600
    np.testing.assert_allclose(m.truncated_nll_x,m.truncated_nll_y,atol=1e-10,rtol=0)
    np.testing.assert_allclose(m.gain_vs_conditional,m.conditional_nll-m.truncated_nll_y)
    np.testing.assert_allclose(m.gain_vs_marginal,m.baseline_nll-m.truncated_nll_y)
    assert sum(m.gain_vs_conditional>0)==4 and sum(m.gain_vs_marginal>0)==1
    assert not ((m.gain_vs_conditional>0)&(m.gain_vs_marginal>0)).any()


def test_simulation_counts():
    d=table('dci')
    assert len(d)==200 and d.groupby(['n','changed']).seed.nunique().eq(50).all()
    assert (d.any_edge==(d.hit|(d.extras>0))).all()
    p=table('paired/benchmark')
    assert len(p)==6 and p.seeds.eq(20).all() and p.test.eq(2048).all()
    assert set(p['mode'])=={'paired','shuffled'}
