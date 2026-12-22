"""Post hoc same-information control on the discrete Sachs forest.

Independently reconstruct the smoothed forest joint from singleton and pair
margins. Average truncations over roots, collapsing orientations outside the
target component. Output aggregate natural log scores only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.special import logsumexp

OUT = Path('results/paper2')


def compare(graph, train, x, t):
    if not nx.is_forest(graph) or set(graph) != set(range(train.shape[1])):
        raise ValueError('Expected a forest covering every column')
    if not (np.isin(train, [0, 1, 2]).all() and np.isin(x, [0, 1, 2]).all()):
        raise ValueError('Unexpected discrete level')
    one = {i: np.log((np.bincount(train[:, i], minlength=3) + 1/3) /
                     (len(train) + 1)) for i in graph}
    two = {}
    for i, j in graph.edges:
        n = np.bincount(3*train[:, i]+train[:, j], minlength=9).reshape(3, 3)
        two[i, j] = np.log((n + 1/9) / (len(train)+1))
        two[j, i] = two[i, j].T

    def joint(y):
        return (sum((1-graph.degree[i])*one[i][y[:, i]] for i in graph)
                + sum(two[i, j][y[:, i], y[:, j]] for i, j in graph.edges))

    logp = joint(x)
    conditional = logp - one[t][x[:, t]]
    terms = []
    for k in range(3):
        y = x.copy()
        y[:, t] = k
        terms.append(joint(y))
    marginal = logsumexp(terms, axis=0)
    # Root at target has weight 1/N. Each other parent is weighted by the
    # number of roots on that neighbor's side when target is removed.
    component = graph.subgraph(nx.node_connected_component(graph, t)).copy()
    component.remove_node(t)
    scores, weights = [conditional], [1]
    for j in graph[t]:
        scores.append(logp - two[j, t][x[:, j], x[:, t]] + one[j][x[:, j]])
        weights.append(len(nx.node_connected_component(component, j)))
    assert sum(weights) == len(component)+1
    truncated = logsumexp(scores, b=np.array(weights)[:, None], axis=0) - np.log(sum(weights))
    return marginal, conditional, truncated


def main():
    data = pd.read_csv('data_public/sachs/sachs.interventional.txt', sep=r'\s+')
    names = list(data.columns[:-1])
    edge = pd.read_csv(OUT/'gsp_edges.csv').query('selected and alpha==0.01')
    assert edge.orientation.eq('undirected').all()
    g = nx.empty_graph(len(names))
    g.add_edges_from((names.index(e.a), names.index(e.b)) for e in edge.itertuples())
    train = data.loc[data.INT == 0, names].values-1
    prior = pd.read_csv(OUT/'intervention.csv').set_index('code', verify_integrity=True)
    assert set(prior.index) == set(data.INT.unique())-{0}
    result = []
    for code, group in data[data.INT > 0].groupby('INT'):
        ref = prior.loc[code]
        assert ref.target == names[code-1] and len(group) == ref.n
        m, c, t = compare(g, train, group[names].values-1, int(code)-1)
        np.testing.assert_allclose([-m.mean(), -t.mean()], [ref.baseline_nll, ref.truncated_nll],
                                   rtol=0, atol=1e-10)
        result.append(dict(code=code, target=ref.target, n=len(group),
                           conditional_nll=-c.mean(), truncated_nll=-t.mean(),
                           gain_vs_conditional=(t-c).mean(), gain_vs_marginal=(t-m).mean()))
    pd.DataFrame(result).to_csv(OUT/'conditional_check.csv', index=False)


if __name__ == '__main__':
    main()
