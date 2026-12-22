"""Reconstruct WP05 ridge and compare two scoring units, post hoc.

Usage: python checks/ridge_weight.py BARE_GIT_DIR > supplement/ridge_weight.csv
Use the same NumPy, NetworkX, pandas and scikit-learn versions as the frozen
probe. Read only pinned Git blobs, never write per-row inputs or predictions.

Drops are random-row score minus grouped score. Weighting changes scoring
only. Each linked-component resample is shared across splits, seeds and
weights. Percentiles describe fixed fits and folds, without retraining.
"""
import csv
import hashlib
import io
import subprocess
import sys

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

REV = "1e4771327e8526b083d658845e700addc8a2c82e"
SEEDS = (42, 43, 44)
# Existing WP05 row-weighted point and interval, regression checks only.
EXPECTED = {
    "family": (0.433011943, 0.192836898, 0.480891928),
    "connected": (0.345713566, 0.125819351, 0.424078885),
}


def read_export(gitdir):
    def read(name, sha):
        raw = subprocess.check_output(
            ["git", "--git-dir", gitdir, "show", f"{REV}:stage1/{name}"]
        )
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("unexpected input checksum")
        return io.BytesIO(raw)

    df = pd.read_csv(read(
        "metadata_v4.csv",
        "259569032a58aec4b82679dbf80845bb19fe99c703ab5ea44433fbbcacbfc3ab"
    ))
    x = np.load(read(
        "embeddings_v4.npy",
        "ea73e77c706524ee0b470ba5f3809d0559737e09ce6c034b42d894dc6e1fc35f"
    ), allow_pickle=False)
    if (x.shape != (45670, 128) or not np.isfinite(x).all()
            or not np.array_equal(df.embedding_idx, np.arange(len(x)))
            or not df.lmdb_key.is_unique):
        raise ValueError("invalid export alignment")
    names = df.lmdb_key.str.partition("_")[0].str.replace(
        r"^E-GEOD-", "GSE", regex=True
    )
    if not df.groupby(names).label.nunique().eq(1).all():
        raise ValueError("ambiguous family label")
    _, family, sizes = np.unique(names, return_inverse=True, return_counts=True)
    # Collapse the bipartite family-vector graph to family connections.
    graph = nx.Graph()
    graph.add_nodes_from(range(len(sizes)))
    first = {}
    for row, group in zip(x, family):
        graph.add_edge(group, first.setdefault(row.tobytes(), group))
    lookup = {i: min(c) for c in nx.connected_components(graph) for i in c}
    linked = np.array([lookup[i] for i in family])
    _, unit = np.unique(linked, return_inverse=True)
    if (len(sizes), len(first), len(lookup), unit.max()+1) != (829, 45504, 829, 798):
        raise ValueError("unexpected family or duplicate structure")
    return x.astype(float), df.label.to_numpy(), family, sizes, linked, unit


def predict(x, y, groups, seed):
    splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
    cv = splitter(n_splits=5, shuffle=True, random_state=seed)
    predictions = np.full_like(y, -1)
    # One-hot targets are affine-equivalent for argmax to +/-1 coding
    # with an unpenalized intercept. Solve centered normal equations.
    targets = np.eye(6)[y]
    for tr, te in cv.split(x, y, groups):
        if groups is not None and np.intersect1d(groups[tr], groups[te]).size:
            raise ValueError("group crossed split")
        if (predictions[te] != -1).any() or np.unique(y[tr]).size != 6:
            raise ValueError("invalid fold")
        mu, sd = x[tr].mean(0), x[tr].std(0)
        sd[sd == 0] = 1.
        train = (x[tr] - mu) / sd
        offset = targets[tr].mean(0)
        beta = np.linalg.solve(
            train.T @ train + np.eye(x.shape[1]),
            train.T @ (targets[tr] - offset),
        )
        predictions[te] = ((x[te] - mu) / sd @ beta + offset).argmax(1)
    if (predictions < 0).any():
        raise ValueError("incomplete out-of-fold predictions")
    return predictions


def main(gitdir):
    x, y, family, sizes, linked, unit = read_export(gitdir)
    k = int(unit.max() + 1)
    draws = np.random.default_rng(5050).choice(k, (2000, k), replace=True)
    # First row gives the unresampled point estimate.
    multiplicity = np.zeros((1 + len(draws), k))
    multiplicity[0] = 1
    np.add.at(multiplicity, (np.arange(1, len(draws)+1)[:, None], draws), 1)
    support = np.zeros((k, 6))
    np.add.at(support, (unit, y), 1)
    valid = (multiplicity @ support > 0).all(1)
    if not valid[0] or valid.sum() <= 1:
        raise ValueError("insufficient class support")
    multiplicity = multiplicity[valid]
    scores = {}
    for design, groups in (("row", None), ("family", family), ("connected", linked)):
        by_seed = []
        for seed in SEEDS:
            pred = predict(x, y, groups, seed)
            weighted_scores = []
            for weight in (np.ones(len(y)), 1 / sizes[family]):
                cm = np.zeros((k, 6, 6))
                np.add.at(cm, (unit, y, pred), weight)
                pooled = (multiplicity @ cm.reshape(k, 36)).reshape(-1, 6, 6)
                tp = np.diagonal(pooled, axis1=1, axis2=2)
                f1 = 2 * tp / (pooled.sum(1) + pooled.sum(2))
                weighted_scores.append(f1.mean(1))
            by_seed.append(weighted_scores)
        scores[design] = np.mean(by_seed, axis=0)
    output = []
    for design in EXPECTED:
        row, weighted = scores["row"] - scores[design]
        for contrast, v in (
            ("row_drop", row),
            ("family_weighted_drop", weighted),
            ("row_minus_family_weighted_drop", row - weighted),
        ):
            values = np.r_[v[0], np.percentile(v[1:], [2.5, 97.5], method="linear")]
            if not np.isfinite(values).all():
                raise ValueError("nonfinite contrast")
            if contrast == "row_drop":
                np.testing.assert_allclose(values, EXPECTED[design], rtol=0, atol=1e-8)
            output.append([design, contrast, *(f"{a:.10f}" for a in values),
                           valid.sum()-1, (~valid).sum()])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["split", "contrast", "estimate", "low", "high",
                     "valid_draws", "invalid_draws"])
    writer.writerows(output)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(sys.argv[1])
