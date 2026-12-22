"""Paired Gaussian positive and shuffled controls. No file inputs."""
import csv
from pathlib import Path
import numpy as np

D, K, L, NOISE = 12, 2, 3, .35
RIDGE, NPROBE, NTEST = .05, 512, 2048
NFIT = (8, 32, 256)
SEEDS = tuple(range(42, 62))
OUT = Path(__file__).resolve().parents[1] / 'results/paper2/paired'


def simulate(rng, n):
    # Truth is retained solely in this simulator and separate evaluation probes.
    s = rng.normal(size=(n, K))
    private = [rng.normal(size=(n, L)) for _ in range(2)]
    views = []
    for p in private:
        q, _ = np.linalg.qr(rng.normal(size=(D, K + L)))
        views.append(np.column_stack([s, p]) @ q.T + NOISE*rng.normal(size=(n, D)))
    return views, s, private


def invroot(x):
    v, u = np.linalg.eigh(x + RIDGE*np.eye(D))
    return (u/np.sqrt(v)) @ u.T


def fit(x, y):
    """Ridge-regularized CCA directions using only paired views."""
    assert x.shape == y.shape and x.shape[1] == D
    m = len(x) - 1
    a = x - x.mean(axis=0)
    b = y - y.mean(axis=0)
    w, z = invroot(a.T @ a / m), invroot(b.T @ b / m)
    u, _, vt = np.linalg.svd(w @ (a.T @ b / m) @ z)
    return (w @ u[:, :K], z @ vt.T[:, :K])


def private_axes(x, ws):
    a = x - x.mean(axis=0)
    q = np.linalg.qr(ws)[0]
    residual = a - (a @ q) @ q.T
    _, _, vt = np.linalg.svd(residual, full_matrices=False)
    private = vt.T[:, :L]
    assert np.allclose(private.T @ q, 0., atol=1e-9)
    return private


def heldout_r2(features, target):
    """Separate linear probe trained on its own calibration set."""
    x = np.column_stack([features, np.ones(len(features))])
    w = np.linalg.lstsq(x[:NPROBE], target[:NPROBE], rcond=None)[0]
    pred = x[NPROBE:] @ w
    test = target[NPROBE:]
    assert len(test) == NTEST
    return 1 - ((pred-test)**2).sum() / ((test-test.mean(axis=0))**2).sum()


def run_seed(seed, n):
    gen, perm = [np.random.default_rng(s) for s in np.random.SeedSequence([seed,n]).spawn(2)]
    views, s, p = simulate(gen, n+NPROBE+NTEST)
    x, y = (v[:n] for v in views)
    idx = perm.permutation(n)
    while np.any(idx == np.arange(n)):
        idx = perm.permutation(n)
    for mode, b in [('paired', y), ('shuffled', y[idx])]:
        weights = fit(x, b)
        scores = []
        for v, target, ws in zip(views, p, weights):
            wp = private_axes(v[:n], ws)
            h, g = v[n:] @ ws, v[n:] @ wp
            scores.append([heldout_r2(h,s[n:]), heldout_r2(g,target[n:]),
                           heldout_r2(h,target[n:]), heldout_r2(g,s[n:])])
        yield mode, np.mean(scores, axis=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    names = ['shared_r2','private_r2','private_from_shared_r2','shared_from_private_r2']
    for n in NFIT:
        trials = [dict(run_seed(seed,n)) for seed in SEEDS]
        for mode in ['paired', 'shuffled']:
            z = np.stack([r[mode] for r in trials])
            assert z.shape == (len(SEEDS),len(names)) and np.isfinite(z).all()
            row = dict(fit_pairs=n, probe=NPROBE, test=NTEST, seeds=len(SEEDS), mode=mode,
                       oracle_population_r2=1/(1+NOISE**2))
            for name, vals in zip(names, z.T):
                row[name+'_mean'] = vals.mean()
                row[name+'_sd'] = vals.std(ddof=1)
            rows.append(row)
    with (OUT/'benchmark.csv').open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
