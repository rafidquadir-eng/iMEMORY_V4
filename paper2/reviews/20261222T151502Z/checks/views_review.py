"""WP09 synthetic reanalysis using Cholesky whitening for regularized CCA.

Reconstruct the generator in original draw order. Estimate each projection
on rows 0:200, fit the intended latent probe on 200:300, test on 300:500.
The paired contrasts and unnormalized MSE are post hoc diagnostics.
"""
import csv
import sys
import numpy as np


def evaluate(seed, case):
    rng = np.random.default_rng(seed)
    latent, private_x, private_y = rng.normal(size=(3, 500, 1))
    batch = rng.choice([-2., 2.], (500, 1)) * (case == "batch")

    def draw(private):
        load = rng.normal(size=(3, 6))
        load /= np.linalg.norm(load, axis=1, keepdims=True)
        shared = (.25 if case == "weak" else 1.) * latent
        z = np.hstack([shared, private, batch])
        return z @ load + rng.normal(0, .5, (500, 6))

    x, y = draw(private_x), draw(private_y)
    x -= x[:200].mean(0)
    y -= y[:200].mean(0)
    X, Y = x[:200], y[:200]
    qx, qy = [np.linalg.inv(np.linalg.cholesky(a.T @ a + 20 * np.eye(6)))
              for a in (X, Y)]
    u, _, vt = np.linalg.svd(qx @ X.T @ Y @ qy.T)
    xt = x @ qx.T @ u[:, 0]
    yt = y @ qy.T @ vt[0]

    def forecast(a):
        fit = a[:200]
        pred = np.outer(a[300:], fit @ Y / (fit @ fit))
        mse = np.mean((y[300:] - pred)**2)
        return 1 - mse / np.mean(y[300:]**2), mse

    xp = x @ np.linalg.eigh(X.T @ X)[1][:, -1]
    x_to_y, mse = forecast(xt)
    delta = x_to_y - forecast(xp)[0]
    slope, intercept = np.polyfit(yt[200:300], latent[200:300, 0], 1)
    errors = latent[300:, 0] - slope * yt[300:] - intercept
    baseline = latent[300:, 0] - latent[200:300].mean()
    latent_r2 = 1 - np.sum(errors**2) / np.sum(baseline**2)
    return x_to_y, latent_r2, delta, mse


def main():
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["case", "metric", "seeds", "mean", "mcse", "positive_count"])
    data = {case: np.array([evaluate(seed, case) for seed in range(920, 930)])
            for case in ("base", "weak", "batch")}
    data["batch_minus_base"] = data["batch"] - data["base"]
    names = ("x_to_y", "latent_z", "cca_minus_pca", "forecast_mse")
    for case, scores in data.items():
        for name, a in zip(names, scores.T):
            mcse = np.std(a, ddof=1) / np.sqrt(len(a))
            out.writerow([case, name, len(a), a.mean(), mcse, int(np.sum(a > 0))])


if __name__ == "__main__":
    main()
