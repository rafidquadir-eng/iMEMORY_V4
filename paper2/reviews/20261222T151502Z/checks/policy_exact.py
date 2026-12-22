"""Post hoc WP10 verification. Output exact population Brier areas to stdout.

Integrate over the four equiprobable synthetic roots and every observable
history. For random acquisition, each subset at budget t is equally likely.
The forecast uses the fitted likelihood, the expectation always uses the true
likelihood. No simulation seeds, study records or fitted files are needed.
"""
import csv
import sys
from itertools import combinations, product
import numpy as np

MATCH = np.arange(13)[:, None] % 4 == np.arange(4)
TRUE = .2 + np.array([.6, .54, .48])[np.arange(13) % 3, None] * MATCH
TEST = np.arange(9, 13)


def joint(p, history, observations):
    """Mass of each root together with the observations to date."""
    a = p[list(history)]
    return np.where(np.array(observations)[:, None], a, 1 - a).prod(0) / 4


def entropy(x):
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def acquire(p, w, history, rule):
    mu = p @ w
    if rule == "information":
        score = entropy(mu) - entropy(p) @ w
    elif rule == "coverage":
        distance = np.abs(np.arange(13)[:, None] % 4 - np.array(history) % 4)
        score = distance.min(1).astype(float)
    else:
        score = (p * p) @ w - mu**2
        if rule == "weighted":
            score *= 1 + mu
    score[list(history)] = -np.inf
    return int(np.argmax(np.round(score[:8], 14)))


def risk_curve(p, rule):
    risk = np.zeros(5)
    mass = np.zeros(5)
    tree = {}

    def visit(history, observations, scale):
        t = len(history) - 1
        q = joint(TRUE, history, observations)
        w = joint(p, history, observations)
        w /= w.sum()
        ybar = TRUE[TEST] @ (q / q.sum())
        pred = p[TEST] @ w
        loss = np.mean(ybar * (1 - pred)**2 + (1 - ybar) * pred**2)
        mass[t] += q.sum() * scale
        risk[t] += loss * q.sum() * scale
        if t < 4 and rule != "random":
            choice = acquire(p, w, history, rule)
            tree[history, observations] = choice
            for value in (0, 1):
                visit(history + (choice,), observations + (value,), 1)

    if rule == "random":
        for t in range(5):
            subsets = list(combinations(range(8), t))
            for subset in subsets:
                for values in product([0, 1], repeat=t + 1):
                    visit((8,) + subset, values, 1 / len(subsets))
    else:
        for value in (0, 1):
            visit((8,), (value,), 1)
    np.testing.assert_allclose(mass, 1, rtol=0, atol=1e-12)
    return risk, tree


def main():
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["likelihood", "method", "brier_area", "vs_random"])
    for label, p in [("matched", TRUE), ("misspecified", .1 + .8 * MATCH)]:
        scores, trees = {}, {}
        for method in ("information", "variance", "weighted", "coverage", "random"):
            risk, trees[method] = risk_curve(p, method)
            scores[method] = np.trapezoid(risk, dx=.25)
        if not trees["information"] == trees["variance"] == trees["weighted"]:
            raise AssertionError("Policy actions differ")
        for method, score in scores.items():
            out.writerow([label, method, score, score - scores["random"]])


if __name__ == "__main__":
    main()
