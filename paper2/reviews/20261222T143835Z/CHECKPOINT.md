# WP08 · Simulated shift prediction

Partial · Base `92ddc1a4ac85c66e6dce1f686127a71ecbc973ff`

Each synthetic identity is a channel and continuous intensity. Mechanisms recur. Two contexts per identity have equal weight. A linear variational bottleneck with the true chain mask did not improve the mean squared shift error over ridge. Error differences are small relative to Monte Carlo uncertainty. The discrepancy penalty compares four simulated samples per setting. Its result cannot establish recovery of latent mechanisms.

We align axes by calibration only. Closure errors count mismatches on six ordered off-diagonal pairs. The free model has an empty structural graph by design. Target accuracy and reachability are inapplicable to ordinary regressors. Zero predictions leave 48 cosine and 48 Pearson values undefined per seed. Signed top two uses stable index ties. Times vary by environment.

The assumptions of Uhler and Zhang section 3.2 (https://arxiv.org/abs/2511.04790v1) are unverified. The general guarantee concerns reachability and targets up to permutation. Direct edges need the further conditional dependence property in Theorem 21.

Remaining work — Qualify measured features, matched controls and pre-exposure descriptors before any empirical study.

Run from paper2 with the recorded versions. Use fresh output directories.

~~~sh
# Also install autograd 1.8.0 in the isolated environment.
SCRIPT="$PWD/reviews/20261222T143835Z/shift.py"
(cd "$EMPTY_DEV" && OPENBLAS_NUM_THREADS=1 python "$SCRIPT" dev)
(cd "$EMPTY_EVAL" && OPENBLAS_NUM_THREADS=1 python "$SCRIPT" eval)
~~~
