# WP06 · Causal stress tests and retrospective forecasts

Partial · Base `f072f2843f8a15467197ddcebe144b88778b18a3`

Development retained the baseline GSP and selected DCI setting 1. No fits failed. GSP recovered the exact equivalence class in 29/30 chain runs but only 1/30 with cancellation. Error in the direction column counts asserted arrows outside the true compelled set, including unsupported directions. Skeleton SHD counts missing plus extra adjacencies. NA denotes an inapplicable metric or empty denominator.

The selected DCI detected 30/30 deletions but only 7/30 with latent confounding. It made calls in 5/30 noise-only shifts versus 0/30 identical environments. Reduction tests a coefficient change with fixed topology. MCSE uses independent seeds and has limited resolution at boundaries.

Across all six retrospective settings the deletion mixture beat conditioning for four codes and marginalization for one. No code won both. Scores are non-target mean log probabilities in nats. Conditioning and deletion see the target level. With neither model given that level, the observational marginal beat independent marginals for four codes. The parent sensitivity gives each distinct parent set equal mass for the queried target only. Alpha and smoothing sensitivity reuse inspected outcomes.

Remaining work — Distinct conditions, measurement alignment and replicate groups are missing. Verify these before an external forecast or empirical differential network.

Run from paper2 with the recorded versions. Use fresh output directories.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=42
python reviews/20261222T143453Z/graph.py "$OUT" "$WP03_REPLAY" dev
python reviews/20261222T143453Z/graph.py "$OUT" "$WP03_REPLAY" eval
~~~
