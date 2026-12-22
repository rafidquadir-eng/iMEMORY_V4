# WP05 · Frozen split sensitivity and training eligibility

Partial · Base `f072f2843f8a15467197ddcebe144b88778b18a3`

The frozen ridge macro F1 decline was 0.4330 for families and 0.3457 for linked groups. The 2000 paired component draws estimate conditional variation at fixed fits and folds. 0 draws lacked class support. Neither donor independence nor exposure-free performance follows.

The train-only family lookup scored 0.9990 on random rows. It falls back to the training majority on unseen families. Equal family weighting changed ridge means to 0.2951, 0.2523 and 0.2658 across row, family and linked splits. The two label controls use fixed seed-42 neighbors. Movable counts families in bins containing multiple labels. The changed fraction measures actual reassignment. Row composition can still change.

Pipes delimit class order 0–5. Weighted confusions flatten truth first, then prediction. Unweighted confusion cells are omitted. The signed-zero and rounding diagnostics never define identity. This analysis is post hoc.

Remaining work — Track A complete. Track B requires a traceable builder, independent features, lawful use and pretraining boundaries.

Run from paper2 with the recorded versions. Use fresh output directories.

~~~sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python reviews/20261222T143549Z/split.py "$V4_GIT" "$NEW_OUTPUT"
~~~
