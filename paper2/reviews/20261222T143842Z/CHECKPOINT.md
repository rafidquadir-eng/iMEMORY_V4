# WP10 · Retrospective policy simulation

Complete · Base `92ddc1a4ac85c66e6dce1f686127a71ecbc973ff`

Information gain, variance and weighted variance tied on mean area under both likelihoods. The information policy had lower average sealed Brier area than random under correct specification and higher average area under misspecification. Paired uncertainty limits any ranking. The oracle sees sealed outcomes only in a separate exhaustive hindsight comparison. Regret measures excess area over that optimistic bound. Calibration gap compares observed Brier error with predicted Bernoulli variance. This is a software experiment with abstract binary observations only.

Run from paper2 with the recorded versions. Use fresh output directories.

~~~sh
SCRIPT="$PWD/reviews/20261222T143842Z/policy.py"
(cd "$EMPTY_DEV" && OPENBLAS_NUM_THREADS=1 python "$SCRIPT" dev)
(cd "$EMPTY_EVAL" && OPENBLAS_NUM_THREADS=1 python "$SCRIPT" eval)
~~~
