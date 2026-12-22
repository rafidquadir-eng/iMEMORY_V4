# WP09 · Simulated paired views

Partial · Base `92ddc1a4ac85c66e6dce1f686127a71ecbc973ff`

CCA improved average cross-view R² over PCA with shared signal, but the difference was negative with weak signal. A common nuisance improved cross-view prediction while recovery of the intended shared factor deteriorated. The shared score in the noise-only and X-only cases is a negative control. The shuffled case uses the same derangement as its shuffled comparator. Residual dependence reports the square root of the RV coefficient. For the small fit the calibration and test rows stay fixed.

APOLLO uses latent optimization for partially overlapping representations followed by inference. See https://doi.org/10.1038/s43588-025-00948-w and https://zenodo.org/records/17841315. Release v0 resolves to https://github.com/uhlerlab/APOLLO/tree/7f8893c82f946051be0354e06bb578ed57ec0fb1 and lists Python 3.10.8, PyTorch 1.13.1 with CUDA 11.6 and TensorFlow 2.10.0. No verified software license grant was located. No reference example was run.

Remaining work — Verify APOLLO code use and runtime plus genuinely paired observations before empirical comparison.

Run from paper2 with the recorded versions. Use fresh output directories.

~~~sh
SCRIPT="$PWD/reviews/20261222T143841Z/views.py"
(cd "$EMPTY_DEV" && OPENBLAS_NUM_THREADS=1 python "$SCRIPT" dev)
(cd "$EMPTY_EVAL" && OPENBLAS_NUM_THREADS=1 python "$SCRIPT" eval)
~~~
