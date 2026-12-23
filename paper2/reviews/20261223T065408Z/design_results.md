# Exploratory apparatus sensitivity

Use the pinned Python environment and previously verified public inputs. From paper2, point LIGHT and WIND to the reviewed archives and OUT to a fresh private directory.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=42 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B src/offline_extension.py "$PWD" "${LIGHT:?}" "${OUT:?}/historical_light"
python -B src/wind_review.py "${WIND:?}" "$OUT/historical_wind"
python -B src/apparatus_design.py "$PWD" "$LIGHT" "$WIND" "$OUT/design.csv"
python -B -m pytest -q -p no:cacheprovider tests/test_apparatus_design.py
```

All three historical light tables and both wind tables reproduced byte for byte. The extension uses a narrower two-hypothesis feature dictionary. Within each device, columns mixture, equal and full are normalized areas under held-out MSE on identical actions for Bayesian model averaging, uniform averaging and optional edges always present. Endpoint is the final mixture loss. Entropies average over outputs. The random first-action agreement is its exact probability. Light has no random integration error because every allowed subset enters. The wind Monte Carlo standard error describes the random mixture baseline alone.

Under the light mixture, expected reduction of predictive variance scored 0.37687 versus 0.38885 for expected reduction of graph entropy. The policies first chose the same action in 59.1% of partitions. Using only the larger feature model along the variance-reduction paths scored 0.24914. The smaller mixture error versus random does not establish that graph averaging improved prediction.

Wind began with only about 2.12 × 10⁻⁵⁷ nats of graph entropy under the assumed prior and noise. Later updates reach numerical zero. Retain the computed path as an implementation diagnostic and withhold any entropy-policy ranking for this apparatus. Diversity scored 1.29687 versus 1.43516 for expected reduction of predictive variance. Responses use squared recorded pressure units on wind and standardized scales on light. One apparatus per setting and reused commands preclude device-level uncertainty or transfer claims. Neither setting measures true physical edge information.

Derived summaries of Causal Chambers, Gamella, Peters and Bühlmann (2025), https://doi.org/10.1038/s42256-024-00964-x , CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . The added comparisons and interpretation are independent analyses.
