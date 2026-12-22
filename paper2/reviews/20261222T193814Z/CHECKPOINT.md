# Execution plan amendment · WP01–WP11

Starting revision b88ee34294978974c185fa74d356cc43618120e3. The [new plan](../../TRANSLATIONAL_PLAN.md) prioritizes translational LN discovery with an empirical causal machine learning alternative. It moves the existing study-split work into validation. The earlier index, source snapshots, tests, results and clinical hold are unchanged. This is planning only. It does not replace dataset-specific WP04 amendments, and no new analysis outcome or release is claimed.

From paper2, verify this checkpoint and the current evidence before starting.

~~~bash
(cd reviews/20261222T193814Z && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c BASELINE.sha256
python -B src/check_review_index.py reviews/20261222T144608Z/INDEX.csv
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -q -p no:cacheprovider tests reviews/20261222T144608Z/test_checkpoint.py
~~~

Open dependencies include historical input provenance, source rights, eligible independent paired and interventional measurements, clinical authorization, external replication and human review. The new estimator comparison is proposed. Its novelty and performance remain to be tested.
