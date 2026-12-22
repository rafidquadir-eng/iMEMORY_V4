# WP11 · Consolidated methods audit and private draft QA

Partial · Base `fa1bab6e7bf31cfe650d403dcf6d762b8d8e4ddf`

## What changed

The downstream ridge gap was 0.4330 with row weights and 0.0428 with equal family weights. The latter is a different estimand. The row-weighted interval for the family contrast was [0.1928, 0.4809] conditional on fixed predictions. A train-only family lookup nearly saturated random-row macro F1. Study-defined labels and prior exposure remain decisive limitations.

No Sachs code beat both comparators under any of six retrospective settings. The target-blind graph marginal beat independent marginals for four of five codes at every setting. Cancellation sharply reduced exact observational graph recovery. The supplemental table restores paired Monte Carlo errors for the headline contrasts. Only the two GSP cases needing seed covariance were recalculated. DCI contrasts use a constant reference arm.

The simulation results give no clear chain advantage over ridge. Shared nuisance improved cross-view scores despite poor recovery of the intended factor. Information gain and both variance policies tied in mean area. No eligible clinical, external intervention or multimodal evaluation was performed. The index points to the original supporting records.

## QA and governance

The original numerical outputs were reviewed before extension design. The protocol applies prospectively only to fresh simulation seeds. No model calls were needed for numeric scoring. The five isolated synthetic fault injections are deterministic contract checks, with no claim of agent superiority. CPU process timings exclude review and setup. The sample sizes and split rules are in the linked checkpoints.

A pre-existing private launcher failed its original manifest check. It was excluded and left untouched. The other 42 entries verified. An earlier interrupted probe attempt was preserved and superseded by the complete WP02 replay. Worker shell isolation required the coordinator to execute contributed code and persist handoffs. Workers independently reviewed rendered staged diffs.

The private methods revision was built twice and compared locally. No manuscript, render, raw input, individual output, fitted parameters or private source receipts are included. The scientific review and release gates remain open.

Remaining work — Human page inspection, authorship, affiliations, funding, conflicts, source permissions and independent scientific review remain open.

Run from paper2 with the recorded versions. Use fresh output directories.

~~~sh
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42
python src/check_review_index.py reviews/20261222T144608Z/INDEX.csv
python -m pytest -p no:cacheprovider -q tests reviews/20261222T144608Z/test_checkpoint.py
python reviews/20261222T144608Z/audit.py
python reviews/20261222T144608Z/paired_graph.py
~~~
