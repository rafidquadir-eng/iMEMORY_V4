# WP01 and WP11 · Integrated translational review

Base `e025471034ef2b3e4c81ec5516402ffd4e48903f` · Protocol `1231cec912f2967eb70cbaf35b08f079c10102b6`

The original object passed complete read-only verification. The historical absence result is superseded. A slow initial read and an interrupted subsequent attempt yielded no verdict. A bounded gzip reader with the original header counting logic completed and verified the entire stream. Inventory details and receipts stay private. No database contents, serialized objects or learned parameters were accessed.

The pinned builder can feed a label-derived sink. The available encoder has mean message aggregation and module pooling. Five of fifteen scalar perturbations reached the toy readout. The V3 training import, differently named extraction module, configuration and feature mapping dependencies remain unresolved. Export alignment and a matching object do not establish historical preprocessing, actual model state, lawful reuse or independent generalization. See model_eligibility.csv, the original provenance table and the new exposure checks. A versioned non-sensitive build manifest and known input/output fixture are the least invasive next step.

The public empirical evidence is descriptive. The primary intervention mask increased error, and the locked stars did not separate orientation rules. Projected graphs were exploratory. The stronger five-run extension failed its input gate. See reviews/20261222T203502Z and reviews/20261222T203615Z for the failure and color-only amendment. Paired liver data supported a cross-assay development comparison. PCR beat regularized CCA on forward mean error. The linear approximation is distinct from APOLLO. Serial renal tissue remains a qualification lead only. No clinical release was opened. Neither publication objective has sufficient independent evidence.

Earlier source replays and later checks remain separate. The historical policy sign correction and paired nuisance effects reproduced. Earlier leakage results are validation controls. Public calibration, empirical and development outputs were verified in fresh checkouts. Worker shell isolation required coordinator execution of contributed scripts and separate independent diff review. The new private methods edition and supplement passed automated checks. Human visual review remains outstanding. No relative agent performance claim.

The resolver snapshot records the environment used on Python 3.12.3. It includes transitive packages and is not a cross-platform guarantee. Use the linked checkpoints for exact data-dependent commands. The private archive check is excluded from public reruns.

The earlier suite selects its data through the task board. Six checks fail when pointed at the revised board. historical.py verifies all prior Paper 2 files except the intentionally updated board against their original revision and runs the unchanged earlier suite and index with the board from that revision. All seven pass. The current suite passes 42 checks.

From paper2, use new output paths and the recorded environment.

~~~sh
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
sha256sum --quiet -c BASELINE.sha256
for d in reviews/*; do (cd "$d" && sha256sum --quiet -c SHA256SUMS) || exit 1; done
python src/check_review_index.py reviews/20261222T215154Z/INDEX.csv
python -m pytest -p no:cacheprovider -q tests reviews/20261222T202544Z/test_aggregate.py reviews/20261222T202835Z/test_contract.py reviews/20261222T202835Z/fault_review.py reviews/20261222T215154Z/test_reconciliation.py
python reviews/20261222T215154Z/historical.py
python reviews/20261222T201621Z/gate.py
python reviews/20261222T142846Z/routing.py | cmp - reviews/20261222T142846Z/routing_checks.csv
for n in policy_exact views_review
do
  python reviews/20261222T151502Z/checks/$n.py | cmp - reviews/20261222T151502Z/supplement/$n.csv
done
~~~
