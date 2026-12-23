# R2 · Internal forecast lock

Base `453d77c3f42f80abed57ff791716e2e702135da6` · Protocol `None`

Registration only. The previous 9,322 annotated identities reconstruct. Of 11,086 common assignments, 11 lack a unique mapping. Exclude the original 128 and another 2,168 with ambiguous names. Reserve 8,587 eligible identities without acquiring their rows. The three groups allow equal weighting of annotation support. They do not estimate the population mixture. Approximately 95 MB of new indexed reads. Only the original 96 assignment training rows and 32 development outcomes enter design calculations. No new test outcomes opened. Test acquisition follows prediction sealing. No blinded custodian.

The author preprocessing record aa5c84a973c0e1a090b0072dc5b080bf7fbbed38 reports 34,039 eligible names across settings before merged effects. The pinned object has 33,983 distinct ID-setting contrasts. Cause of 56 difference unresolved. Interpret only as supplied estimates with usable standard errors, conditional on upstream screening. CZI primary CD4 and HGNC attribution and terms as in the previous panel. No input redistribution.

Planning uses 2,000 empirical draws per size preserving the three-setting loss block, centering old message minus mean at zero relative effect. Normal interval from delta-method target residuals. Upper tail tests the beneficial side of a two-sided interval. This is an approximation to the locked percentile calculation. The old sample cannot identify stratum-specific or shared-control variance. A stress case doubles heterogeneity, removes 15 percent and adds a common normal shift of SD 0.02. At 192 targets, nominal directional false positives reach 4.65 percent even without this shift and 13.05 percent under stress. Power to clear 5 percent at a true 10 percent falls to 75.8 percent. Additional targets alone cannot correct shared shocks. Independent blocks are required. No assay-cost anchored chemistry hypothesis qualifies.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
p=$PWD
cd "${NEW_PRIVATE_DIR:?}"
# inputs/hgnc.tsv as used in original panel. OLD contains original panel, fits and development test.
for stage in qualify split power; do python "$p/src/lock_experiment.py" "$stage" --old "${OLD:?}"; done
~~~
