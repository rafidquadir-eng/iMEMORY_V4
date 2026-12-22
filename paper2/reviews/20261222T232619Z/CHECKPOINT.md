# Four-phase close · Noncommercial evidence amendment

Base `fefcbeaf13e4c97b8712ad76e67018f8e48d6e5d` · Protocol `fefcbeaf13e4c97b8712ad76e67018f8e48d6e5d`

This additive review supersedes the earlier rights blockers for the two explicitly confirmed sources. Keep the earlier checkpoint and decisions. See reviews/20261222T232121Z for the reproduced historical Broad pilot and the pre-score Parse amendment. Only local noncommercial research and permitted aggregates are covered.

Parse Biosciences, [10 Million Human PBMCs in a Single Experiment](https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/), pseudobulks_20260203, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Derived comparisons use range-selected summaries and log2 of one plus counts per million. The provider describes a 24-hour design with shared PBS and upstream cell annotation. The file maps agree on donor block and sample across both panels in all seven conditions. Each panel has one cell-type category. The B panel excludes separately named subtypes. The well field exists in six of seven files per panel. Donor and culture batch cannot be independently disentangled.

The bounded sample includes 168 summary vectors across two measured lineages. Exact comparison with supplied library totals found 20 discrepancies in CD14 and four in B cells. These include 11 and four control discrepancies. Their cause remains unknown. One CD14 donor block survived across all conditions so the exact CD14 and mixture comparisons failed eligibility. Eight B-cell blocks qualified. On double holdout the training mean increased B-cell error by 3.48 percent relative to no change. The conditional interval for the absolute increase was 0.00014 to 0.00878. No useful improvement was demonstrated.

The separate matrix-total sensitivity retained twelve blocks per lineage. Double holdout increased error by 4.59 percent in CD14 and 2.64 percent in B. Predicting a new CD14 donor for a familiar exposure reduced error by 10.38 percent. Changing the pooling rule changed signs in 288468 of 2532494 entries nonzero under both rules. Reconstructed mixtures cover two labels only. These entries share donors, stimuli and controls. Neither individual entries nor resampled folds constitute independent experiments.

The primary task uses five other exposures and other donors only. The donor-only comparator uses the same exposure among other donors. Neither receives treated test features. The 2000 crossed resamples keep predictions fixed. The displayed deletion ranges omit one donor from scoring without refitting. Small selected panels, missing batch resolution, exposure reuse, unverified denominator discrepancies and lack of a separate scoring service preclude confirmation. The earlier pooled CD4 comparison is a different assay. Both publication decisions remain on hold.

The previous private edition remains intact. A new nine-page evidence review and five-page supplement add both panels. Human inspection is pending. The original launcher discrepancy remains open. No further archive access or clinical analysis.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
sha256sum -c --strict --quiet BASELINE.sha256
for d in reviews/*; do (cd "$d" && sha256sum -c --strict --quiet SHA256SUMS); done
log=$(mktemp)
python -B src/run_cycle_checks.py > "$log"
python -B src/check_review_index.py reviews/20261222T232619Z/INDEX.csv
python -B src/verify_cycle.py "$log"
python -B src/recheck_extension.py board
p=$PWD
cd "${PRIVATE_RUN:?}"
# Use the prior noncommercial development recipe and a fresh writable cache.
python "$p/src/recheck_extension.py" hub
python "$p/src/parse_audit.py"
python "$p/src/parse_eval.py" check
python "$p/src/parse_eval.py" prepare
sha256sum internal_*.npz > fitted.sha256
sha256sum -c fitted.sha256
python "$p/src/parse_eval.py" score
python "$p/src/recheck_extension.py" response
~~~
