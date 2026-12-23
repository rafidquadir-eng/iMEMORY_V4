# R5 · Integrated scientific review

Base `5c2cb03cb98db804d7cc966bd1f35218e53d509c` · Protocol `6ae3e0e81d5d22f0e61f830a4e36b3b3d0ce1b74`

The prior checkpoint and all frozen scope remain intact. See INDEX.csv and extension_status.csv together. WP04 completion concerns the original design. Custody and confirmation remain open. Protocol revisions are 6ae3e0e81d5d22f0e61f830a4e36b3b3d0ce1b74 for CD4 and 2498b0b9cdc2fc47020ee31e33be225669afe48c for wind. Both preceded new scores. Source registry C1 references resolve to reviews/20261222T230004Z/input_hashes.csv. Versions record observed distributions and do not attest wheel portability.

**Primary result.** The internal CD4 graph increased MSE by 0.309 percent relative to selected shrinkage. The fixed-prediction 95 percent interval for the increase was 0.158 to 0.455 percent. Including direct readouts or additionally excluding the entire setting did not reverse this. The class comparator was included last in selection although the registration listed it separately. It tied the context mean and never won. No scoring decision changed. The old 32-assignment subset remains development. The new test is assignment transfer only.

**QC follow-up.** In a separate PBS-only file selected by seeded digest among 22 other control files, 12 of 12 totals disagreed. All exceeded the consecutive integer range of float32. A final cast still missed every supplied total. The indexed read used an additional 19922944 bytes. Only summary arithmetic was tested. No fresh treated panel was opened. This differs from independent sample replication. Credits to Parse Biosciences, pseudobulks 20260203, CC BY-NC 4.0. The 4.81 percent shuffle increase in R1 is relative to zero. Familiarity does not demonstrate graph utility. The Broad and Parse use restriction remains noncommercial. New chemistry evidence does not establish incremental value across assay sources.

**Other evidence.** Preserve the stronger measured-pair frequency result, the 56 missing contrast explanation gap, the failed strict CD14 gate, the null calibration failures, the opposite mouse nuisance effects, the exact light-device expectation and the reversed wind policy order. Neither clinical benefit nor a unique biological DAG follows. The public LN registry is a qualification screen. No clinical work was performed. Neither proposed paper clears publication review.

**Additional simulation controls.** Three seeds each generate 512 training and 256 evaluation observations. Same-width single hidden layer linear and tanh networks compare one-view prediction with shuffled training pairs and same-view reconstruction. A separate shift task uses known forward, reverse and no propagation. Inputs are invertibly related, so predictive performance cannot identify direction. Tanh translation MSE averaged 0.392 paired and 0.596 shuffled. On shifts the differences between routes are small and vary with activation. The table includes failed convergence counts, best and worst seed, and model sizes. No empirical cohort or learned causal identification.

**Verification.** Reviewers examined rendered full proposed diffs, including the corrected wind tie rule, source attribution, simulation seed and clinical exclusion changes. Worker execution was limited by shell isolation. The coordinator ran the independent SVD scorer and the independent policy calculation. This checks arithmetic on shared data. Reviewers did not hold outcomes. On a separate concealed synthetic challenge a worker locked the key before scoring. The coordinator recorded agent calls and a scripted rule review before key release. Both found the same 21 defects across 14 of 24 rows. Assistance changed no decision. No retries or false positives. Script timing about 0.0007 seconds. No reliable agent cost, time or independent arm isolation. Prior knowledge and overlapping templates preclude an agent advantage claim.

The earlier private nine-page edition and five-page supplement were hash checked. A new private quantitative report and four-page supplement were built twice with identical tables, figures, metrics, extracted text, PDF bytes and page renders. Vector and automated margin checks passed. The coordinator inspected reduced views of all 200 dpi renders. Human page, reference, IP, ethics, authorship and funding review remain open. The old launcher discrepancy and historical parity are unresolved. No release authorized.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONHASHSEED=42
sha256sum --quiet -c BASELINE.sha256
for d in reviews/*; do (cd "$d" && sha256sum --strict --quiet -c SHA256SUMS); done
python src/replay_baseline.py "${FRESH:?}"
python src/run_cycle_checks.py > "$FRESH/expanded.log"
python src/verify_completion.py "$FRESH/baseline.log" "$FRESH/expanded.log"
python src/check_review_index.py reviews/20261223T011400Z/INDEX.csv
python src/reconcile_evidence.py
python src/latent_control.py "$FRESH/latent_control.csv"
cmp "$FRESH/latent_control.csv" reviews/20261223T011400Z/latent_control.csv
# In the eligible noncommercial R1 environment with the original cache only
p=$PWD
(cd "${PARSE_PRIVATE:?}" && python "$p/src/control_shard.py" control_only.csv)
cmp "$PARSE_PRIVATE/control_only.csv" reviews/20261223T011400Z/control_only.csv
~~~
