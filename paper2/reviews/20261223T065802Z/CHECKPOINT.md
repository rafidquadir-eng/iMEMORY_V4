# S5 · Paper 2 review handoff

Base `1817619b6d9fd6853dc17bd9bff82a2764c94e93` · Protocol `3a22111665710b3376b366a7a60a0d69e9bbf78d`

The live index describes only the named scope. Original package results remain in their dated checkpoints. No clinical outcome analysis, reserve evaluation, reference APOLLO replication, GPU execution or publication approval. WP02 is a replay of public frozen features. WP03 reproduction does not certify new biological directions. WP10 completion is confined to the apparatus comparison, where the wind entropy result remains uninterpretable.

## Decisions

1. The translational paper is unsupported. Baseline-to-follow-up linkages, authority and independent assay measurements are unverified. Neither a catalog title nor the synthetic join fixture supplies a cohort.
2. The uncertainty manuscript lacks a replicated gain attributable to structure uncertainty beyond ordinary prediction or averaging. On exposed A549 data, correct pairing helps a linear factor model. Standard principal-component ridge has lower pooled error. The post hoc plate-first split cannot replace the failed primary split. See the earlier source, exposure and assay limitations.
3. The donor-transfer manuscript lacks independent donor and perturbation novelty. Strong observed-profile recognition did not produce large joint-transfer gains. Locked tests require owner-only assignment screening, disjoint access and an appropriate grouped estimand.
4. A synthetic graph lost to regularized fusion and a synthetic workflow exercise tied deterministic checks. No claim of an agent or neural advantage. Preserve the historical validation and negative controls.

## Reproduction

All preceding revisions in this cycle were read back via fresh sparse checkouts. Their tests, baseline and manifests passed with the historical distinction below. The 19 empirical tables and seven additional control and paired outputs were replayed byte-for-byte from those checkouts. Use the software versions recorded with the respective checkpoints. Online metadata is version-sensitive. Do not run data-dependent commands on an unauthorized machine. The owner harness remains a test template. Use the previous five linked checkpoint commands for source-level replay. Use separate empty destinations. No unblinding is required.

In the commands below, PRIOR is a separate sparse checkout of the plan revision at 31a682080ebc425ec0e254b837e8de23e6e37a68, OUT is an empty private directory, both absolute. Run from paper2. The ordinary discovery run is included in run_cycle_checks.py. Raw historical failures remain visible. This cycle reports no new source validation from a fixture or aggregate table.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet --strict -c BASELINE.sha256
for d in reviews/*; do (cd "$d" && sha256sum --quiet --strict -c SHA256SUMS); done
python src/check_review_index.py reviews/20261223T065802Z/INDEX.csv
test "$(git -C "${PRIOR:?}" rev-parse HEAD)" = 31a682080ebc425ec0e254b837e8de23e6e37a68
(cd "$PRIOR/paper2" && python src/replay_baseline.py "${OUT:?}/original" && python src/run_cycle_checks.py >"$OUT/prior.log")
python src/run_cycle_checks.py >"$OUT/live.log"
python src/verify_completion.py "$OUT/original/baseline.log" "$OUT/live.log"
python src/verify_sdy.py "$OUT/prior.log" "$OUT/live.log"
python src/reconcile_evidence.py
python -I -B tests/test_score_blind.py
~~~
