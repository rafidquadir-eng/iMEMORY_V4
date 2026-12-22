# Independent review of WP00

Reviewed through [f9a5de5](https://github.com/rafidquadir-eng/iMEMORY_V4/commit/f9a5de53a0c5f2f373188787178b1938d6a68fc9), following baseline instructions at 49b4ab6. This review is additive. It leaves the original checkpoint and baseline intact.

## What changed

The first remote checkpoint reconciled the original handoff and computed one post hoc comparison from existing scores. It did not report a new training run or validation cohort. The observed manifest overlap is reproducible from the original handoff. Of 28 shared paths, 24 are identical and the paired CSV agrees after newline normalization. The other changes affect two notes and the CSV writer.

## Effect on interpretation

The table reports the mean change in macro F1 over seeds 42–44. The last column is the decline in the learned classifier's advantage over the majority baseline. All calculations use pooled out-of-fold scores within each seed.

| Held-out group | Classifier | Drop from random rows | Majority drop | Additional drop |
|---|---|---:|---:|---:|
| Study family | Ridge | 0.4330 | 0.0157 | 0.4173 |
| Study family | Nearest neighbor | 0.5103 | 0.0157 | 0.4947 |
| Linked families | Ridge | 0.3457 | 0.0144 | 0.3313 |
| Linked families | Nearest neighbor | 0.5179 | 0.0144 | 0.5034 |

Each additional drop was positive for each seed. The extra decimal places in the original receipt are computational precision. No interval for new studies can be inferred from three splits of a reused corpus. This calculation cannot adjust for confounding, prior encoder exposure or study mix.

Family splits still had 199–207 test rows per seed with an identical training vector. Linked splits reduced that count to zero. Neither procedure verifies donor independence. An unseen-study performance claim requires grouping before fitting the encoder.

The Sachs stress test changes direction with the comparator. Truncation scored better for four of five codes versus conditioning and one of five versus marginalization. No code favored truncation against both. No directed edge was compelled at the reported middle setting. The DCI and paired-view results are synthetic. The public analysis contains no validated paired disease cohort or disease-specific causal model.

## Decisions and next work

A defensible current framing is **Study-held-out evaluation of iMEMORY embeddings and a separate causal graph benchmark**. Agent assistance describes workflow. A disease-specific multi-omic title requires linked and verified modalities, a prespecified clinical endpoint, donor-safe fitting and external validation. Disease-specific causal interpretations would additionally need relevant intervention evidence and justified identification assumptions. Those requirements remain outside this public benchmark.

1. Finish archive provenance, second-host source replay and independent comparator checks. This review cannot certify work performed only on another host.
2. Freeze the new evaluation protocol before viewing new outcomes. Prioritize group-aware uncertainty, negative controls, clean representation training where feasible and held-out interventions.
3. Qualify data rights, group support and pairing before empirical representation learning, shared-view models and retrospective acquisition evaluation. Record blocked dependencies individually.
4. Keep the draft private. Verify numbers, references, licensing, authorship and figures before review. The public methods tests alone cannot clear release.

From paper2, run the following checks.

~~~bash
sha256sum --quiet -c BASELINE.sha256
(cd reviews/20261222T102807Z && sha256sum --quiet -c SHA256SUMS)
PYTHONPATH=. python reviews/20261222T102807Z/contrast.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider tests
~~~

For a source check, use README.md in a disposable copy with the recorded direct packages and pinned inputs. The verifier used the stored score and fold tables for the independent ridge solver and sampled nearest-neighbor check. Full new nearest-neighbor fitting and shuffles were outside this verification pass.
