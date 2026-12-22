# Paper 2 | What survives a stricter evaluation?

[Execution plan](EXECUTION_PLAN.md) · [Review protocol](REVIEW.md) · [Task board](TASK_BOARD.json)

This branch contains research software, benchmark specifications and aggregate evidence for review. It does not release the manuscript or establish a clinical result. The primary question is whether graph representations retain predictive information when we withhold the source study. A separate signaling benchmark tests how the information supplied to a comparator changes our interpretation of intervention prediction. The two datasets cannot validate one another.

## Results available now

Downstream probes use the same 45,670 frozen vectors from [revision 1e47713](https://github.com/rafidquadir-eng/iMEMORY_V4/tree/1e4771327e8526b083d658845e700addc8a2c82e). Each of the 829 normalized accession families has just one archive label. The table reports mean pooled macro F1 over seeds 42–44. Linked folds also keep families connected by byte-identical vectors together.

| Classifier | Random rows | Study families | Linked families | Row minus family, range over seeds |
|---|---:|---:|---:|---:|
| Majority | 0.074 | 0.059 | 0.060 | 0.0156–0.0158 |
| Ridge | 0.728 | 0.295 | 0.382 | 0.4305–0.4353 |
| Nearest neighbor | 0.803 | 0.293 | 0.285 | 0.5062–0.5133 |

[Scores](results/paper2/probe/scores.csv) · [Paired differences](results/paper2/probe/paired_deltas.csv) · [Control](results/paper2/probe/family_null.csv) · [Design and limitations](results/paper2/probe/README.md)

The ridge difference averages 0.433. This post hoc paired summary describes variation across splits of one dataset. At seed 42, the nearest neighbor still scores 0.747 on average after randomly relabeling entire families under row splitting. Study recognition can preserve high scores even when label meaning is removed. Study composition, imbalance and prior encoder exposure prevent attributing the full drop to memorization. The linked split changes fold composition too. A new evaluation must isolate studies before learning representations.

## The comparator changes the conclusion

On the [bnlearn Sachs variant](data_public/sachs/README.md), GSP at alpha 0.01 recovered seven adjacencies shared with both reference skeletons. None had a compelled direction. We averaged predictions over 54 compatible orientations under an explicit uniform weighting. The outcome is the joint log score of all variables except the coded target. Positive values favor deleting the coded target mechanism. Units are nats per row.

| Code label | Gain vs ignoring target | Gain vs conditioning on same target |
|---|---:|---:|
| Mek | −0.550 | +4.086 |
| PIP2 | +0.012 | −0.023 |
| Akt | −0.123 | +0.355 |
| PKA | −0.164 | +2.716 |
| PKC | −2.003 | +0.069 |

[Original design](results/paper2/intervention_plan.md) · [Original comparison](results/paper2/intervention.csv) · [Post hoc comparison](results/paper2/conditional_check.csv)

The original marginal comparator lacks the target measurement. The post hoc conditional comparator observes it, as does the truncated model. Truncation outscored the conditional model for four codes and the marginal model for one. **No code favored truncation over both.** We must retain both comparators. These signs describe this particular discrete forecast with the recorded target supplied. No evidence here establishes superiority for unseen interventions, independent validation, genomic regulation or treatment choice. The continuous and discrete tables may overlap. Target codes can combine experimental conditions. DCI and paired CCA here are simulations only.

## Reproduce from a clean copy

Work from the paper2 directory of this branch. Keep source caches and new runs outside the checkout. Use Python 3.12 and an isolated environment. Direct versions are recorded in [versions.txt](results/paper2/versions.txt). They are not a transitive lock. Aggregate tests require numpy, scipy, pandas, networkx and pytest. Graph replay additionally requires the causal packages. Keep the original six-test manuscript suite in the private handoff unchanged.

~~~bash
sha256sum --quiet -c BASELINE.sha256
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_public_review.py
~~~

Run the commands below only in a disposable copy of paper2. Scripts regenerate tables in place. V4_GIT must point at a bare Git database or the absolute .git directory containing the pinned source commit. The V4 probes read two pinned blobs in memory. The Sachs source script fetches the cited public version and fails on a checksum change. Never stage its downloaded cache.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=42
OPENBLAS_NUM_THREADS=2 python src/v4_probe.py "$V4_GIT"
python src/v4_probe_qc.py "$V4_GIT"
python src/family_null.py "$V4_GIT"
python src/paired_deltas.py
python src/sachs_source.py
python src/p2_graph.py
python src/p2_intervention.py
python src/conditional_check.py
python src/pairedbench.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_public_review.py
~~~

The new conditional script reconstructs the joint from smoothed singleton and pair marginals on a forest. It weights each possible parent by the number of eligible roots on its side of the deleted target. It independently checks the enumeration's marginal and truncated negative log scores to absolute tolerance 1e-10. See [tests](tests/test_public_review.py) for probability normalization, invalid data cases, graph scores, fold counts and simulation checks.
