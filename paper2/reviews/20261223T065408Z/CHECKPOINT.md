# S4–S5 · Paired transfer, graph controls and eligibility decisions

Base `0df04073dc4208c872e5fdaabf13c530329c5720` · Protocol `3a22111665710b3376b366a7a60a0d69e9bbf78d`

Clinical decisions and historical lineage are in source_review.md. The live public metadata reader is optional. It reads only study-level catalog responses and should remain separate from offline QA. Preserve the dated snapshot if the source changes. The synthetic checks admit no clinical inputs. SQLite and set intersections agree across 120 generated assay combinations. Actual denominators remain unknown.

**Graph engineering.** Each toy episode has eight measured nodes, four modules, two state nodes and a compartment. No outcomes enter message passing. Use normalized incoming means by relation with self transforms and residual updates. Per seed use 96 training, 32 stacking calibration and 48 test episodes with four modality patterns. The no-view fallback uses baseline covariates. With 64 Adam steps, two layers lost to ridge fusion on all five seeds. The sparse and dense CPU checks agreed exactly including a backward update and successful saved-state reload. No working CUDA path verified. These controls do not reconstruct V4.

**Paired experiments.** The archived component test reproduced across the two earlier CPU runtimes. The new linear solver is independent of that component. It does not establish APOLLO parity. See paired_methods.md for the synthetic failures, including prediction from batch information alone. In the post hoc A549 extension (Broad Cell Painting Gallery, CC0), the train-only PC ridge has the lowest pooled MSE. The partial model improves on ordinary CP ridge by 0.01967 and on shuffled pairing by 0.05991, but its advantage over fully joint is unresolved. PC ridge and PLS each give lower point estimates than partial sharing. Treat the fixed-fit cluster intervals as descriptive. Plate sets are disjoint within each split, though repeated training sets and within-plate correlations limit uncertainty estimates. The first program stopped because averaging identical floating point losses changed the last bit. Exact private-only equality was checked for every seed before retaining one copy. No tuning or data change.

**Causal interpretation.** See latent.md for the distinction between recovery up to permutation, reachability and direct edges. No clinical panel establishes full intervention coverage or a valid mixing model. See design_results.md for the measured apparatus analysis. The wind entropy comparison is numerically uninformative. The light prediction result is sensitive to the hypothesis family. The single larger model did better than model averaging on the variance-reduction paths.

**Workflow.** A deterministic check and a worker separately classified 15 generated challenge cards before disclosure of expected labels. Both detected all ten defects without false alarms or corrections. The deterministic pass took under a millisecond and the worker reported three seconds after first reading. This tiny exercise cannot establish an agentic advantage. The unit test records the decision key after review.

From paper2, use new output paths and the recorded environment.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
python src/synthetic_audit.py >"${OUT:?}/synthetic_result.json"
python src/orchestrate.py >"$OUT/cards.json"
python src/latent_checks.py "$OUT/latent_audit.csv"
python src/paired_smoke.py "$OUT/smoke.csv"
python src/paired_transfer.py "${PILOT:?}" "$OUT/paired"
python src/apparatus_design.py "$PWD" "${LIGHT:?}" "${WIND:?}" "$OUT/design.csv"
(unset PYTHONPATH; "${TORCH_PY:?}" -B src/check_episode_graph.py && "$TORCH_PY" -B src/episode_graph.py "$OUT/typed")
for f in "$OUT"/{synthetic_result.json,latent_audit.csv,smoke.csv,paired/*.csv,design.csv,typed/typed_scores.csv}; do cmp "$f" "reviews/20261223T065408Z/$(basename "$f")"; done
# Optional connected public metadata check
python src/sdy_catalog.py "$OUT/catalog.json"
~~~
