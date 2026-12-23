# R3 · New assignments in a pooled immune release

Base `6ae3e0e81d5d22f0e61f830a4e36b3b3d0ce1b74` · Protocol `6ae3e0e81d5d22f0e61f830a4e36b3b3d0ce1b74`

The registered graph missed its proposed 5 percent improvement. MSE was 0.094403 versus 0.094113 for the selected 0.75 context mean. Error increased 0.309 percent, conditional interval 0.158 to 0.455 percent. It won on 75 of 192 assignments. This is a small loss on a specified internal sample. It does not rule out effects across independent experiments. Disabled messages equal ridge. The older graph, unweighted variant, rewired graph and matched projection failed to beat shrinkage. No novel mechanism or latent direction follows.

Scoring used 5,921,973 downstream values after excluding 459 matching readouts from 5,922,432 valid effects. Context order is rest, stimulated 48 hours and stimulated 8 hours. The release reports pooled target-versus-NTC effects. Author preprocessing includes cell and guide screening, count filtering and adjustment for donor and cell count. The release gives no independent replicate distribution here. No transport, shared-NTC covariance estimate or guide concordance claim. CZI processed v1.0, MIT and platform terms, Zhu et al. doi 10.1016/j.cell.2026.08.002. HGNC group annotations are retrospective similarities. The 56-count discrepancy remains unresolved.

All settings selected the same shrinkage and graph penalty 100. All 72 inner and nine final neural fits reached the iteration cap. These estimates are provisional. Four folds held entire assignments out. Ridge uses 114 inputs plus intercept. The graph and projection use 229 plus intercept. The MLP maps 114 inputs to 10 training-only latent response scores via 32 hidden units (4,010 parameters per fitted network, three seeds) and reconstructs with the training basis. Distribution penalty zero. For the context sensitivity each fit and tuning path excludes the held setting and all test identities. The new setting is represented only by the average across other settings. Family-out and missing-group rows are identically encoded. Subgroup error differences cannot demonstrate discrimination between these groups. Binary rewiring preserves incident degrees separately for train and query blocks and need not preserve symmetry. No comparison uses causal edges.

Report relative gain as one minus model over selected MSE. Negative values favor the comparator. Delta is model minus selected. Intervals resample 64 assignments within each stratum and keep settings together. Calibration is the average within-assignment centered slope. Signed recall uses file order to break ties, zero forecasts receive no signed hits. Undefined cosines and slopes have separate denominators. Training and selection are fixed. The second implementation verified the graph at absolute tolerance 1e-9 and the primary scores and bounds at 1e-10. The coordinator ran both implementations. Predictions were frozen before acquisition. This is independent arithmetic on one release. No distinct custodian or external validation.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
p=$PWD
cd "${NEW_PRIVATE_DIR:?}"
# Complete R2 metadata and split first. Attach the original 96 training slices in train.
rev=6ae3e0e81d5d22f0e61f830a4e36b3b3d0ce1b74
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for step in fit predict seal; do python "$p/src/intervention_models.py" "$step" "$rev"; done
python "$p/src/panel.py" test
for step in score verify; do python "$p/src/independent_score.py" "$step" "$rev"; done
python "$p/src/verify_forecast.py"
~~~
