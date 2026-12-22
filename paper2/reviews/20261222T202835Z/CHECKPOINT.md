# WP02, WP05, WP07 and WP11 · Development controls and eligibility

Base `2b24a7100d23b082a0d182d9ed0347f63bf0e449` · Protocol `1231cec912f2967eb70cbaf35b08f079c10102b6`

The frozen source replay comparison is preserved in reviews/20261222T142917Z, including the prior Python patch difference. The independent normal-equation weighting replay again matched the supplement exactly. Three groups merged multiple accession spellings, affecting 386 rows. Of the four public GEO series screened, two already have normalized aliases in the export. A negative match cannot exclude pretraining. Series-level metadata only were reviewed. GSE200306 provides serial tissue evidence worth qualifying. Neither a matched urinary endpoint nor a second measured modality and independent population are established. Clinical analysis remains paused.

The new graph experiment reuses the already examined Nutrimouse diets. It estimates cross-assay development error without historical transfer. The graph connects training-correlated gene features within each observation. A signed mean message and a nonlinear skip transform feed ridge. A typed variant adds a deterministic assay summary node. The node-type distinction does not supply another measured input. Rewiring preserves signed degrees. The graph-free nonlinear expansion matches width. Relabeling is checked for equivariance before restoring feature order. Held-out changes leave fitted edges unchanged.

Typed MSE was 16.523 versus 16.675 without messages and 13.916 with three-component PCR. Against raw ridge the diet-specific difference ranged from −2.536 to +0.113. Five MLP convergence warnings were retained. The small descriptive comparison cannot establish incremental graph utility. No source-compatible V4 transfer was feasible.

Synthetic-only checks cover mock measurement units, chronology, censoring, modality availability and ambiguity. A linear decoder absorbs the earlier simulated chain transform exactly, preventing a structural interpretation of its fitted latent dynamics. A one-pass assisted review and deterministic checks both flagged the six seeded defects and none of the six clean examples. The checker uses frozen verdicts and no model calls. Review latency and billable cost were not instrumented, and the agents knew the defect classes. No relative performance inference.

From paper2, use new output paths and the recorded environment.

~~~sh
export OPENBLAS_NUM_THREADS=1
g=$(git rev-parse --absolute-git-dir)
d=$PWD/reviews/20261222T202835Z
python "$d/exposure.py" "$g" | cmp - "$d/exposure.csv"
python reviews/20261222T151502Z/checks/ridge_weight.py "$g" | cmp - reviews/20261222T151502Z/supplement/ridge_weight.csv
python -m pytest -p no:cacheprovider -q "$d/test_contract.py" "$d/fault_review.py"
python "$d/inductive.py" "$MOUSE_DIR" reviews/20261222T202544Z/mouse.sha256 | cmp - "$d/ablation_metrics.csv"
~~~
