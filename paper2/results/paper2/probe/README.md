# V4 • accession-family separation diagnostic

The archived vectors can encode information specific to their source study. All 829 canonical accession families correspond to exactly one of the six archive labels. A classifier could exploit study identity to recover such labels. They do not establish any individual's phenotype. We tested how the downstream result depends on evaluation partitions. This experiment uses only the archive's frozen feature vectors. No SDY997 or Synapse rows were joined.

## Reproduce

From the paper2 directory run `OPENBLAS_NUM_THREADS=2 python src/v4_probe.py /path/to/v4.git` against a bare clone of [iMEMORY_V4](https://github.com/rafidquadir-eng/iMEMORY_V4/tree/1e4771327e8526b083d658845e700addc8a2c82e). The script verifies both Git blobs by SHA-256, checks the accession key order and records package versions in setup.json. It retains only aggregate statistics.

- **Row** uses StratifiedKFold with shuffle.
- **Family** uses StratifiedGroupKFold with shuffle, grouping the accession prefix of the archive key and replacing initial E-GEOD- by GSE. This groups known spelling variants. It cannot discover all overlapping cohorts.
- **Connected** uses the same grouped procedure after additionally joining families connected by one or more byte-identical embeddings into indivisible components. This sensitivity analysis uses vector equality to construct the split, without consulting class labels for merging. It produces 798 components. Neither equality nor inequality of vectors proves anything about specimen identity.

We ran five folds per seed, with each vector tested once per design and seed. Every training fold contained all six classes. The majority classifier always predicts the training majority. The multi-class ridge classifier uses a training-fold standard scaler, intercept, no class weighting, alpha one and a Cholesky solver. Exact nearest-neighbor classification minimizes squared Euclidean distance on unscaled archived components promoted to float64, resolving ties by the first training index. No hyperparameter search. The classifiers see only vectors. Fold assignment uses labels for stratification.

scores.csv pools test predictions across all five folds before calculating macro F1 and accuracy for each run. summary.csv averages those pooled values across seeds 42–44. The range reflects split variation on one reused dataset. It is not a confidence interval. folds.csv counts test rows with a matching family or byte-identical embedding in the corresponding training partition. The same vector can be counted in multiple test rows. overlap.csv sums those counts per seed. No raw records or predictions are exported.

## Interpretation

Family separation changes both study composition and achievable class balance. Performance differences cannot be attributed exclusively to study memorization. A change in the majority-class baseline is itself evidence of distribution shift. The original V4 encoder had prior exposure to the corpus, and the embedding export was not refit inside these folds. This transductive diagnostic cannot establish performance on unseen studies or patients. Donor-level independence remains unknown. For a generalization claim, construct splits before representation training and retain an untouched external cohort.

## Post hoc numerical audit

The initial nearest-neighbor implementation used only the dot-product expansion of squared distance. A comparison with direct differences revealed cancellation at distances close to machine precision. The revised procedure recomputes squared distances by direct subtraction for all candidates within 1e-12 of the minimum expanded distance. Ties after recomputation resolve to the earliest training index. This correction affects the nearest-neighbor probe only.

Run `OPENBLAS_NUM_THREADS=1 python src/v4_probe_qc.py /path/to/v4.git` after the main script. An independent normal-equation calculation verified all nine ridge macro F1 values to absolute tolerance 1e-10. Direct squared distances agreed with the revised nearest classifier on all 441 checked predictions (every thousandth test row starting at the first in each fold). QC checks 45 folds. All had all six classes in both partitions.

Out of 45,670 vectors, 45,504 were byte distinct. Among the latter, 80 occurred across more than one study family and 66 appeared with multiple labels. After rounding components to six decimal places and standardizing signed zero, 34,030 vectors were distinct. Rounding to five decimals yielded 32,221. Rounding is solely a sensitivity diagnostic. It was not used for predictive modeling, split construction or specimen deduplication. See qc.json.
