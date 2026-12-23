# S4 · A549 transfer, chemical annotation and immune development results

Base `3a22111665710b3376b366a7a60a0d69e9bbf78d` · Protocol `3a22111665710b3376b366a7a60a0d69e9bbf78d`

The preceding lock applies only to the 58-feature A549 sensitivity. All other analyses reuse exposed data. No reserve files or independent confirmation. The full 1,212-feature failure stands.

## A549 · measured cross-assay profiles

The two Broad Cell Painting Gallery files are under cpg0003-rosetta/broad/workspace/preprocessed_data/LINCS-Pilot1 in CellPainting and L1000. Use the pinned original replicate files named by the reader. The expression file is the replicate panel, not a separate vehicle-z release. Both contain only A549. Uniqueness checked by plate and well. Of 1,562 CP IDs with replicate support, 17 had no recorded connectivity key. Requiring at least two usable replicates and consistent dose ID and structure yields 1,545 CP and 1,380 expression IDs. Of 1,368 matches, 1,355 IDs pass structure checks, spanning 1,349 connectivity keys and 1,053 components. These are perturbation-level pairs. Exposure duration equivalence and full stereochemistry are unresolved.

The primary chemistry-first plate purge left zero training items in every fold. In the locally locked shared-plate sensitivity CP alone reduced error by 3.53% versus the training mean. Averaging structure and CP was worse than CP alone. The post hoc plate-first split groups CP plate components first, then excludes training items overlapping either assay plate or chemical component. No model changes. It retained 891–931 training items. CP improved on the mean in three of five folds. Its pooled 2.14% gain has a descriptive interval spanning zero. The graph channel increased error relative to equal fusion. Intervals condition on model fits, resample chemical groups only and omit plate uncertainty. The common feature schema uses missingness across all plates. No external, causal or pre-exposure inference.

## Exposed chemical endpoints

Adapted aggregates from JUMP and ChEMBL 33, Zenodo 21800106, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). LINCS GSE92742 and GSE70138 annotation overlap does not establish matched expression. The historical 308 have zero exact overlap. The sequence 1693, 1134, 669, 101 and 17 reproduced. Of 669, 378 have any observed label. Of 26 eligible endpoints, 25 allow at least one positive and negative held out by group. This is potential support only.

Historical stable-order retrieval retains 27 queries and four labels. 8054 of 10200 comparisons are unknown. Separate supervised AP uses all ties at a threshold, four labels and 47 measured test pairs, including 27 positives. There were 200 training and 51 evaluation compounds. Repeated-source queries are not independent. The original exploratory negative controls mixed splits. These were discarded and the final permutation and rewiring act separately within partitions. Cluster draws lacking either sign on any endpoint are reported as incomplete. No reliable incremental gain.

## Exposed immune measurements

Parse Biosciences 10M PBMC, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), noncommercial aggregate adaptations. CD14 is a matrix-total sensitivity only. B is the exact-total subset. The prior 24 of 168 library discrepancies reproduced and a final float32 cast leaves 23. A separate control-only check did not repair 12 high-depth mismatches. Source reduction and plate aliasing remain unresolved. Recognition uses observed treated shifts, scoring 70 of 72 and 44 of 48. Raw and internally scaled forecasts use other donors only. Joint transfer also removes the exposure. Deletion ranges are sensitivity checks. A Gram implementation error was fixed against synthetic controls. Direct computations then agreed within 1e-10.

CZI genome-scale primary CD4 Perturb-seq, aggregate analysis under the previous source and policy review. The 96 training and 192 exposed test targets use three contexts. The graph yielded 34 distinct predictions per context. 128 blank descriptors undermine assignment discrimination. On linked targets graph received 59.33% matched-vs-swapped credit and ridge 60.37%. These pairs overlap. The graph remains worse than shrinkage with direct responses removed from scoring or both fitting and scoring. All 72 inner and nine final neural fits reached their caps. No convergence or independent donor claim.

From paper2, use new output paths and the recorded environment.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=42
python src/rosetta_transfer.py "${PILOT:?}" "${OUT:?}/limited"
python src/plate_secondary.py "$PILOT" "$OUT/plate"
mkdir "$OUT/dev"
python src/parse_development.py "${PARSE_DEV:?}" "$OUT/dev"
python src/cd4_development.py "${CD4_DEV:?}" "$OUT/dev"
for m in chem_development chem_uncertainty; do python src/$m.py "${CHEM_DEV:?}" reviews/20261222T230004Z/input_hashes.csv "$OUT/dev"; done
for f in "$OUT"/{limited,plate,dev}/*.csv; do cmp "$f" "reviews/20261223T064711Z/$(basename "$f")"; done
~~~
