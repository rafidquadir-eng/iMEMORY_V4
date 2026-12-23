# S3 · Search certification fails and A549 transfer protocol freezes

Base `9f8d67cecafcad1f6448c2e040f79e9ede0a56cc` · Protocol `9f8d67cecafcad1f6448c2e040f79e9ede0a56cc`

Read case names literally, including null. The locked simulation passed the independent null and strong controls but failed joint certification. Across 1,000 draws per condition GSP had 19 extra-edge events under independence and 551 with a latent common cause. DCI had four under independence. Exact recovery was 981 for the GSP chain, 979 for the collider and 936 for the DCI cut. Weak GSP recovered only 25. In the six-variable, 40-sample setting DCI recovered 221. Do not use this operating point to claim clinical identification. SHD, unresolved, truth and selected counts are totals. Precision uses tp/selected, recall tp/truth. Arrow totals refer to compelled or differential directions. Controls are descriptive.

The native precision shortcut differs from a direct two-sided conditional test on the fixed Gaussian example. The native search fixes a wrong direction. The direct and discrete observational adapters allow three extensions. With all three correctly labeled settings, both interventional methods recover two directions. A cyclic misassignment produces errors. These are implementation checks only. The original 853-row observational analysis retains seven edges, no compelled arrows and 54 extensions. The discrete benchmark is separate. The public Sachs inventory separates nine panels from five marked simulated by the catalog. Unknown experimental units and target semantics preclude new biological orientation claims. Adapted counts from Mathematical Research Data Initiative, [Zenodo v2](https://doi.org/10.5281/zenodo.7681811), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), original [Sachs et al.](https://doi.org/10.1126/science.1105809).

## Prospective secondary paired-profile benchmark

Metadata and coverage inspected, no prediction scores. [Cell Painting Gallery](https://github.com/broadinstitute/cellpainting-gallery/blob/main/LICENSE), CC0, cpg0003-rosetta, LINCS-Pilot1. CP variable-selected SHA256 5468813f6223490ed9fd5c31d3af4f0f67c0ad96a6a6bc3033a4e5603b790b51 and replicate L1000 2a61f399e9fea382a0ae4f8f517f2c689182a695fdda2e5a5844768de92af411. Study post-exposure transfer to the 24 h A549 expression profile only. No MoA, drug effect or paired-cell claim. Match A549 by perturbation ID and exact provider composite dose ID at CP 3.33 and L1000 3.33333 µM. The 10 µM composite keys did not intersect. Require at least two distinct wells per modality and a unique compound structure matching CP connectivity. Exclude mixtures and ambiguity. Connectivity sensitivity only, CP does not confirm stereo. Center by plate negative controls and aggregate by replicate median. Exclude incomplete profiles.

Group by connectivity, nonempty Murcko scaffold and Morgan radius 2 Tanimoto ≥.70 components. Five folds by seeded group assignment (seed 325), fit-only standardization. Primary folds purge any training item sharing either evaluation plate. Require 50 training and 10 test compounds in every fold or report support failure. Shared-plate sensitivity exploratory. Primary loss is compound mean standardized MSE across landmark probes. Report improvement against training mean and Morgan ridge. Fixed trace-normalized kernel ridge with penalty one. Compare CP, structure, equal kernel average, shuffled training CP, duplicate structure, well-position metadata and graph diffusion of CP via five nearest structural neighbors versus random neighbors. Fit transforms and neighbors on training only. Use 2,000 paired component bootstrap draws with fixed fits, seed 871, descriptive percentile limits. Report all comparisons. Provider preprocessing can include evaluation plates.

From paper2, use new output paths and the recorded environment.

~~~sh
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for bank in tune pilot audit; do python src/search_calibration.py "$bank" "${OUT:?}/$bank.csv"; cmp "$OUT/$bank.csv" "reviews/20261223T063821Z/$bank.csv"; done
python src/environment_audit.py "${SACHS_ZIP:?}" "$OUT/env"
for f in "$OUT"/env/*.csv; do cmp "$f" "reviews/20261223T063821Z/$(basename "$f")"; done
~~~
