# S3 · Full-profile support failure, restricted-panel amendment and offline scorer

Base `2d8db1b30f7222dfc12eae0e41a0d7f904692b02` · Protocol `2d8db1b30f7222dfc12eae0e41a0d7f904692b02`

The planned full CP panel failed before any model fit or prediction. The intersection of 1,212 variable-selected features was incomplete in every one of the 7,589 dose rows. The first implementation hit a zero-sample fold error. The input audit found 385–524 finite features per row and only 58 common to every profile including controls. L1000 had complete dose rows. No selection by prediction performance.

## Secondary protocol amendment before scoring

Retain the full-panel failure. Restrict the sensitivity to the 58 columns measured everywhere using availability alone. Reuse the preceding lock for all other eligibility gates. Negative-control centering uses plate medians. Use 2,048 Morgan bits, radius two, exclude multi-fragment SMILES, directly check the 14-character connectivity key. Group by the transitive closure specified previously, label each component by minimum perturbation-sorted ordinal. Use shuffled GroupKFold seed 325. Standardize CP and response with population deviations, center fingerprint bits, normalize linear kernels by mean training diagonal, and use the sum of own CP and mean neighbor CP for the graph channel in equal fusion. Well controls use position frequencies. Strict split failure remains a failure even if grouped sensitivity can run. Report numbers of unique connectivity keys and perturbation IDs. Cluster resampling accounts for repeated key families, conditional on exposures and fixed fits only. Do not imply independent plate transfer from shared plates.

## Offline software only

The synthetic masked loss check compares a unit-penalty ridge fit and training mean across 12 assignments with 20 measured entries. See OWNER.md for the exact schema and assumptions. Run test commands from paper2, and use src as the prefix for scorer commands in the template. No actual assignment commitment, timestamp, custody or scoring. Independent authorization, a restricted development extract, verified biological splits and actual administrative isolation remain outstanding. No blind or external validation claim.

From paper2, use new output paths and the recorded environment.

~~~sh
python -I -B tests/test_score_blind.py
(cd "${PILOT:?}" && python "${REVIEW_DIR:?}/attrition.py")
~~~
