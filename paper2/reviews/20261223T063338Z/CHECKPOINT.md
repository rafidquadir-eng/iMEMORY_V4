# S0–S2 · Source replay and prospective simulation lock

Base `31a682080ebc425ec0e254b837e8de23e6e37a68` · Protocol `None`

The new plan is pinned by this base. No authorized clinical package or member entitlement was verified. No donor data were opened. Clinical support, overlap and effect estimates remain unknown. The public study summary lists SDY997 from DR24 to DR58. A release label or a container permission does not authorize file access. Hold CD4 and Parse reserves, mirrors and all equivalent outcomes for owner administration. Reused panels remain development. CPU only. GPU verification and a personal storage quota remain unresolved.

WP02 regenerated seven exact artifacts plus setup differing only in Python 3.12.3 vs 3.12.14. WP03 regenerated nine exact artifacts. The earlier stress grid matched. The original four-variable null search fails the 5% goal for both algorithms. No original evidence or test changed. Strictly synthetic checks demonstrate eight historical validation omissions and separate stricter guards. No clinical parser.

## Decision rules frozen here

Development tried eight configurations on seeds 1100000–1100099. The first stability implementation could not split 25 groups equally. The corrected version keeps complementary groups of 12 and 13. This is one partition with unanimity across full fit and both halves, not a stability guarantee. We selected a common candidate with at most two extra-edge and wrong-arrow events per 100 in each tuning stratum and strong minimum exact recovery. The choice is exploratory. The separate 100-draw pilot from 1200000 informs precision only.

Run once on 1300000–1300999 per case with simulation distributions fixed in search_calibration.py. Paired seeds across cases, independent within case. Use GSP .001, depth 2, three starts and DCI .001/.01/.05 cap 1. Controls descriptive only. Require upper exact binomial endpoints ≤.05 for any extra skeleton edge and any incorrect arrow separately, across all 15 settings and both algorithms. Require lower endpoints ≥.90 for GSP chain and collider and DCI cut, ≥.50 in weak, small and wide settings for each. Protect all 90 one-sided endpoints jointly at .05 via Bonferroni. Any failure blocks general certification. No tuning on audit data.

GSP truth is the generating graph's skeleton and compelled arrows. DCI truth is the changed structural arc set, excluding noise changes. Stress cases may violate assumptions. Count a missing, extra, reversed or changed orientation state once per adjacency for SHD. Abstentions are unresolved selected edges. Numerical failures count against error and power and invalidate certification. Use micro precision and recall only with positive denominators. No extrapolation to clinical dimension or donor structure. Fixed comparator uses marginal Fisher contrasts only.

For paired synthetic learning compare train-only shared/private, joint and private factors with ridge and shuffled pairs on the same split. Use five seeds 680–684, standardized squared loss, and no held-out latent fitting. This is an implementation experiment. For new graph checks use synthetic typed edges, self-only, rewiring and linear fusion controls. No new empirical holdout is authorized by this lock.

From paper2, use new output paths and the recorded environment.

~~~sh
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python src/replay_wp.py 02 "${OUT:?}/v4" --v4-git "$(git rev-parse --absolute-git-dir)"
python src/replay_wp.py 03 "$OUT/causal" --sachs-cache "${SACHS_CACHE:?}"
python src/structural_checks.py results/paper2/gsp_edges.csv "$OUT/stress"
for bank in prior tune pilot; do python src/search_calibration.py "$bank" "$OUT/$bank.csv"; done
cmp "$OUT/prior.csv" reviews/20261223T063338Z/prior.csv
~~~
