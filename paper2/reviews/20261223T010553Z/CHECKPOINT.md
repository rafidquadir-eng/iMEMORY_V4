# R4 · Chemistry, causal uncertainty, second apparatus and readiness

Base `2498b0b9cdc2fc47020ee31e33be225669afe48c` · Protocol `6ae3e0e81d5d22f0e61f830a4e36b3b3d0ce1b74`

**Second apparatus.** Registration 2498b0b9cdc2fc47020ee31e33be225669afe48c. The fixed wind tunnel comparison reversed the light apparatus order. Diversity achieved 1.29687, variance 1.58157 and random 1.93374 normalized integrated MSE. The random mean has 0.01171 Monte Carlo standard error. Class balance and response-weighted variance lost to random. Disagreement is a heuristic. Calibration gaps use a working variance. Scores are in squared recorded pressure units and cannot be pooled across devices.

Both source channels agreed. A pre-score diagnostic failed because numeric storage differs from two-decimal commands by up to 5.01e-8 load units. Reconstructing the original generator verified all 2000 commands within one float32 epsilon and exact integer-command agreement. No reassignment, loss or budget change. Of 100 nonzero commands, three start the fit, 77 are available and 20 remain outside acquisition. Each costs three runs of 100 readings. A 5000-reading fans-off baseline is common. Outcomes stay out of action choice until revelation. Independent raw-order reconstruction and augmented least squares verified variance, diversity, random and Monte Carlo error within 1e-9. These command-level results have no independent device interval. Gamella et al., doi 10.1038/s42256-024-00964-x, adaptations under CC BY 4.0.

**Post hoc measured retrieval.** JUMP and ChEMBL 33, Zenodo 21800106, derived statistics under CC BY-SA 3.0. Same 27 eligible queries and four labels from R1, original 200 gallery. Equal-weight typed diffusion scored 0.54169 across sources against 0.56454 structure. Rewiring within gallery plates preserved each relation's query and gallery degrees. Of 100 null draws 74 met or exceeded typed performance. This is a nuisance diagnostic. Concatenation ridge on similarity features reached 0.57419 across sources but 0.55425 within source. The incremental estimate changes sign with label omission. Plate-level prediction remains strong. Missing target-site controls lowered morphology AP from 0.53347 to 0.52420. An initial failed join used the same-source role on the repeat plate. Corrected to the repeat role and verified both source denominators. The intersection is still metadata only. The small delta release, iLINCS gold-only reaggregation and alternate characteristic-direction processing cannot substitute for matched indexed GSE92742 and GSE70138 values. No validated viability assay.

**Graph evidence.** Independent enumeration confirms 54 compatible orientations of seven matching adjacencies with no compelled arrow at 0.01. Skeleton SHD is 10 or 13 by convention. Of five separate stress settings four favor truncation over conditioning and one over the marginal comparator. The directions reverse between references. This is flow cytometry. The Sachs bibliographic correction in Science 309, 1187 changes reference details. See PMID 15845847. The previous 44-entry physical mask still matches the class rule.

The four-variable stress grid uses 100 draws each. Exact class requires both skeleton and compelled set. Extra arrows here count arrows absent from the generating directed edges. In misspecified regimes the reference is the uncorrupted system. DCI counts any extra skeleton edge per draw and compares orientations with the changed generation coefficients. Null errors of 9 and 8 percent exceed the planning threshold. Weak and cancelling models recover the skeleton in 3 and 2 percent. Maximum binomial Monte Carlo SE 0.05. No calibrated biological fit or stability claim. Differential inference requires comparable independent regimes, common order and regression and variance assumptions (Belyaeva et al., doi 10.1093/bioinformatics/btab167). Shared controls and pooled effects cannot establish those premises.

**Identification.** Uhler and Zhang [v1](https://arxiv.org/pdf/2511.04790v1#page=11), pp. 8–12. Under Markov and faithfulness assumptions GSP targets an equivalence class. Finite samples can violate the required comparisons. For Theorem 21 use a common observation map, one unknown latent target per intervention and coverage of every latent variable. Assumption 19 requires latent support with interior and full column rank on the polynomial expansion. Assumption 20 requires that for an intervention on i, j equal to i or its child with no parent descending from i, every linear adjustment of j by variables outside j and descendants of i changes distribution. With sufficient samples the guarantee is targets and transitive closure up to permutation. For every edge i to j let S be parents of j descending from i. Direct recovery additionally requires i dependent on j plus c times i conditional on the other parents outside S excluding i and on each member k of S shifted by d_k times i, for every c and all d_k. No real panel establishes these conditions.

The synthetic diagnostic uses known permutation alignment, additive shifts, 500 samples per regime and 100 trials. It checks mean-shift reachability and transitive reduction only. The oracle achieved 99 percent exact closure. Cancellation dropped to one percent. The redundant-edge case recovered closure every time and missed one direct edge every time. This is no proof of the theorem or learned unmixing. No calibrated latent posterior or distribution loss was fitted. The APOLLO component test, separate model limits and clinical exclusions accompany this record.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
p=$PWD
cd "${PRIVATE_RUN:?}"
python "$p/src/measured_views.py" views
python "$p/src/structural_checks.py" "${SACHS_REPLAY:?}/gsp_edges.csv" structure
curl -fsSL --max-filesize 15000000 https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/wt_bernoulli_v1.zip -o wind.zip
python "$p/src/wind_review.py" wind.zip wind
python "$p/src/verify_policy.py" wind.zip wind
# Use the two isolated environments and reviewed Zenodo 17841315 v0 code deposit.
"${LEGACY_PY:?}" -I "$p/src/component_check.py" legacy apollo.zip ref.npz
"${MODERN_PY:?}" -I "$p/src/component_check.py" modern apollo.zip modern.npz
python "$p/src/component_check.py" compare ref.npz modern.npz
~~~
