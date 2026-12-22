# C2 and C3a · Recorded labels and pooled response prediction

Base `1fdba653a7bb87185ce388222acded0f0f7e4114` · Protocol `1fdba653a7bb87185ce388222acded0f0f7e4114`

The registered rank mixture selected equal weights on 57 validation queries. On source 5 the 200-reference gallery covered 49 of 51 queries across 16 retrievable targets. Structure, morphology and mixture scored 0.07349, 0.07773 and 0.06953 macro AP. The mixture difference against chemistry was −0.00396 with a target-resampling interval crossing zero. The same-source difference was +0.00181. No replication across laboratories can be inferred. The gallery frequency reference exceeded all three. The activity-filtered pilot was separate.

After vehicle normalization, first-pair to last-pair site classification reached 82.66 percent. Mean cross-site similarity was higher for exact matches than within-pair alternatives on five plate pairs. These are nuisance diagnostics. The post-score diagnostic uses all 4762 coordinates and unique well identities within plate. Shared plates invalidate independent-well inference. Label shuffles are descriptive diagnostics conditional on the sampled class counts.

On the separate CD4 panel the training mean performed best. Messaging missed the 5 percent error reduction criterion. Disabled and ridge are numerically identical. Removing one identity at a time did not reverse the sign. The 2000 identity draws do not include training, shared-control or donor uncertainty. All scoring was local after prediction hashes were recorded. No independently concealed confirmation. No donor split, causal identification or new clinical finding.

See model_card.json and panel_limitations.md for information budgets and failures. Retain CC BY-SA 3.0 with attribution to the JUMP depositors and ChEMBL for annotation-derived summaries. The source registry records scope of use, not blanket redistribution rights.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
umask 077
p=$PWD
python -B src/run_cycle_checks.py
cd "${PRIVATE_RUN:?}"
(cd inputs && sha256sum --strict -c "$p/reviews/20261222T230004Z/input_hashes.csv")
python "$p/src/cohort.py"
python "$p/src/retrieval.py" prepare
sha256sum blind.npz > predictions.sha256
sha256sum -c predictions.sha256
python "$p/src/retrieval.py" score
python "$p/src/independent.py"
python "$p/src/retrieval.py" qc
python "$p/src/landmark.py"
python "$p/src/panel.py" design
python "$p/src/panel.py" train
python "$p/src/response.py" fit
sha256sum fit?.npz > cd4.sha256
python "$p/src/panel.py" test
sha256sum -c cd4.sha256
python "$p/src/response.py" score
python "$p/src/check_panel.py"
~~~
