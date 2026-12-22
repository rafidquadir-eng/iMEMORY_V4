# C0–C1 · Development replay and prospective limits

Base `284113aaa2e5cfcbab6ced9b08281fc65e9faa5f` · Protocol `None`

Recovered the prior baseline and verified all existing manifests. The historical board suite passes in isolation. Ordinary discovery retains six failures and misses the explicitly named fault check. The additive runner inventories both sets and rejects drift. CPU only. No compatible CUDA runtime was visible. Preserve the prior archive receipt and frozen replay.

The two genetic files encode their annotation dimensions differently from the chemical file. All sample counts reproduced. See pilot_discrepancies.md for the blocked historical annotation replay and narrower ChEMBL analysis. The effect margin reflects the cost of measuring an extra assay. The illustrative design falls below 80 percent power at the available support. No fresh outcome has been scored. Independent worker shell isolation is unavailable. Restrict results to descriptive audits with separate scoring and digest checks. The authorization boundary for LN is unchanged.

Obtain metadata from JUMP datasets 1819876 under metadata including perturbation_control.csv as controls.csv. Use Zenodo 20142386 GCTs, Zenodo 21800106 targetannotations_singleproteins_jumpcompounds_all_5.csv as annotation.csv and the HGNC complete set as hgnc.tsv. Store privately under inputs. See plan section 5 and input_hashes.csv for versions. Credit Chandrasekaran et al., ChEMBL 33 and Zenodo depositors under CC BY-SA 3.0 for annotation-derived aggregates. Cite LINCS GSE92742 and GSE70138 and the Cell Painting Gallery. No source rows included.

From paper2, use new output paths and the recorded environment.

~~~sh
python -B src/run_cycle_checks.py
p=$PWD
cd "${PRIVATE_RUN:?}"
for f in linfo plates jump_replay development cohort design
do
  python "$p/src/$f.py"
done
(cd inputs && sha256sum -c "$p/reviews/20261222T230004Z/input_hashes.csv")
~~~
