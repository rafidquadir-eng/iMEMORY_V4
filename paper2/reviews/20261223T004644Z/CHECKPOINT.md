# R0–R1 · Recovery and retrospective checks

Base `363459383888190b7d917e36eb55078a7fbda5d3` · Protocol `None`

All prior boards, hashes, registered public pilot checks, alias isolation and the nine Sachs outputs were retained. Independent rank enumeration verifies the harmonic random AP formula. The test inventory is bound to the unmodified plan log. The obsolete private launcher remains excluded. No accelerator driver was available. All results here are development evidence.

The 1693 exact chemical keys overlap zero prior locked identities. The multisite count contracts from 1134 to 669 after chemistry checks, to 101 with one recorded active and 17 labels spanning scaffolds. One remaining structure was on an exposed plate. These are upper bounds. No selected three-view outcome was obtained. Of 10200 old label comparisons 1331 were active, 815 inactive and 8054 unknown. Among 27 queries across four targets with at least ten positives and ten negatives each, macro AP was 0.565 for structure and 0.527 for fusion. Ranks use all candidates before masking, then restrict the scored list to measured pairs. Unknown-top fractions use all 51 queries. One initial pandas conversion warning. MitoTox keys derived from public SMILES are hazard flags with no validated matched well-level viability or dose response. Credit JUMP and ChEMBL 33, Zenodo 21800106 under CC BY-SA 3.0. LINCS I and II GSE92742 and GSE70138. The Broad replay is noncommercial, Corsello et al. doi 10.1038/nm.4306.

All 24 Parse mismatches exceed the float32 consecutive integer boundary in depth. The remaining 144 agree. A final cast alone leaves 23. Original cell matrix, reduction order and filtering remain unresolved. No relaxed threshold. On fixed CD14 rows the main reduction estimates changed by less than 0.000061 percentage points across denominators. Exact CD14 still fails. For equal donor budgets a single alternative exposure increased MSE relative to familiar exposure in each of six comparisons on both lineages. Alternative means are evaluated one at a time, then losses averaged. Neither batch nor reliability matching is assured. Averages over five exposures answer a different question. Intervals use 2000 crossed fixed-prediction draws. Within-donor shuffles use 2000 draws from (6!)^n arrangements plus the observed result. Dependence prevents randomization claims. Pooling codes 0 to 3 denote mean shifts, equal CPM before log, baseline weights and observed weights. Derived noncommercial summaries under CC BY-NC 4.0 from Parse Biosciences 10 Million Human PBMCs, release 20260203.

Gamella et al. Causal Chamber doi 10.1038/s42256-024-00964-x, adapted statistics CC BY 4.0. Exact uniform subsets at each cost over 9240 partitions yielded 0.40049 random, 0.20300 variance, 0.20438 diversity at unit noise. Equal scores prefer first actuator in original order. Starting-set ranges reuse one device. The original 100 sampled orders remain separate. No transport or orientation-information inference.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
umask 077
# Store an original run_cycle_checks.py log at plan revision 3634593 in BASE_LOG.
python -B src/run_cycle_checks.py > "${NEW_LOG:?}"
python -B src/verify_completion.py "${BASE_LOG:?}" "$NEW_LOG"
p=$PWD
cd "${PRIVATE_RUN:?}"
# C1 input files, MitoTox from Zenodo 21800106 as mito.parquet, reviewed light ZIP and private Parse cache.
python "$p/src/cohort.py"
python "$p/src/retrieval.py" prepare
python "$p/src/chemical_overlap.py" chemical
python "$p/src/library_audit.py" libraries
python "$p/src/offline_extension.py" "$p" "${LIGHT_ZIP:?}" policy
~~~
