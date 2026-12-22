# Noncommercial development replay and Parse amendment

Base `b31b532651e7f561178bf790f76dee5743b01ec6` · Protocol `1fdba653a7bb87185ce388222acded0f0f7e4114`

The owner confirmed noncommercial research eligibility after C5. This resolves the rights question for local use of Broad and Parse in this project. Retain the earlier record at b31b532. No fresh treated Parse outcome has been scored. Aggregate research results only.

Both Broad 20200324 files matched the plan SHA-256. Cite Corsello et al., Nature Medicine (2017), https://doi.org/10.1038/nm.4306. Research use only. The join yielded 2009 distinct ID/key/name/target tuples, 2007 after ambiguous IDs were removed, and 384 matched filtered profiles. The single-string condition left 142 across 110 labels. Of these 55 across 23 labels had eligible positives. All four counts reproduce. This development exercise is independent of the alternate ChEMBL analysis. No raw label table or ID joins are included.

Top-one credit uses independent uniform tie breaking. The first rank summary is TW-37 querying gossypol and the second reverses the query. Both ranked below the first thousand among 6148 eligible profiles. Coverage counts are distinct names and exact target tokens before the single-string filter. An absent annotation cannot establish inactivity. No biological or clinical inference from these named historical checks.

Parse Biosciences, https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/ under CC BY-NC 4.0. Archive schema and PBS checks support bounded summaries only. Cell annotations, matched batch independence and biological holdouts need separate validation. Public reporting is restricted to non-identifying aggregates. No approved clinical scope change.

From paper2, use new output paths and the recorded environment.

~~~sh
set -eu
umask 077
p=$PWD
python -B src/run_cycle_checks.py
cd "${PRIVATE_RUN:?}"
# Retain C1 inputs. Put the two exact noncommercial files from plan section 5.1 in follow.
python "$p/src/hub_replay.py"
python "$p/src/parse_subset.py"
~~~

Exact PBS reconciliation failed after an initial floating-point tolerance check. Eleven of twelve CD14 summaries and four of twelve B summaries disagree with their reported library totals. The largest absolute differences are 1409 and 213 counts respectively. Relative differences are below 0.001 percent, but the cause is unresolved. The exact-total primary assessment remains subject to failure. Before opening treated effects we add a separate recomputed-library sensitivity with all mismatches flagged and no inference about original counts beyond the supplied integer matrices. No replacement samples.
