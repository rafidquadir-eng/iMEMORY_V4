# WP07 · External source qualification

Partial · Base `f072f2843f8a15467197ddcebe144b88778b18a3`

Five source releases were screened through official metadata. Rights statements in the table summarize posted notices. They do not grant project clearance. The Parse restriction needs review. GEO access alone leaves submitter rights unresolved. The CD4 metadata summary lacks a measured response vector and the DE layer is distinct from a donor-resolved pseudobulk comparison. Guide QC measured after intervention cannot serve as a deployment descriptor.

Compact corrected JUMP profiles already contain fitted transformations. A clean split would require suitable earlier profiles. CD4 interference, knockout and overexpression cannot be interchanged. Compound identity matching across LINCS and JUMP would still require control, dose, context and alias checks. No paired observation or cross-platform treatment claim is admitted. Tutorial examples are outside any future untouched panel.

Remaining work — Verify a versioned subset with lawful use, measured outcomes, matched controls, identity descriptors and independent replicate groups before a locked amendment.

Run from paper2 with the recorded versions. Use fresh output directories.

~~~sh
python -c "import csv; rows=list(csv.DictReader(open('reviews/20261222T143455Z/sources.csv'))); assert len(rows)==5 and all(r['pairing']=='no' for r in rows)"
~~~
