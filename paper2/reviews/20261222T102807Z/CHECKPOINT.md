# Paper 2 review · 00

Starting commit `49b4ab6a244c98021700bd99cdcc1d76e79ce8f1`

## Recovered evidence

The earlier paired analysis and the branch agree on all 36 seed and summary entries within 2e-16. Of 28 shared manifest paths, 24 matched byte for byte. Two notes and the paired simulation writer differed. The paired CSV matched after newline normalization. The branch already includes a post hoc same-information comparator.

## Additional contrast

Subtract the majority change from each classifier’s row-minus-grouped change within each seed. Both learned probes lost more macro F1 than majority at every seed under both groupings. This descriptive contrast cannot adjust for study composition, prove memorization or validate a previously exposed encoder. Source replay and private page inspection remain open.

Run from paper2 with Python 3.12 and the direct pins in results/paper2/versions.txt.

```sh
PYTHONPATH=. python reviews/20261222T102807Z/contrast.py
```
