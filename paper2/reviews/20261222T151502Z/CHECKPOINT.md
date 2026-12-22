# Post hoc checks of weighting, paired views and policy evaluation

Starting commit `57ee39e0c7d200e2bcbeb8ca8951c3bd6e0c2ac2`. This separate review revisits WP05, WP09 and WP10. It preserves the original analyses and the WP11 index.

## Findings

* **WP05.** With a fixed export and ridge predictions, the random-row minus family-held-out macro F1 gap fell from 0.4330 to 0.0428 when each family received equal total weight in the confusion matrix. The difference was 0.3902 (paired 95% percentile interval 0.1531 to 0.4364). For linked groups, the corresponding gaps were 0.3457 and 0.0293. The two scoring rules answer different questions. The smaller gap need not indicate better generalization. The resampling intervals condition on fits and folds, and family identifiers cannot establish donor independence or pretraining exclusion.
* **WP09.** Adding shared batch variation increased regularized CCA cross-view R² by 0.2380 while intended latent probe R² fell by 0.7505. Absolute forecast MSE increased by 0.2131. All ten seed pairs showed each of those directions. The target variance changes across cases. A higher relative score can coexist with greater absolute error and worse latent recovery. This simulation does not evaluate APOLLO.
* **WP10.** Enumerating histories under the stated generator gives information minus random Brier areas of −0.004003 under matched likelihood and −0.003154 under misspecification (lower is better). The latter has the opposite sign to the original 100-seed estimate of +0.003377 (paired Monte Carlo SE 0.008475). Retain the original estimate as a finite simulation result. The expected effect under misspecification favors information here. Information, variance and weighted variance select identical actions on all reachable histories under each likelihood. These synthetic results do not support a general policy ranking.
* **WP09 license correction.** [Zenodo record 17841315](https://zenodo.org/records/17841315) lists CC BY 4.0 for the archived APOLLO v0 software. Archive hashes are in `evidence.json`. Check attribution, component rights, reference runtime and paired data eligibility separately. No software archive accompanies this review.

The historical graph builder, input rights, checkpoint lineage and independent external observations remain unresolved. No clinical conclusions or release approval follow.

## Rerun from paper2

Use the versions in `evidence.json`. The local Git object store must contain the pinned export blobs. Outputs go to a new temporary directory. Floating-point text can vary across numerical libraries.

~~~sh
set -eu
gitdir=$(git rev-parse --absolute-git-dir)
out=$(mktemp -d)
cd reviews/20261222T151502Z
sha256sum --quiet -c SHA256SUMS
python checks/ridge_weight.py "$gitdir" > "$out/ridge_weight.csv"
python checks/views_review.py > "$out/views_review.csv"
python checks/policy_exact.py > "$out/policy_exact.csv"
for x in ridge_weight views_review policy_exact
do
  cmp "supplement/$x.csv" "$out/$x.csv"
done
~~~
