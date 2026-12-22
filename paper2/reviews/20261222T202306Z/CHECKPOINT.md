# WP03, WP06 and WP10 · Calibration and offline design

Base `1231cec912f2967eb70cbaf35b08f079c10102b6` · Protocol `1231cec912f2967eb70cbaf35b08f079c10102b6`

Cached Sachs replay reproduced all nine outputs. The earlier graph and comparator audit tables remain the reference. Seven adjacencies match both conventions at .01, with zero compelled arrows and 54 compatible orientations. Mechanism deletion beats the marginal reference for one code, conditioning for four and both for none. Conditioning and deletion use the observed target. There is no independent setting or donor-level test.

The simulation calibration criteria passed. GSP exact CPDAG recovery was 98/100 with a reinforcing shortcut and 1/100 with cancellation under the same topology. DCI recovered the changed pair in 100/100 clean deletions and 34/100 under a latent common cause. The any-false-edge rate was 2/100 under the null and 6/100 for a noise shift. The latter contrast is imprecise. Bootstrap frequencies describe one simulated sample per scenario. Arrow scores apply only to GSP. DCI reduction is a coefficient change.

The old exact Brier contrasts reproduced, including the corrected negative misspecified expectation. The new matched likelihood produced three different first choices. Information minus random exact normalized Brier area was −0.004440 matched and −0.004281 misspecified. Both fall short of the declared 0.005 improvement. The three adaptive rules coincide again with misspecified pool probabilities. The independent ordered-history calculation agrees within rounding. Calibration gap is observed Brier minus mean predicted Bernoulli variance. No empirical intervention policy is evaluated.

From paper2, use new output paths and the recorded environment.

~~~sh
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42
p=$PWD
d=$PWD/reviews/20261222T202306Z
out=$(mktemp -d)
python src/replay_wp.py 03 "$out/replay" --fetch-sachs
python reviews/20261222T151502Z/checks/policy_exact.py | cmp - reviews/20261222T151502Z/supplement/policy_exact.csv
for stage in dev eval
do
  mkdir "$out/$stage"
  (cd "$out/$stage" && python "$d/calibrate.py" "$stage" && python "$d/heterogeneous.py" "$p" "$stage")
done
~~~
