# WP02 · Frozen archive probe replay

Reproduced · Base `1dabadbcf216d5838069ecdd98183ec697e82081`

All six tables and the independent QC receipt matched exactly. Only the Python version changed in setup. The probe verified both input digests and key order. Across 45 folds, grouped families never overlapped. Exact vector overlap fell from 199–207 test rows per seed with family grouping to zero with linked grouping. Each test row contributed once per seed and design. All four mean and range comparisons to majority matched WP00 at six decimals.

Run from paper2 with the recorded versions. Use fresh output directories.

~~~sh
python src/replay_wp.py 02 "$NEW_OUTPUT" --v4-git "$V4_GIT"
~~~
