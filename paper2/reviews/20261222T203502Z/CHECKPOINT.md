# WP04 and WP08 · Failed intensity support check

Base `e59d056eb2e14eb71756ecae639ba28bb26b97c1` · Protocol `1231cec912f2967eb70cbaf35b08f079c10102b6`

The five-run extension stopped at the range assertion. Both angle runs covered 39 whole-degree commands after decoding, from 66 to 104 inclusive. The upper nominal command was absent. The three color runs covered their nominal command sets. No five-run estimate is available. The failure is retained in stress.py. Post hoc restriction to colors is a separate descriptive check only. No change to the primary experiment.

Use the empirical checkpoint for imports. LIGHT_ZIP is the previously verified public Causal Chamber v1 source. The first command is expected to fail the complete-support assertion.

From paper2, use new output paths and the recorded environment.

~~~sh
PYTHONPATH=reviews/20261222T202544Z PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 python reviews/20261222T203502Z/stress.py "$LIGHT_ZIP"
python -m json.tool reviews/20261222T203502Z/forecast_protocol.json
~~~
