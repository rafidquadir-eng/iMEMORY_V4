# WP06–09 · Intervention prediction and paired development data

Base `45681a8459ec7d6849f4010ebf462c1b84633ed4` · Protocol `1231cec912f2967eb70cbaf35b08f079c10102b6`

A single physical device and a separate mouse study permit two descriptive comparisons. The original biomedical atlas assessment remains in reviews/20261222T143455Z. No eligible joint or clinical panel was established.

Gamella, Peters and Buehlmann (2025, doi:10.1038/s42256-024-00964-x) released the light tunnel measurements. We computed standardized shifts from their CC BY 4.0 data. The 3,909,455-byte ZIP SHA256 is in light.py and the locked protocol. The 21,000 selected timestamps were distinct. Before scoring, a range assertion caught angle command quantization. The generator describes tenths but recorded mid commands cluster within .06 of all 40 integers. Only support validation decodes them. Predictors and outcomes retain recorded values. The MLP required a keyword for hidden width. These implementation fixes left the estimand unchanged.

Across 11 actuator holdouts, gated MSE was 0.051337 versus 0.019270 for the identical ungated ridge. The paired difference +0.032067 ranged from −0.007227 to +0.216479. Five wins, three losses and three ties. Suppression left only three nonzero forecasts, making cosine scores conditional. All locked star classes had a single orientation, so the restriction test does not distinguish orientation rules. In the post hoc five-node projection, only four of 44 paths were necessary. Intersection minus ridge was +0.833228. Union minus ridge was −0.000799. This cannot demonstrate superiority.

For the paired mouse development set, gene to lipid regularized CCA MSE was 16.3721, lower by 1.2133 than within-stratum derangement. Diet differences ranged from −3.3290 to +2.5918. PCR had lower error at 13.9163. All fitted reverse methods lost to the mean. Reference APOLLO was unavailable. The linear approximation is separately labeled. The prior synthetic batch effect on relative fit, absolute MSE and latent recovery reproduced exactly.

All comparisons are descriptive. The training shuffle is one draw per fold and the random mask permutes whole actuator profiles. The pooled physical R² uses zero shift. The paired R² uses the training mean. No exposure-adjusted donor effect or new biomarker discovery follows.

From paper2, use new output paths and the recorded environment.

~~~sh
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42
d=$PWD/reviews/20261222T202544Z
out=$(mktemp -d)
cd "$out"
curl -fsSL --max-filesize 4000000 https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/lt_interventions_standard_v1.zip -o light.zip
mkdir mouse
for f in diet genotype gene lipid
do
  curl -fsSL --max-filesize 200000 "https://raw.githubusercontent.com/mvlearn/mvlearn/003dccea563926fca5d957f5bbf39c1494acfe94/mvlearn/datasets/nutrimouse/$f.csv" -o "mouse/$f.csv"
done
python "$d/light.py" light.zip physical
python "$d/uncertainty.py" light.zip projected
python "$d/paired.py" mouse paired
python "$d/confirm.py" light.zip mouse
python -m pytest -q -p no:cacheprovider "$d/test_aggregate.py"
~~~
