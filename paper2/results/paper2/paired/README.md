# Paired-view simulation

This is an exploratory software benchmark of regularized canonical correlation analysis (CCA) and residual principal components. It cannot establish causal identifiability, assess APOLLO, validate a patient model or estimate the sample size required in a biological study. No empirical observations or archived vectors enter the calculation.

## Design

For each seed from 42 through 61 and each fit size (8, 32, 256), generate a new population. The two views share a two-dimensional standard normal vector. Each also has three independent standard normal private factors. In each view, concatenate shared and private factors, apply an independently drawn orthonormal loading matrix from a Gaussian QR decomposition, then add independent Gaussian noise with standard deviation 0.35 in all 12 observed coordinates. All dimensions and fitting choices are fixed. Orthonormal mixing, independent factors and known latent dimensions make this an intentionally favorable case.

Fit the two CCA projections from the sample covariance and cross-covariance of the fit rows alone. Add 0.05 times the identity to each marginal covariance before whitening. Take two canonical directions in each view. Estimate three private directions by PCA after projecting the fit data off the Euclidean span of those two directions. In the control run, derange the second view's fit rows so no training pair remains intact. Both runs use the same generated views and marginal distributions. The control disrupts cross-view information while retaining single-view signal, so zero recovery is not expected.

## Scoring

Each fitted projection acts on a single view. Use 512 independent calibration rows to fit an ordinary linear least-squares decoder with intercept for each true latent block. Evaluate on 2,048 additional held-out rows. Latent coordinates appear only in simulation and evaluation. No truth labels enter CCA, residual PCA or hyperparameter selection. The extra calibration samples assess what is linearly decodable, and actual applications may have no comparable ground truth.

R² equals one minus total squared error divided by the total squared deviations from the test block's column means. Average both views' R² within seed, then report means and sample standard deviations across 20 independent simulations. Lower private-from-shared and shared-from-private recovery indicate less residual mixing. Negative held-out values are retained. These standard deviations are not confidence intervals.

For a single view with known loadings, projection onto any true factor gives the factor plus independent noise of variance 0.35². Gaussian conditioning gives a population R² ceiling of 1/(1+0.35²) for the corresponding block. This is a theoretical reference for expected squared error. Individual test scores may exceed it. A decoder combining both views could have a different ceiling.

## Reproduce

From the paper2 directory, run `OPENBLAS_NUM_THREADS=1 python src/pairedbench.py`. The only third-party dependency is NumPy. The reference run used NumPy 2.3.5. The output is `results/paper2/paired/benchmark.csv`. A repeated single-threaded run produced the same file digest. Repeated runs overwrite only that generated table.
