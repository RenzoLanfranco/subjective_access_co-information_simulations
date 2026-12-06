Late evidence and confidence after a clarity report
Simulation files for Perceptual awareness as an information-distribution problem

The analysis plan was recorded before running the new simulation.
The three confidence rules use the recorded rating, the continuous
early evidence, or continuous early evidence plus the late sample.
The primary statistic is the informative-minus-control contrast in
conditional confidence information about decision correctness.

Reproduce the results

The reference run used Python 3.12.14 and NumPy 2.3.5.
From the extracted folder, use a Python environment with NumPy 2.3.5:

  python -m pip install -r requirements.txt
  python simulate_late_evidence.py --output-dir regenerated
  python verify_trial_generator.py regenerated

The optional figure uses base R. It was generated with R 4.5.2:

  Rscript --vanilla plot_late_evidence.R regenerated Late_Evidence_Results

The simulation writes to a new folder. The five reference files are in
reference_results/. From the same runtime and machine, a second run matched
all five files byte for byte. Across platforms, rounding in the last
digits may differ. The optional generator checks 480 population cells
using draws from the trial model and independent confidence likelihood
arithmetic. The largest observed difference was 3.097 binomial standard
errors.

Contents of reference_results/

  population_results.csv        Information and ROC areas per condition
  population_probabilities.csv  Joint probability of K, A and C
  finite_trial_contrasts.csv     Sampling distributions of the contrast
  inference_checks.csv          Rejection rates in the primary scenario
  calibration.json              Thresholds and quadrature convergence

The finite-trial central intervals describe the distribution of repeated
estimates. In inference_checks.csv, the Wilson intervals quantify Monte
Carlo uncertainty in estimated rejection rates. Positive contrast rates
in finite_trial_contrasts.csv are descriptive, without a significance test.

Main results

In the primary scenario, the clarity-rating rule yields zero conditional
information in both conditions. Shared early evidence yields 0.013848 bits
in both conditions. Early and late evidence yields 0.008824 bits under
control and 0.142194 bits under informative late evidence, for a difference
of 0.133371 bits. The weaker late sample reduces that difference to
0.032378 bits. Using two clarity levels raises the shared-early residual
to 0.022292 bits, with a zero late-evidence contrast.

The randomisation test rejected the late-assignment null in 88.2% and
99.4% of primary early-and-late repetitions at 200 and 400 trials per
condition, respectively. Across the two no-effect rules, the same test
rejected in 4.5–5.6% across the four trial counts. The secondary test
detected conditional information in 38.3% of primary shared-early
repetitions at 400 trials, reaching 71.9% at 800. These are operating
characteristics for one observer and one initial stimulus strength.

The population type-2 confidence ROC area for the early-and-late rule
also rises, from 0.647467 to 0.824235. The conditional analysis quantifies
what confidence adds after accounting for the clarity rating. The
simulation is separate from the archived MATLAB re-pairing study.
