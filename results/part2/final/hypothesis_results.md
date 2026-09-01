# AOFT Part 2 hypothesis results

| family | scope | budget | paired_observations | baseline_mean_drop | aoft_mean_drop | robustness_gain_mean | robustness_gain_median | robustness_gain_std | bootstrap_ci_low | bootstrap_ci_high | bootstrap_seed | bootstrap_replicates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA | budget_500 | 500 | 9 | 5.3126 | 5.5192 | -0.2066 | -0.8933 | 1.6023 | -1.1296 | 0.8198 | 20260830 | 10000 |
| LoRA | budget_250 | 250 | 9 | 9.1402 | 13.2917 | -4.1515 | -5.9259 | 4.3897 | -6.7207 | -1.4296 | 20260830 | 10000 |
| LoRA | budget_100 | 100 | 9 | 23.4779 | 29.5369 | -6.0590 | -1.0106 | 7.8048 | -11.2768 | -1.1240 | 20260830 | 10000 |
| LoRA | budget_50 | 50 | 9 | 34.8971 | 40.5213 | -5.6242 | 0.1596 | 10.1508 | -12.4631 | 0.3654 | 20260830 | 10000 |
| LoRA | overall_reduced_budgets | all_reduced | 36 | 18.2069 | 22.2173 | -4.0103 | -1.0106 | 6.9239 | -6.4127 | -1.9127 | 20260830 | 10000 |
| Adapter | budget_500 | 500 | 9 | 4.0703 | 4.1903 | -0.1200 | -0.8148 | 2.8799 | -1.5540 | 1.8650 | 20260830 | 10000 |
| Adapter | budget_250 | 250 | 9 | 9.8817 | 9.9048 | -0.0230 | -1.1852 | 3.5031 | -2.0850 | 2.1576 | 20260830 | 10000 |
| Adapter | budget_100 | 100 | 9 | 23.1290 | 24.8013 | -1.6723 | -1.2133 | 5.1802 | -4.7776 | 1.6041 | 20260830 | 10000 |
| Adapter | budget_50 | 50 | 9 | 34.5925 | 36.2268 | -1.6343 | -1.0106 | 7.5393 | -6.0185 | 3.2378 | 20260830 | 10000 |
| Adapter | overall_reduced_budgets | all_reduced | 36 | 17.9184 | 18.7808 | -0.8624 | -1.0372 | 4.9468 | -2.4715 | 0.7293 | 20260830 | 10000 |

Conclusion: **NOT_SUPPORTED**

The proposed hypothesis that AOFT improves low-data robustness was not supported
in this controlled experiment. The aggregate paired LoRA robustness-gain
estimate was negative and its reported bootstrap interval remained below zero.
The Adapter estimate was also negative, but its interval crossed zero. Thus,
neither family provides positive evidence for the proposed smaller-drop
hypothesis. This does not imply that AOFT is universally worse.

## Bootstrap unit and sensitivity

The primary interval uses IID resampling of 36 paired
dataset-budget-seed robustness-gain observations per family. Repeated seeds and
budgets within a dataset are therefore not treated as a hierarchical cluster,
so the intervals must not be interpreted as broad population-level guarantees.

As a sensitivity analysis, gains were first averaged over the three seeds in
each dataset-budget cell and the 12 cell means were resampled using the same
seed and 10,000 replicates:

| family | cell means | mean gain | 95% bootstrap interval |
| --- | ---: | ---: | ---: |
| LoRA | 12 | -4.0103 | [-8.1606, -0.5390] |
| Adapter | 12 | -0.8624 | [-3.2928, 1.2096] |

The sensitivity result preserves the interpretation: evidence opposite to the
hypothesis for LoRA and no positive evidence for Adapter. Conclusions are
limited to DTD, EuroSAT, and CLEVR Count under the frozen experimental protocol.
