# CR-AOFT hypothesis results

| family | scope | paired_observations | mean_gain_cr_vs_original | median_gain_cr_vs_original | std_gain_cr_vs_original | bootstrap_ci_low | bootstrap_ci_high | mean_gain_cr_vs_aug | mean_cr_vs_vanilla | bootstrap_seed | bootstrap_replicates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA | overall | 18 | 0.2463 | 0.2660 | 0.6561 | -0.0424 | 0.5427 | 0.0201 | -7.6547 | 20260901 | 10000 |
| LoRA | budget_100 | 9 | 0.2794 | 0.1111 | 0.7494 | -0.1829 | 0.7464 | 0.0804 | -7.8390 | 20260901 | 10000 |
| LoRA | budget_50 | 9 | 0.2131 | 0.3191 | 0.5922 | -0.1654 | 0.5659 | -0.0403 | -7.4704 | 20260901 | 10000 |
| LoRA | seed_averaged_sensitivity | 6 | 0.2463 | 0.2565 | 0.4226 | -0.0619 | 0.5529 | 0.0201 | -7.6547 | 20260901 | 10000 |
| Adapter | overall | 18 | 0.5536 | 0.4722 | 0.9913 | 0.1128 | 1.0047 | 0.1350 | -3.9411 | 20260901 | 10000 |
| Adapter | budget_100 | 9 | 0.8353 | 0.5741 | 0.9294 | 0.2884 | 1.4277 | 0.1589 | -3.6784 | 20260901 | 10000 |
| Adapter | budget_50 | 9 | 0.2719 | 0.4444 | 1.0226 | -0.3331 | 0.9243 | 0.1111 | -4.2039 | 20260901 | 10000 |
| Adapter | seed_averaged_sensitivity | 6 | 0.5536 | 0.5231 | 0.5921 | 0.1461 | 1.0265 | 0.1350 | -3.9411 | 20260901 | 10000 |

Overall classification: **PARTIAL_SUCCESS**

Primary intervals resample paired dataset-budget-seed observations. Sensitivity intervals average seeds within six dataset-budget cells first. Claims are limited to the three studied datasets.
