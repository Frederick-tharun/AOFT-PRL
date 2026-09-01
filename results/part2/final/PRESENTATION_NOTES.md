# AOFT Part 2 presentation notes

- Question: Does AOFT retain accuracy better as labels fall from 1000 to 50?
- Matrix: 3 datasets x 5 budgets x 4 methods x 3 seeds = 180.
- Conclusion: **NOT_SUPPORTED**. The proposed hypothesis that AOFT improves
  low-data robustness was not supported in this controlled experiment.
- LoRA overall/50-sample gains: -4.01 / -5.62 points.
- Adapter overall/50-sample gains: -0.86 / -1.63 points.
- AOFT reduces PEFT-only parameters by 87.50% (LoRA) and 88.18% (Adapter).
- AOFT strongly reduces mean angular deviation from 90 degrees: 30.81 to 2.27
  degrees for LoRA and 17.88 to 2.11 degrees for Adapter.
- Those parameter and geometric advantages did not translate into improved
  aggregate low-data robustness on DTD, EuroSAT, and CLEVR Count.
- First figure: accuracy_vs_budget_dtd.png (then EuroSAT and CLEVR-count).
- Robustness figure: aoft_robustness_gain.png.
- Efficiency figure: parameter_count_comparison_part2.png.
- Limitation: results should not be generalized beyond these three representative
  datasets; there are only three seeds and low-budget hyperparameters remain frozen.

Likely questions:

1. Test used for tuning? No; no Part 2 validation/tuning loop exists.
2. Why reuse 12 cells? Data order, seed, model, schedule, and configs are exact.
3. Positive gain? AOFT has a smaller paired drop from its own 1000 baseline.
4. Is AOFT universally worse? No. The narrower conclusion is that the proposed
   robustness hypothesis was not supported on these three tasks.
