# AOFT Part 2 execution summary

## Research question and hypothesis

Does approximately orthogonal fine-tuning retain more accuracy as labeled
VTAB data decreases from 1000 to 50 examples? The frozen hypothesis predicts
smaller drops for LoRA+AOFT and Adapter+AOFT* than paired vanilla baselines.

## Design

DTD, EuroSAT, and CLEVR-count represent natural, specialized, and structured
tasks. The matrix is 3 datasets x 5 budgets x 4 methods x 3 seeds = 180
observations. Class-aware subsets are deterministic nested prefixes using seed
20260830. Accepted Part 1 hyperparameters, preprocessing, checkpoint, method
definitions, 100 epochs, AdamW, cosine scheduling, and warmup are frozen.

## Main results

The audited pre-registered conclusion is **NOT_SUPPORTED**. The proposed
hypothesis that AOFT improves low-data robustness was not supported in this
controlled experiment.

- LoRA overall paired robustness gain: -4.010 points (95% CI -6.413 to -1.913).
- Adapter overall paired robustness gain: -0.862 points (95% CI -2.471 to 0.729).
- At 50 examples: LoRA gain -5.624; Adapter gain -1.634 points.
- PEFT reductions: LoRA to LoRA+AOFT 87.50%; Adapter to Adapter+AOFT* 88.18%.

Positive gain means AOFT loses less accuracy. The aggregate paired LoRA
robustness-gain estimate was negative and its reported interval remained below
zero; the Adapter interval crossed zero. The primary deterministic
10,000-replicate bootstrap resamples 36 paired dataset-budget-seed gain
observations as IID units. A sensitivity analysis first averaging seeds within
12 dataset-budget cells produced LoRA -4.010 points (interval -8.161 to -0.539)
and Adapter -0.862 points (-3.293 to 1.210).

## Orthogonality, safeguards, and limitations

Primary-seed learned down/up projections were summarized by pairwise column
angles and Frobenius/spectral norms without selection. AOFT reduced PEFT-only
parameters by 87.50% in LoRA and 88.18% in Adapter and strongly reduced mean
angular deviation from 90 degrees, but these advantages did not translate into
improved aggregate low-data robustness on the three audited tasks. Hyperparameters and
subsets were frozen before test access. Twelve exactly identical Part 1 cells
were reused; every new configuration has one exclusive test claim. Pilots never
opened test data. Limitations are three tasks, three seeds, and intentionally
unretuned low-budget hyperparameters; projection statistics are descriptive.
The reported intervals do not model datasets as hierarchical clusters, and the
results should not be generalized beyond DTD, EuroSAT, and CLEVR Count.
