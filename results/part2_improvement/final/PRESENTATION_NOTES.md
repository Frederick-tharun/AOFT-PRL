# CR-AOFT presentation notes

- Problem: Part 2 found AOFT parameter-efficient and orthogonal but weak at 50/100 labels.
- Idea: two weak views plus symmetric Jensen-Shannon prediction consistency.
- Parameter cost: zero extra trainable parameters.
- Experiment: DTD, EuroSAT, CLEVR Count; 50/100 labels; seeds 42/43/44.
- Classification: **PARTIAL_SUCCESS**.
- LoRA mean gain vs original AOFT: 0.25 points.
- Adapter mean gain vs original AOFT: 0.55 points.
- LoRA/Adapter gain vs augmentation-only: 0.02 / 0.13 points.
- Most/least improved dataset: eurosat / dtd.
- Most important graph: figures/improvement_at_50_samples.png.
- Consistency-specific graph: figures/consistency_vs_augmentation_gain.png.
- Limitation: only three representative datasets; do not generalize beyond them.

Selected lambdas:

- dtd / lora_aoft: 0.1
- dtd / adapter_aoft_star: 0.1
- eurosat / lora_aoft: 0.1
- eurosat / adapter_aoft_star: 0.1
- clevr_count / lora_aoft: 0.5
- clevr_count / adapter_aoft_star: 1.0

Likely questions:

1. Was test used for lambda selection? No; S100-S50 validation only.
2. Did CR-AOFT add parameters? No; counts exactly match original AOFT.
3. Did consistency help beyond augmentation? Use the paired CR-minus-AUG result.
