# CR-AOFT frozen scientific protocol

This protocol was frozen before any new final test access.

- Base Part 2 commit: 2263048d99a912108088830f1f6f0c423827ad3a
- Datasets: DTD, EuroSAT, CLEVR Count
- Budgets: 100 and 50
- Methods: LoRA+AOFT and Adapter+AOFT*
- Lambda candidates: 0.1, 0.5, 1.0
- Selection: train S50, validate on S100 minus S50, seed 42, epoch 100
- Final controls: lambda 0 augmentation-only and selected positive lambda
- New final rows: 72
- Primary gain: CR-AOFT minus original AOFT
- Consistency-specific gain: CR-AOFT minus AOFT+AUG
- No Part 2 test accuracy is used for selection.

## Frozen family success criteria

Strong success requires mean gain >1 point, positive budget-50 gain on
at least two datasets, no budget-100 dataset degradation below -3 points,
and unchanged PEFT parameter count. Partial success requires positive mean
gain unless augmentation alone explains it. Nonpositive mean gain is not
beneficial.

## Scope

Claims are limited to the three studied datasets.
