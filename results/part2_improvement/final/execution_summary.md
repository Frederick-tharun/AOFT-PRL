# CR-AOFT execution summary

## Question

Can weak two-view consistency regularization recover AOFT accuracy at 50
and 100 labels without adding trainable parameters or destroying orthogonality?

## Controlled design

The experiment uses the frozen Part 2 S50/S100 subsets, AOFT methods,
hyperparameters, ViT-B/16 checkpoint, and seeds. Positive lambda was selected
only on S50 versus S100-S50 validation; all 72 final configurations were
frozen before new test access.

## Results

Classification: **PARTIAL_SUCCESS**.
LoRA-family mean CR-vs-original gain: 0.246 points.
Adapter-family mean CR-vs-original gain: 0.554 points.
LoRA consistency-specific gain: 0.020 points.
Adapter consistency-specific gain: 0.135 points.

CR-AOFT adds zero model parameters. Orthogonality is descriptive: mean
absolute deviation from 90 degrees was 0.759 for original AOFT
and 0.786 for CR-AOFT across the audited primary-seed settings.

## Scope and safeguards

Tuning and pilot runs never opened test data. Each final configuration has
one exclusive access claim. Results are limited to DTD, EuroSAT, and CLEVR
Count and should not be generalized beyond these tasks.
