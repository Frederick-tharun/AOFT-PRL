# AOFT Table-2 Reproduction Protocol

This document records the decisions used by the VTAB reproduction framework.
Four primary methods and two explicit starred/unstarred diagnostic variants are
implemented without hidden configuration aliases. It distinguishes published definitions from explicit reproduction
assumptions.

## Fixed model and counting convention

- Backbone: supervised ImageNet-21K ViT-B/16 in Google NPZ format.
- Hidden dimension: 768; transformer blocks: 12.
- LoRA rank and Adapter bottleneck dimension: 8.
- Report PEFT-only parameters, classification-head parameters, and their sum
  separately. A task head with `C` classes contains `769 * C` parameters.
- All pretrained backbone weights, biases, and LayerNorm parameters are frozen.
- Table-2 construction defaults to `zero_head=True`. After NPZ loading, both
  classification-head weight and bias are explicitly zeroed, matching the
  original `train_vtab.py` downstream-model construction.

## Published definitions followed

- The AO generator follows published AOFT Eq. 5. Its denominator is exactly
  `1 + q0`; no epsilon is inserted. A fail-fast guard raises a clear error when
  `|1 + q0| < 1e-6` or is non-finite, before a singular update can produce
  silent NaNs. The different denominator in the released repository is not used.
- Table-2 LoRA and LoRA+AOFT modify Wq and Wv only in all 12 blocks. Wk, Wo,
  FC1, and FC2 remain frozen and unmodified.
- Unstarred AOFT uses `AO(q_down) @ AO(q_up).T` and has no lambda.
- AOFT* scales the down matrix columns:
  `(AO(q_down) * lambda[None, :]) @ AO(q_up).T`.
- Table-2 Adapter methods use one FFN-side Adapter per block. Both vanilla
  Adapter and Adapter+AOFT receive the exact `FFN(LN(x))` output, transform that
  value, and only then enter the outer residual: `x = h + drop_path(adapter(f))`.
  No extra LayerNorm or MHA Adapter is present. The released MHA+FFN two-location
  implementation corresponds to an appendix ablation and is not the default.
- Adapter+AOFT* uses the literal linear residual interpretation of Eq. 7 and
  the released implementation. It has no conventional projection biases,
  activation, or additional LayerNorm.

## Explicit reproduction assumptions

The following details are not fully specified by the paper:

- Vanilla LoRA uses `rank=8`, `alpha=8`, and therefore scale 1. Its A matrix
  uses the standard Kaiming-uniform LoRA initialization and B is zero, making
  the initial LoRA update exactly zero.
- AOFT q vectors and their separate q0 scalars are initialized to zero, as in
  the released repository. Under Eq. 5 this produces a nonzero initial low-rank
  AOFT update (unlike zero-initialized LoRA). The q0 gradients can be zero on the
  first backward pass while other meaningful q/lambda parameters receive
  gradients; optimizer steps allow the parameterization and update to evolve.
- The optional LoRA-style AOFT* lambda uses a normal initialization, matching
  `ViT_unitary_lora.py`.
- Adapter AOFT* lambda uses a uniform `[0, 1)` initialization, matching
  `ViT_unitary_adapter.py`.
- Vanilla Adapter uses one 768-to-8 down projection, GELU, and one 8-to-768 up
  projection, including both biases. The down projection uses its normal
  PyTorch initialization, the up projection is zero, and both biases are zero.
  This preserves the pretrained function at initialization.
- Pretrained biases are always retained by LoRA and AOFT linear updates.

## Explicit method and variant names

| Method name | Configuration | PEFT-only parameters | Primary |
|---|---|---:|---|
| `lora` | Wq/Wv, rank 8, alpha 8 | 294,912 | yes |
| `lora_aoft` | Wq/Wv, unstarred AOFT | 36,864 | yes |
| `lora_aoft_star` | Wq/Wv, AOFT* with lambda | 37,056 | diagnostic |
| `adapter` | one FFN Adapter, bottleneck 8 | 156,768 | yes |
| `adapter_aoft` | one FFN unstarred AOFT Adapter | 18,432 | diagnostic |
| `adapter_aoft_star` | one FFN AOFT* Adapter | 18,528 | yes |

The primary tuple is `lora`, `lora_aoft`, `adapter`, and
`adapter_aoft_star`. Scaling cannot be silently toggled under an unstarred name;
callers must select the explicit starred or unstarred method name so logs remain
unambiguous.

The released Q/V/FC1/FC2 LoRA+AOFT implementation and two-location
MHA+FFN Adapter implementation are appendix ablations, not Table-2 defaults.

## Leakage-free VTAB workflow

The framework records and enforces two experiment stages:

- Tune: train on `train800.txt`, select only with `val200.txt`, and never load
  or evaluate `test.txt`.
- Final: reset the model, train on `train800val200.txt` with frozen
  hyperparameters for the paper-specified 100 epochs, and evaluate `test.txt`
  exactly once. Test accuracy must never select a checkpoint, epoch,
  hyperparameter, method, or seed.

Before a final run may open `test.txt`, a training-only stability gate rejects
an unmistakable catastrophic collapse: final training accuracy dropping more
than 30 percentage points from its own peak while final training loss exceeds
both three times its own minimum and 1.0. The gate reads neither validation nor
test metrics and does not alter the model, optimizer, schedule, data, or method.

The workflow has been executed for all 19 VTAB tasks, giving 76 final
evaluations; the final status is `PART1_COMPLETE`. `diabetic_retinopathy` and
`resisc45` were prepared from their official manual sources. `dmlab` was
prepared from an audited prepared VTAB release because the historical archive
is no longer available, and is classified
`EQUIVALENT_WITH_PROVENANCE_LIMITATION`. The execution record is in
`results/part1/final/completion_status.json`.

Dataset preparation, guarded training and evaluation, aggregation, and Slurm
entry points are implemented in `scripts/`. The completed Part 2 low-data and
CR-AOFT follow-up protocols are preserved under `results/part2/` and
`results/part2_improvement/`, respectively.
