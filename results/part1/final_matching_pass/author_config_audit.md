# Author configuration audit

Audit date: 2026-08-30. Sources are pinned where a commit is available.

## Provenance finding

The AOFT Table 2 vanilla Adapter and LoRA rows are byte-for-byte identical to the corresponding rows published by the V-PETL benchmark. The released AOFT repository contains AOFT model files and per-dataset VTAB configuration, but no vanilla Adapter/LoRA implementation, Table-2 YAML, shell commands, checkpoints, or logs. Consequently, the only public executable provenance for those two rows is V-PETL, not the AOFT training stack.

Primary sources:

- AOFT paper and Appendix E: https://arxiv.org/html/2507.13260v1
- AOFT release tree: https://github.com/CalliopeYang/AOFT/tree/2ffd89c0ce9c89f0449143bbc2920fa637c54a2b
- AOFT VTAB configuration: https://github.com/CalliopeYang/AOFT/blob/2ffd89c0ce9c89f0449143bbc2920fa637c54a2b/AOFTDatasets/VTABConfig.py
- AOFT loader: https://github.com/CalliopeYang/AOFT/blob/2ffd89c0ce9c89f0449143bbc2920fa637c54a2b/AOFTDatasets/VTABDataLoader.py
- AOFT training loop: https://github.com/CalliopeYang/AOFT/blob/2ffd89c0ce9c89f0449143bbc2920fa637c54a2b/train_vtab.py
- V-PETL results and setup: https://github.com/synbol/Parameter-Efficient-Transfer-Learning-Benchmark/tree/c188fad2930fa2d1c07a8a64848427fd24ce6006
- V-PETL LoRA commands: https://github.com/synbol/Parameter-Efficient-Transfer-Learning-Benchmark/blob/c188fad2930fa2d1c07a8a64848427fd24ce6006/ImageClassification/scripts/run_vit_lora.sh
- V-PETL Adapter commands: https://github.com/synbol/Parameter-Efficient-Transfer-Learning-Benchmark/blob/c188fad2930fa2d1c07a8a64848427fd24ce6006/ImageClassification/scripts/run_vit_adapter.sh
- V-PETL loader: https://github.com/synbol/Parameter-Efficient-Transfer-Learning-Benchmark/blob/c188fad2930fa2d1c07a8a64848427fd24ce6006/ImageClassification/dataloader/vtab.py
- V-PETL LoRA training loop: https://github.com/synbol/Parameter-Efficient-Transfer-Learning-Benchmark/blob/c188fad2930fa2d1c07a8a64848427fd24ce6006/ImageClassification/train/train_model_lora.py

## Exact public commands for affected vanilla cells

All use ViT-B/16 ImageNet-21K, seed 42, 100 epochs, 10 warmup epochs, batch 64, rank 8 for LoRA or reduction factor 96 (bottleneck 8) for Adapter, and stochastic depth 0.1. CIFAR also uses label smoothing 0.1. CLEVR Count enables the released strong augmentation; the other affected structured tasks do not.

| Dataset | Method | LR | WD | Released augmentation |
|---|---:|---:|---:|---|
| CIFAR-100 | LoRA | 0.005 | 0.005 | false |
| CIFAR-100 | Adapter | 0.01 | 1.0 | false |
| CLEVR Count | LoRA / Adapter | 0.0033 | 0.01 | true |
| CLEVR Distance | LoRA / Adapter | 0.0018 | 0.005 | false |
| dSprites Location | LoRA / Adapter | 0.003 | 0.001 | false |
| dSprites Orientation | LoRA / Adapter | 0.01 | 0.05 | false |
| SmallNORB Elevation | LoRA / Adapter | 0.0011 | 0.0005 | false |

V-PETL directly resizes to 224 with torchvision's default interpolation and ImageNet normalization. Its public `--eval True` path trains on `train800val200.txt`, opens `test.txt` as the evaluation loader, evaluates it every ten epochs, and records the maximum as `best_acc`. That selection rule is incompatible with this reproduction's prohibition on test-guided selection.

## Public AOFT configuration for affected AOFT cells

| Dataset | Table-2 method | LR | WD | residual dropout field | batch | simple augmentation |
|---|---:|---:|---:|---:|---:|---|
| CIFAR-100 | LoRA+AOFT / Adapter+AOFT* | 0.01 | 0.5 | 0.5 | 32 | false |
| CLEVR Count | Adapter+AOFT* | 0.001 | 0.0005 | 0.5 | 16 | true |
| CLEVR Distance | Adapter+AOFT* | 0.005 | 0.0005 | 0.2 | 32 | true |

Those are already the local starting configurations. The released AOFT training script also evaluates the test split every epoch and retains its maximum, so its published selection behavior cannot be adopted.

## Search-grid conclusion

Appendix E lists LR `{0.2, 0.1, 0.05, 0.01, 0.005, 0.001, 0.0001}`, WD `{0.05, 0.01, 0.005, 0.001, 0}`, dropout `{0, 0.1, 0.3, 0.5, 0.7}`, and batch `{256, 128, 32}`. The public per-dataset commands/configuration contain values outside that grid (for example LR 0.0033, WD 1.0, WD 0.5, and batch 16/64), and neither repository documents a Cartesian search procedure. Exact author commands therefore take precedence over inventing a 525-point Cartesian grid. Previous validation-only expansion already tested the affected pairs under the clean AOFT protocol; further search intended to lower high CIFAR accuracy would be test-guided tuning.

## Reproducibility decision

No public configuration defines a single, leakage-free experiment that generates all four AOFT Table-2 rows. Running V-PETL's exact public procedure would violate the test rule. Substituting val200 selection would be an undocumented hybrid and could not legitimately replace a Table-2 cell. No GPU rerun is therefore authorized by this audit.
