# AOFT Part 1 focused discrepancy audit

Timestamp: `2026-08-27T06:58:10Z`

Status: `PASS_NO_BLOCKING_SYSTEMIC_BUG`

## CIFAR

Classification: `UNRESOLVED`

The reproduced accuracies are 86.19 (LoRA), 84.20 (LoRA+AOFT), 85.86 (Adapter), and 85.28 (Adapter+AOFT*), respectively +19.09, +10.60, +16.66, and +10.68 points above the printed paper cells.

The `cifar100:3.0.2` export uses the pinned 800/200/1000/10000 VTAB splits. `results/vtab/cifar_modern_vs_legacy.json` proves identical split expressions, counts, labels, source IDs, and pixel hashes against the provenance-aware legacy export. The audit also confirmed the pinned ImageNet-21K checkpoint, zero-head reset, 100 epochs with 10 warmup epochs, AdamW and warmup/cosine schedule, checked-in augmentation/preprocessing, Table-2 method semantics and PEFT counts, validation-only selections, fresh final reset, and matching final configuration hashes.

No shared protocol bug was proven. The discrepancy remains unresolved and the validated results are preserved.

## KITTI LoRA

Classification: `UNRESOLVED`

The reproduced accuracy is 36.56821378340366% versus 78.5% in the paper, a difference of -41.93178621659634 points.

The audit confirmed `kitti:3.2.0`, the pinned train/validation/test split expressions, 800/200/1000/711 counts, and the four-class closest-vehicle distance rule using vehicle types below 3 and thresholds `[-100, 8, 20, 999]`. The data validator and protocol fingerprint pass. Candidate 1 was selected from tuning job `1792739_97` using validation accuracy only (83.0%), and its hash matches the accepted final configuration. Final training used a fresh zero-head ViT from the pinned checkpoint, Wq/Wv-only rank-8 LoRA, the checked-in preprocessing, and exactly one guarded test access. Its training curve is stable: 95.0% peak train accuracy, 94.2% final train accuracy, and 0.1874668902158737 final loss.

No split, label, checkpoint, reset, method, preprocessing, selection, hash, stability, or test-access defect was proven. Test accuracy was not used to choose another configuration; the existing result is preserved.
