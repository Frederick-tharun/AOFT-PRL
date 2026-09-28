# AOFT reproduction and low-data study

This repository reproduces and audits the Table 2 experiments from
*Efficient Adaptation of Pre-trained Vision Transformer underpinned by
Approximately Orthogonal Fine-Tuning Strategy* (ICCV 2025). It also contains
two preregistered follow-up studies of AOFT under limited labeled data.

## Project status

All planned experiments are complete. The CPU validation suite passes all 92
tests.

| Study | Execution status | Scientific outcome |
|---|---|---|
| Part 1: full 19-task VTAB-1k Table 2 reproduction | Complete: 19 of 19 datasets, 76 of 76 final evaluations | Mean differences from the paper: +2.20 (LoRA), +0.10 (LoRA+AOFT), +2.00 (Adapter), −0.42 (Adapter+AOFT*) points; 62 of 76 cells within ±5 points |
| Part 2: low-data extension | Complete, 180 of 180 rows | Frozen robustness hypothesis not supported |
| CR-AOFT: exploratory follow-up | Complete, 72 of 72 final rows | Partial success; most of the small gain comes from augmentation, the consistency-specific gain is small |
| Orthogonality analysis | Complete | Pretrained ViT-B/16 weight-vector angles concentrate near 90° |

DMLab uses an audited prepared VTAB release because the historical archive is
no longer available; its provenance limitation is recorded in the dataset
manifest and in
[`results/part1/data_validation/dmlab.json`](results/part1/data_validation/dmlab.json).
Completion status is in
[`results/part1/final/completion_status.json`](results/part1/final/completion_status.json).

The negative and partial scientific outcomes are experimental findings, not
execution failures.

## Main results

- Part 1: the leakage-free Table 2 pipeline completed all 76 dataset-method
  evaluations and passed its protocol and test-access audits. See
  [`results/part1/final/table2_reproduction.md`](results/part1/final/table2_reproduction.md)
  and
  [`results/part1/final/execution_summary.md`](results/part1/final/execution_summary.md).
- Part 2: AOFT greatly reduced trainable parameters and improved projection
  orthogonality, but did not improve aggregate low-data robustness on DTD,
  EuroSAT, and CLEVR Count. See
  [`results/part2/final/execution_summary.md`](results/part2/final/execution_summary.md).
- CR-AOFT: two-view consistency added no trainable parameters and produced
  modest mean gains, most of which the augmentation-only control also
  achieves. The preregistered classification is `PARTIAL_SUCCESS`.
  See
  [`results/part2_improvement/final/execution_summary.md`](results/part2_improvement/final/execution_summary.md).
- Orthogonality: layer-wise angle statistics for the pretrained ViT-B/16
  weights are in [`results/orthogonality/`](results/orthogonality/).
- Report figures: the corrected main-report versions of the Part 2
  degradation and robustness-gain figures are in
  [`results/report_figures/`](results/report_figures/) (regenerate with
  `.venv/bin/python -m scripts.part2_evaluate --report-figures`). The older
  versions in `results/part2/final/` are kept unchanged as part of the frozen
  Part 2 package.

## Repository guide

- `model/`: Table 2 LoRA, Adapter, AOFT, and AOFT* implementations.
- `AOFTDatasets/`, `train_vtab.py`, `train_fgvc.py`, `utils.py`, `tool/`:
  original AOFT release code, kept as the reference implementation; the
  reproduction pipeline uses only `AOFTDatasets/VTABDataLoader.py` from it.
- `scripts/prepare_vtab_data.py`, `scripts/validate_vtab_data.py`,
  `scripts/vtab_tasks.py`: pinned VTAB-1k preparation and strict validation.
- `scripts/analyze_orthogonality.py`: pretrained-weight angle analysis.
- `scripts/part1_*`: Table 2 training, evaluation, configuration, and audit
  pipeline.
- `scripts/part2_*`: deterministic low-data subsets, training, and analysis.
- `scripts/part2_consistency.py`: guarded CR-AOFT trainer and evaluator.
- `scripts/run_part2_improvement.py`: idempotent CR-AOFT coordinator and
  analysis entry point.
- `results/`: protocols, run records, test-access claims, aggregates, figures,
  and manifests. Model checkpoints and datasets are intentionally excluded from
  Git.
- `tests/`: framework, data, low-data, and consistency-regression tests.

## Environment

The completed runs used Python 3.12, PyTorch 2.6.0+cu124, torchvision
0.21.0+cu124, timm 0.9.16, NumPy 1.26.4, SciPy 1.13.1, and Matplotlib 3.9.2.
Install the pinned environment with:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

Cluster-specific details and the original environment creation commands are in
[`ENVIRONMENT_NOTES.md`](ENVIRONMENT_NOTES.md). VTAB preparation is documented
in [`VTAB_DATA_PREPARATION.md`](VTAB_DATA_PREPARATION.md).

## Validation

Run the complete CPU test suite:

```bash
.venv/bin/python -m unittest discover -v -s tests -p 'test_*.py'
```

Inspect the completed CR-AOFT execution state without changing it:

```bash
.venv/bin/python -m scripts.run_part2_improvement status
```

Recompute the independent final audit from raw results when the ignored local
saved checkpoints are present:

```bash
.venv/bin/python -m results.final_audit.audit_recompute
```

The authoritative protocol for the Table 2 method definitions and leakage-free
workflow is [`REPRODUCTION_PROTOCOL.md`](REPRODUCTION_PROTOCOL.md). The CR-AOFT
protocol was frozen before final test access and is preserved in
[`results/part2_improvement/protocol.md`](results/part2_improvement/protocol.md).

## Reproducibility safeguards

- Hyperparameter selection is validation-only.
- Final test access is guarded by frozen configuration hashes and exclusive
  access claims.
- Low-data subsets are deterministic, nested, and checksum-pinned.
- Scientific outputs have manifests and independent recomputation audits.
- Failed or superseded attempts remain in the audit trail and are excluded from
  aggregation according to the frozen protocols.
