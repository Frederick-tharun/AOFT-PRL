# AOFT reproduction and low-data study

This repository reproduces and audits the Table 2 experiments from
*Efficient Adaptation of Pre-trained Vision Transformer underpinned by
Approximately Orthogonal Fine-Tuning Strategy* (ICCV 2025). It also contains
two preregistered follow-up studies of AOFT under limited labeled data.

## Project status

The implementation and every experiment that can run with the available data
are complete. The current CPU validation suite passes all 87 tests.

| Study | Execution status | Scientific outcome |
|---|---|---|
| Part 1: Table 2 reproduction | Complete with external data blockers | 16 of 19 VTAB datasets available; 64 final runs completed |
| Part 2: low-data robustness | Complete, 180 of 180 rows | Frozen hypothesis not supported |
| CR-AOFT follow-up | Complete, 72 of 72 final rows | Partial success; small consistency-specific gains |

Part 1 cannot cover `diabetic_retinopathy`, `dmlab`, or `resisc45` until the
official manual archives are supplied. No runnable data or runnable experiment
is missing. The exact external requirements are recorded in
[`results/part1/final/completion_status.json`](results/part1/final/completion_status.json).

The negative and partial scientific outcomes are experimental findings, not
execution failures.

## Main results

- Part 1: the leakage-free Table 2 pipeline passed its protocol audit on all
  available datasets. See
  [`results/part1/final/execution_summary.md`](results/part1/final/execution_summary.md).
- Part 2: AOFT greatly reduced trainable parameters and improved projection
  orthogonality, but did not improve aggregate low-data robustness on DTD,
  EuroSAT, and CLEVR Count. See
  [`results/part2/final/execution_summary.md`](results/part2/final/execution_summary.md).
- CR-AOFT: two-view consistency added no trainable parameters and produced
  modest mean gains. The preregistered classification is `PARTIAL_SUCCESS`.
  See
  [`results/part2_improvement/final/execution_summary.md`](results/part2_improvement/final/execution_summary.md).

## Repository guide

- `model/`: Table 2 LoRA, Adapter, AOFT, and AOFT* implementations.
- `AOFTDatasets/`: original and reproduction data loaders.
- `scripts/part1_*`: Table 2 training, evaluation, configuration, and audit
  pipeline.
- `scripts/part2_*`: deterministic low-data subsets, training, and analysis.
- `scripts/part2_consistency.py`: guarded CR-AOFT trainer and evaluator.
- `scripts/run_part2_improvement.py`: idempotent CR-AOFT coordinator and
  analysis entry point.
- `results/`: protocols, run records, test-access claims, aggregates, figures,
  and manifests. Model checkpoints are intentionally excluded from Git.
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
