# Run artifacts

This branch holds the files that are deliberately excluded from `main` by
`.gitignore`, so that `main` stays small. It shares no history with `main`.
Paths mirror the repository layout, so the files can be laid over a checkout.

| Path | Contents |
|---|---|
| `results/**/trainable_checkpoint.pt` | 578 trained PEFT and head parameter checkpoints (stored with Git LFS). `results.final_audit.audit_recompute` needs them. |
| `logs/` | Slurm stdout/stderr for every data, training and evaluation job, indexed by `results/part1/final/logs_index.json`. |
| `results/orthogonality/block0_sanity/`, `previous_line_plots/` | Superseded orthogonality sanity checks and plots. |
| `AOFT_Part2_FINAL_REVIEW.tar.gz`, `AOFT_LowData_Improvement_FINAL_REVIEW.tar.gz` | Review packages of the Part 2 and CR-AOFT studies. |
| `dr_extract.log`, `dr_prepare.log` | Diabetic Retinopathy extraction and preparation logs. |
| `scripts/*.orig`, `tests/*.orig` | Pre-patch versions of files changed during Part 2. |
| `hpc_snapshots/aoft_baseline_snapshot/` | Result-tree SHA-256 list, test-access log and job wrappers captured before the final resisc45, diabetic_retinopathy and dmlab runs. |

Not stored anywhere in Git: the Python environments (rebuild from the lock
files), the pretrained ViT-B/16 checkpoint (download link and SHA-256 in the
`main` README), and the prepared VTAB datasets (rebuild with
`VTAB_DATA_PREPARATION.md`).

## Restoring into a checkout of `main`

```bash
git lfs install
git fetch origin run-artifacts
git worktree add ../aoft-artifacts run-artifacts
cp -rn ../aoft-artifacts/results ../aoft-artifacts/logs .
```
