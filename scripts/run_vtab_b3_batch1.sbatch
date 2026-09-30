#!/usr/bin/env bash
#SBATCH --job-name=aoft-vtab-b3-batch1
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/vtab-b3-batch1-%j.out
#SBATCH --error=logs/vtab-b3-batch1-%j.err

set -Eeuo pipefail

readonly REPO_ROOT="${AOFT_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
readonly WORK_ROOT="${AOFT_WORK_ROOT:-/home/woody/rlvl/rlvl177v}"
readonly LEGACY_PYTHON="${AOFT_LEGACY_ENV:-$WORK_ROOT/envs/vtab-legacy}/bin/python"
readonly PYTORCH_PYTHON="$REPO_ROOT/.venv/bin/python"
readonly DATA_ROOT="${AOFT_DATA_ROOT:-$WORK_ROOT/datasets/vtab}"
readonly SOURCE_ROOT="${AOFT_SOURCE_ROOT:-$WORK_ROOT/datasets/vtab_sources}"
readonly EVIDENCE_PATH="$REPO_ROOT/results/vtab/b3_batch1_validation.json"

cd "$REPO_ROOT"

export CUDA_VISIBLE_DEVICES=""
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80
export HTTP_PROXY=http://proxy.nhr.fau.de:80
export HTTPS_PROXY=http://proxy.nhr.fau.de:80
export TF_CPP_MIN_LOG_LEVEL=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

on_exit() {
  local status=$?
  printf 'B3_BATCH1_EXIT_STATUS=%s\n' "$status"
}
trap on_exit EXIT

printf 'B3_BATCH1_JOB_ID=%s\n' "${SLURM_JOB_ID:-unknown}"
printf 'B3_BATCH1_HOST=%s\n' "$(hostname)"
printf 'B3_BATCH1_STARTED_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

test -x "$LEGACY_PYTHON"
test -x "$PYTORCH_PYTHON"
test "$(git -C "$REPO_ROOT" branch --show-current)" = reproduction
git -C "$REPO_ROOT" diff --check
git -C "$REPO_ROOT" merge-base --is-ancestor 2f6f7ec HEAD

"$LEGACY_PYTHON" -m scripts.run_vtab_b3_batch1 \
  --repo-root "$REPO_ROOT" \
  --data-root "$DATA_ROOT" \
  --source-root "$SOURCE_ROOT" \
  --pytorch-python "$PYTORCH_PYTHON" \
  --evidence "$EVIDENCE_PATH"

printf 'B3_BATCH1_FINISHED_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
