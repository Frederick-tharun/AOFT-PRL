#!/usr/bin/env bash
#SBATCH --job-name=aoft-p1-data
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/part1/%x-%j.out
#SBATCH --error=logs/part1/%x-%j.err

set -euo pipefail

REPO_ROOT="${AOFT_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
WORK_ROOT="${AOFT_WORK_ROOT:-/home/woody/rlvl/rlvl177v}"
LEGACY_PYTHON="${AOFT_LEGACY_ENV:-$WORK_ROOT/envs/vtab-legacy}/bin/python"
PYTORCH_PYTHON="$REPO_ROOT/.venv/bin/python"

cd "$REPO_ROOT"
test "$(git branch --show-current)" = reproduction
git merge-base --is-ancestor 9535247 HEAD
git diff --check
test -n "${PART1_DATA_BATCH:-}"

export CUDA_VISIBLE_DEVICES=""
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80
export HTTP_PROXY=http://proxy.nhr.fau.de:80
export HTTPS_PROXY=http://proxy.nhr.fau.de:80
export PYTHONUNBUFFERED=1

"$PYTORCH_PYTHON" -m scripts.run_part1 verify-allowlist

case "$PART1_DATA_BATCH" in
  batch2)
    datasets=(eurosat patch_camelyon dmlab)
    ;;
  batch3)
    datasets=(clevr_count clevr_dist dsprites_loc dsprites_ori smallnorb_azi smallnorb_ele kitti)
    ;;
  batch4)
    datasets=(sun397)
    ;;
  *)
    echo "Unknown PART1_DATA_BATCH=$PART1_DATA_BATCH" >&2
    exit 2
    ;;
esac

echo "PART1_DATA_BATCH=$PART1_DATA_BATCH"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "HOSTNAME=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

for dataset in "${datasets[@]}"; do
  echo "===== PREPARE_AND_VALIDATE $dataset ====="
  "$LEGACY_PYTHON" -m scripts.run_part1 prepare-one --dataset "$dataset"
done

"$PYTORCH_PYTHON" -m unittest -v tests.test_vtab_data_pipeline
"$PYTORCH_PYTHON" -m unittest discover -s tests -v
"$PYTORCH_PYTHON" -m scripts.run_part1 verify-allowlist
git diff --check

echo "PART1_DATA_BATCH_COMPLETE=$PART1_DATA_BATCH"
