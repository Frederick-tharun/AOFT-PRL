#!/usr/bin/env bash
#SBATCH --job-name=aoft-p2-train
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/part2/%x-%A_%a.out
#SBATCH --error=logs/part2/%x-%A_%a.err

set -euo pipefail

REPO_ROOT="${AOFT_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PYTHON="$REPO_ROOT/.venv/bin/python"

cd "$REPO_ROOT"
test "$(git branch --show-current)" = low-data-extension
git merge-base --is-ancestor de009690d14086817671aafff0b71741a81b0270 HEAD
git diff --check
test -n "${SLURM_JOB_ID:-}"
test -n "${SLURM_ARRAY_TASK_ID:-}"
test -n "${PART2_PLAN:-}"
test -f "$PART2_PLAN"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "$REPO_ROOT/logs/part2"
materialized=$(
  "$PYTHON" -m scripts.run_part2 materialize-plan-row \
    --plan "$PART2_PLAN" \
    --task-id "$SLURM_ARRAY_TASK_ID"
)
config=$(
  "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["path"])' \
    <<< "$materialized"
)
run_dir=$(
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["output_dir"])' \
    "$config"
)
pilot=$(
  "$PYTHON" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["pilot"]).lower())' \
    "$config"
)

echo "PART2_PLAN=$PART2_PLAN"
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID:-}"
echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "HOSTNAME=$(hostname)"
echo "CONFIG=$config"
echo "RUN_DIR=$run_dir"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if "$PYTHON" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); raise SystemExit(0 if p.is_file() and json.load(open(p)).get("status")=="PASS" else 1)' "$run_dir/final_result.json"; then
  echo "PART2_ALREADY_COMPLETE=$run_dir"
  exit 0
fi
if [[ "$pilot" == true ]] && "$PYTHON" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); raise SystemExit(0 if p.is_file() and json.load(open(p)).get("status")=="PASS" else 1)' "$run_dir/training_result.json"; then
  echo "PART2_PILOT_ALREADY_COMPLETE=$run_dir"
  exit 0
fi

"$PYTHON" -m scripts.part2_train --config "$config"
if [[ "$pilot" == false ]]; then
  "$PYTHON" -m scripts.part2_evaluate \
    --config "$config" \
    --checkpoint "$run_dir/trainable_checkpoint.pt"
fi
git diff --check

echo "PART2_TRAINING_COMPLETE=$run_dir"

