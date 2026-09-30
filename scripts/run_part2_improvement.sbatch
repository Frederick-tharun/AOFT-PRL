#!/usr/bin/env bash
#SBATCH --job-name=aoft-cr
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/part2_improvement/%x-%A_%a.out
#SBATCH --error=logs/part2_improvement/%x-%A_%a.err

set -euo pipefail

REPO_ROOT="${AOFT_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PYTHON="$REPO_ROOT/.venv/bin/python"

cd "$REPO_ROOT"
test "$(git branch --show-current)" = aoft-lowdata-consistency
git merge-base --is-ancestor 2263048d99a912108088830f1f6f0c423827ad3a HEAD
test -n "${SLURM_JOB_ID:-}"
test -n "${SLURM_ARRAY_TASK_ID:-}"
test -n "${IMPROVEMENT_PLAN:-}"
test -f "$IMPROVEMENT_PLAN"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "$REPO_ROOT/logs/part2_improvement"
materialized=$(
  "$PYTHON" -m scripts.run_part2_improvement materialize-plan-row \
    --plan "$IMPROVEMENT_PLAN" \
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
stage=$(
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage"])' \
    "$config"
)

echo "IMPROVEMENT_PLAN=$IMPROVEMENT_PLAN"
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID:-}"
echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "HOSTNAME=$(hostname)"
echo "CONFIG=$config"
echo "RUN_DIR=$run_dir"
echo "STAGE=$stage"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ "$stage" == final ]] && "$PYTHON" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); raise SystemExit(0 if p.is_file() and json.load(open(p)).get("status")=="PASS" else 1)' "$run_dir/final_result.json"; then
  echo "IMPROVEMENT_FINAL_ALREADY_COMPLETE=$run_dir"
  exit 0
fi
if [[ "$stage" != final ]] && "$PYTHON" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); raise SystemExit(0 if p.is_file() and json.load(open(p)).get("status")=="PASS" else 1)' "$run_dir/training_result.json"; then
  echo "IMPROVEMENT_TRAINING_ALREADY_COMPLETE=$run_dir"
  exit 0
fi

"$PYTHON" -m scripts.part2_consistency --config "$config"
if [[ "$stage" == final ]]; then
  "$PYTHON" -m scripts.part2_consistency \
    --config "$config" \
    --evaluate \
    --checkpoint "$run_dir/trainable_checkpoint.pt"
fi

echo "CR_AOFT_STAGE_COMPLETE=$run_dir"
