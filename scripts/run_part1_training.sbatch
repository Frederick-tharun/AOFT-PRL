#!/usr/bin/env bash
#SBATCH --job-name=aoft-p1-train
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/part1/%x-%A_%a.out
#SBATCH --error=logs/part1/%x-%A_%a.err

set -euo pipefail

REPO_ROOT="${AOFT_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PYTHON="$REPO_ROOT/.venv/bin/python"

cd "$REPO_ROOT"
test "$(git branch --show-current)" = reproduction
git merge-base --is-ancestor 9535247 HEAD
git diff --check
test -n "${SLURM_JOB_ID:-}"
test -n "${SLURM_ARRAY_TASK_ID:-}"
test -n "${PART1_TRAINING_STAGE:-}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

"$PYTHON" -m scripts.run_part1 verify-allowlist

methods=(lora lora_aoft adapter adapter_aoft_star)
task_id=$SLURM_ARRAY_TASK_ID
candidate_args=()
config_mode=standard
run_stage=$PART1_TRAINING_STAGE
case "$PART1_TRAINING_STAGE" in
  pilot_tune)
    datasets=(dtd eurosat clevr_count)
    if (( task_id < 0 || task_id >= 12 )); then
      echo "Invalid pilot array task $task_id" >&2
      exit 2
    fi
    dataset=${datasets[$((task_id / 4))]}
    method=${methods[$((task_id % 4))]}
    epochs=${PART1_PILOT_EPOCHS:-2}
    warmup_epochs=${PART1_PILOT_WARMUP_EPOCHS:-1}
    run_dir="$REPO_ROOT/results/part1/runs/pilot_tune/$dataset/$method/job-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    ;;
  tune)
    datasets=(caltech101 cifar dtd oxford_flowers102 oxford_iiit_pet svhn sun397 patch_camelyon eurosat clevr_count clevr_dist dmlab kitti dsprites_loc dsprites_ori smallnorb_azi smallnorb_ele)
    if (( task_id < 0 || task_id >= 136 )); then
      echo "Invalid tuning array task $task_id" >&2
      exit 2
    fi
    dataset=${datasets[$((task_id / 8))]}
    method=${methods[$(((task_id / 2) % 4))]}
    candidate=$((task_id % 2))
    epochs=100
    warmup_epochs=10
    run_dir="$REPO_ROOT/results/part1/runs/tune/$dataset/$method/candidate-$candidate/job-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    candidate_args=(--candidate-index "$candidate")
    ;;
  scientific_tune)
    plan="$REPO_ROOT/results/part1/scientific_tuning_plan.csv"
    if (( task_id < 0 || task_id >= 44 )); then
      echo "Invalid scientific tuning array task $task_id" >&2
      exit 2
    fi
    row=$("$PYTHON" -c 'import csv,sys; rows=list(csv.DictReader(open(sys.argv[1], newline=""))); r=rows[int(sys.argv[2])]; print(",".join(r[k] for k in ("task_id","dataset","method","candidate_index","learning_rate","weight_decay","drop_path","batch_size")))' "$plan" "$task_id")
    IFS=, read -r recorded_task dataset method candidate learning_rate weight_decay drop_path batch_size <<< "$row"
    if [[ "$recorded_task" != "$task_id" ]]; then
      echo "Scientific tuning plan/task mismatch" >&2
      exit 2
    fi
    epochs=100
    warmup_epochs=10
    run_stage=tune
    run_dir="$REPO_ROOT/results/part1/runs/tune/$dataset/$method/candidate-$candidate/job-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    candidate_args=(
      --learning-rate "$learning_rate"
      --weight-decay "$weight_decay"
      --drop-path "$drop_path"
      --batch-size "$batch_size"
    )
    ;;
  final_train)
    datasets=(caltech101 cifar dtd oxford_flowers102 oxford_iiit_pet svhn sun397 patch_camelyon eurosat clevr_count clevr_dist dmlab kitti dsprites_loc dsprites_ori smallnorb_azi smallnorb_ele)
    if (( task_id < 0 || task_id >= 68 )); then
      echo "Invalid final-training array task $task_id" >&2
      exit 2
    fi
    dataset=${datasets[$((task_id / 4))]}
    method=${methods[$((task_id % 4))]}
    run_dir="$REPO_ROOT/results/part1/runs/final_train/$dataset/$method/job-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    config_mode=final
    ;;
  *)
    echo "Unsupported PART1_TRAINING_STAGE=$PART1_TRAINING_STAGE" >&2
    exit 2
    ;;
esac
config="$run_dir/submitted_config.json"

mkdir -p "$run_dir"
echo "PART1_TRAINING_STAGE=$PART1_TRAINING_STAGE"
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "SLURM_ARRAY_JOB_ID=$SLURM_ARRAY_JOB_ID"
echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "HOSTNAME=$(hostname)"
echo "DATASET=$dataset"
echo "METHOD=$method"
echo "RUN_DIR=$run_dir"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ "$config_mode" == final ]]; then
  "$PYTHON" -m scripts.run_part1 make-final-config \
    --dataset "$dataset" \
    --method "$method" \
    --output "$config" \
    --output-dir "$run_dir"
else
  "$PYTHON" -m scripts.run_part1 make-config \
    --dataset "$dataset" \
    --method "$method" \
    --stage "$run_stage" \
    --output "$config" \
    --output-dir "$run_dir" \
    --epochs "$epochs" \
    --warmup-epochs "$warmup_epochs" \
    --seed 42 \
    --num-workers 6 \
    "${candidate_args[@]}"
fi

"$PYTHON" -m scripts.part1_train --config "$config"
"$PYTHON" -m scripts.run_part1 validate-run --run-dir "$run_dir"
if [[ "$config_mode" == final ]]; then
  "$PYTHON" -m scripts.part1_evaluate \
    --config "$config" \
    --checkpoint "$run_dir/trainable_checkpoint.pt"
  "$PYTHON" -m scripts.run_part1 validate-final-run --run-dir "$run_dir"
fi
"$PYTHON" -m scripts.run_part1 verify-allowlist
git diff --check

echo "PART1_TRAINING_COMPLETE=$PART1_TRAINING_STAGE/$dataset/$method"
