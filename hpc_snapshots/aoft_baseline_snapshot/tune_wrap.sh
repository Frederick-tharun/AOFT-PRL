set -euo pipefail
REPO_ROOT=/home/hpc/rlvl/rlvl177v/PRL/AOFT_Project
PYTHON="$REPO_ROOT/.venv/bin/python"
cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
datasets=(resisc45 diabetic_retinopathy dmlab)
methods=(lora lora_aoft adapter adapter_aoft_star)
task_id=$SLURM_ARRAY_TASK_ID
dataset=${datasets[$((task_id / 8))]}
method=${methods[$(((task_id / 2) % 4))]}
candidate=$((task_id % 2))
run_dir="$REPO_ROOT/results/part1/runs/tune/$dataset/$method/candidate-$candidate/job-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
config="$run_dir/submitted_config.json"
mkdir -p "$run_dir"
echo "PART1_TRAINING_STAGE=tune DATASET=$dataset METHOD=$method CANDIDATE=$candidate RUN_DIR=$run_dir HOST=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PYTHON" -m scripts.run_part1 make-config --dataset "$dataset" --method "$method" --stage tune \
  --output "$config" --output-dir "$run_dir" --epochs 100 --warmup-epochs 10 --seed 42 --num-workers 6 \
  --candidate-index "$candidate"
"$PYTHON" -m scripts.part1_train --config "$config"
"$PYTHON" -m scripts.run_part1 validate-run --run-dir "$run_dir"
echo "PART1_TRAINING_COMPLETE=tune/$dataset/$method/candidate-$candidate"
