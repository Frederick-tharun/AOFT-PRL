#!/usr/bin/env bash
#SBATCH --job-name=aoft-orthogonality
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --chdir=/home/hpc/rlvl/rlvl177v/PRL/AOFT_Project
#SBATCH --output=/home/hpc/rlvl/rlvl177v/PRL/AOFT_Project/logs/orthogonality-%j.out
#SBATCH --error=/home/hpc/rlvl/rlvl177v/PRL/AOFT_Project/logs/orthogonality-%j.err

set -euo pipefail

env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  /home/hpc/rlvl/rlvl177v/PRL/AOFT_Project/.venv/bin/python \
  /home/hpc/rlvl/rlvl177v/PRL/AOFT_Project/scripts/analyze_orthogonality.py \
  --checkpoint /home/hpc/rlvl/rlvl177v/PRL/AOFT_Project/checkpoints/imagenet21k/ViT-B_16.npz \
  --output-dir /home/hpc/rlvl/rlvl177v/PRL/AOFT_Project/results/orthogonality \
  --blocks 0 1 2 3 4 5 6 7 8 9 10 11 \
  --matrix-types Wq Wk Wv Wo WFC1 WFC2 \
  --tile-size 512 \
  --bin-width 1
