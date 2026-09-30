#!/usr/bin/env bash
#SBATCH --job-name=aoft-p1-cv2
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=logs/part1/%x-%j.out
#SBATCH --error=logs/part1/%x-%j.err

set -euo pipefail

REPO_ROOT="${AOFT_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
WORK_ROOT="${AOFT_WORK_ROOT:-/home/woody/rlvl/rlvl177v}"
LEGACY_PYTHON="${AOFT_LEGACY_ENV:-$WORK_ROOT/envs/vtab-legacy}/bin/python"
PREFLIGHT_ROOT="${AOFT_SOURCE_ROOT:-$WORK_ROOT/datasets/vtab_sources}/tfds/preflight"

cd "$REPO_ROOT"
test "$(git branch --show-current)" = reproduction
git merge-base --is-ancestor 9535247 HEAD
git diff --check

export CUDA_VISIBLE_DEVICES=""
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80
export HTTP_PROXY=http://proxy.nhr.fau.de:80
export HTTPS_PROXY=http://proxy.nhr.fau.de:80

"$LEGACY_PYTHON" -m pip install \
    --no-deps \
    --disable-pip-version-check \
    opencv-python-headless==4.5.5.64

"$LEGACY_PYTHON" - <<'PY'
import platform
import cv2
import tensorflow as tf
import tensorflow_datasets as tfds

assert platform.python_version() == "3.7.12"
assert tf.__version__ == "2.7.4"
assert tfds.__version__ == "4.4.0+nightly"
assert tf.config.list_physical_devices("GPU") == []
assert cv2.__version__ == "4.5.5"
print(
    "VERSIONS_OK",
    platform.python_version(),
    tf.__version__,
    tfds.__version__,
    cv2.__version__,
)
PY

"$LEGACY_PYTHON" scripts/preflight_vtab_builders.py \
    --source-root "$PREFLIGHT_ROOT" \
    --output results/vtab/legacy_builder_preflight.json

.venv/bin/python - <<'PY'
import json

with open("results/vtab/legacy_builder_preflight.json", encoding="utf-8") as handle:
    report = json.load(handle)
assert report["overall_status"] == "PASS"
assert len(report["builders"]) == 14
sun = next(
    row
    for row in report["builders"]
    if row["requested"] == "sun397/tfds:4.0.0"
)
assert sun["dependency_availability"]["cv2"] is True
assert report["download_and_prepare_called"] is False
print("PREFLIGHT_OK")
PY

.venv/bin/python -m scripts.run_part1 verify-allowlist
git diff --check
