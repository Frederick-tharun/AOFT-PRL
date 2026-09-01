"""Part 2 training loop using the exact frozen Part 1 optimizer implementation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any, Dict, List

import torch

from model.vtab_methods import build_vtab_model, parameter_counts, trainable_parameters
from scripts.part1_config import (
    CHECKPOINT,
    CHECKPOINT_SHA256,
    EXPECTED_PEFT_PARAMETERS,
    FINAL_TRAIN_MAX_ACCURACY_DROP_POINTS,
    FINAL_TRAIN_MAX_LOSS_INCREASE_FACTOR,
    FINAL_TRAIN_MIN_COLLAPSE_LOSS,
    get_dataset,
)
from scripts.part1_train import (
    _atomic_torch_save,
    _optimizer_groups,
    _parameter_digest,
    _train_epoch,
    _trainable_state,
)
from scripts.part1_utils import (
    append_jsonl,
    assess_training_curve_stability,
    atomic_write_csv,
    atomic_write_json,
    set_reproducible_seed,
    sha256_file,
    utc_timestamp,
)
from scripts.part2_config import Part2RunConfig
from scripts.part2_data import build_training_loader, subset_manifest_record


def _all_parameters_finite(model) -> bool:
    return all(bool(torch.isfinite(parameter).all().item()) for parameter in model.parameters())


def train(config_path: Path) -> Dict[str, Any]:
    raw_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    run = Part2RunConfig.from_mapping(raw_config)
    output_dir = Path(run.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "training_result.json").exists():
        existing = json.loads((output_dir / "training_result.json").read_text(encoding="utf-8"))
        if existing.get("status") == "PASS" and existing.get("configuration_hash") == run.configuration_hash:
            return existing
        raise RuntimeError("run directory contains a different or incomplete prior attempt")
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Part 2 training requires a Slurm GPU job")
    if sha256_file(CHECKPOINT) != CHECKPOINT_SHA256:
        raise RuntimeError("pretrained checkpoint checksum mismatch")
    manifest = subset_manifest_record(run.dataset, run.budget)
    if manifest["sha256"] != run.subset_sha256:
        raise RuntimeError("run configuration subset SHA-256 mismatch")

    atomic_write_json(
        output_dir / "run_config.json",
        dict(raw_config, configuration_hash=run.configuration_hash),
    )
    set_reproducible_seed(run.seed)
    spec = get_dataset(run.dataset)
    model = build_vtab_model(
        run.method,
        num_classes=spec.num_classes,
        checkpoint=CHECKPOINT,
        drop_path=run.drop_path,
        zero_head=True,
    )
    counts = parameter_counts(model)
    if counts.peft_parameter_count != EXPECTED_PEFT_PARAMETERS[run.method]:
        raise RuntimeError("PEFT parameter count changed")
    if torch.count_nonzero(model.head.weight).item() or torch.count_nonzero(model.head.bias).item():
        raise RuntimeError("checkpoint load did not preserve zero head")
    initial_frozen_digest = _parameter_digest(model, trainable=False)
    initial_trainable_digest = _parameter_digest(model, trainable=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model.to(device)
    loader = build_training_loader(
        run.dataset,
        run.budget,
        batch_size=run.batch_size,
        num_workers=run.num_workers,
        seed=run.seed,
    )
    optimizer = torch.optim.AdamW(
        _optimizer_groups(model, run.learning_rate, run.weight_decay)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    steps_per_epoch = len(loader)
    total_steps = run.epochs * steps_per_epoch
    warmup_steps = run.warmup_epochs * steps_per_epoch
    rows: List[Dict[str, Any]] = []
    global_step = 0
    step_diagnostic = None
    started = time.monotonic()
    for epoch in range(1, run.epochs + 1):
        training = _train_epoch(
            model,
            loader,
            optimizer,
            scaler,
            device,
            global_step=global_step,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            base_lr=run.learning_rate,
            require_step_diagnostic=epoch == 1,
        )
        global_step = int(training.pop("global_step"))
        if training.get("step_diagnostic") is not None:
            step_diagnostic = training.pop("step_diagnostic")
        else:
            training.pop("step_diagnostic", None)
        row = {"epoch": epoch, "timestamp": utc_timestamp()}
        row.update({"train_" + key: value for key, value in training.items()})
        rows.append(row)
        append_jsonl(output_dir / "metrics.jsonl", row)

    final_frozen_digest = _parameter_digest(model, trainable=False)
    final_trainable_digest = _parameter_digest(model, trainable=True)
    if initial_frozen_digest != final_frozen_digest:
        raise RuntimeError("frozen backbone invariant failed")
    if initial_trainable_digest == final_trainable_digest:
        raise RuntimeError("trainable parameters did not evolve")
    if not _all_parameters_finite(model):
        raise FloatingPointError("trained model contains non-finite parameters")
    stability = assess_training_curve_stability(
        rows,
        stage="pilot_final_train" if run.pilot else "final_train",
        max_accuracy_drop_points=FINAL_TRAIN_MAX_ACCURACY_DROP_POINTS,
        max_loss_increase_factor=FINAL_TRAIN_MAX_LOSS_INCREASE_FACTOR,
        minimum_collapse_loss=FINAL_TRAIN_MIN_COLLAPSE_LOSS,
    )
    if stability["status"] != "PASS":
        raise RuntimeError("training-only catastrophic-collapse gate failed")
    checkpoint_path = output_dir / "trainable_checkpoint.pt"
    _atomic_torch_save(
        checkpoint_path,
        {
            "configuration_hash": run.configuration_hash,
            "trainable_state": _trainable_state(model),
            "part2_scientific_mapping": run.scientific_mapping(),
        },
    )
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    atomic_write_csv(output_dir / "metrics.csv", rows, fields)
    result = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "dataset": run.dataset,
        "category": spec.category,
        "budget": run.budget,
        "method": run.method,
        "seed": run.seed,
        "pilot": run.pilot,
        "configuration_hash": run.configuration_hash,
        "subset_sha256": run.subset_sha256,
        "epochs": run.epochs,
        "epochs_complete": len(rows),
        "runtime_seconds": time.monotonic() - started,
        "trainable_peft_parameters": counts.peft_parameter_count,
        "head_parameters": counts.head_parameter_count,
        "total_trainable_parameters": counts.total_trainable_parameter_count,
        "initial_frozen_digest": initial_frozen_digest,
        "final_frozen_digest": final_frozen_digest,
        "initial_trainable_digest": initial_trainable_digest,
        "final_trainable_digest": final_trainable_digest,
        "model_parameters_finite": True,
        "training_stability": stability,
        "step_diagnostic": step_diagnostic,
        "final_train_loss": rows[-1]["train_loss"],
        "final_train_accuracy_percent": rows[-1]["train_accuracy_percent"],
        "gpu_type": torch.cuda.get_device_name(0),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "checkpoint": str(checkpoint_path),
    }
    atomic_write_json(output_dir / "training_result.json", result)
    atomic_write_json(
        output_dir / "exit_status.json",
        {"exit_code": 0, "status": "PASS", "timestamp": utc_timestamp()},
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(train(args.config), sort_keys=True))
        return 0
    except Exception as error:
        try:
            raw = json.loads(args.config.read_text(encoding="utf-8"))
            output_dir = Path(raw["output_dir"])
            atomic_write_json(
                output_dir / "exit_status.json",
                {
                    "exit_code": 1,
                    "status": "FAIL",
                    "timestamp": utc_timestamp(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
        except Exception:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())

