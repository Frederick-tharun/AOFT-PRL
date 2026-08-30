"""Canonical AdamW training loop for AOFT Part 1 tuning and final training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import traceback
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from model.vtab_methods import (
    build_vtab_model,
    parameter_counts,
    trainable_parameters,
)
from scripts.part1_config import (
    CHECKPOINT,
    CHECKPOINT_SHA256,
    MINIMUM_LEARNING_RATE,
    WARMUP_LEARNING_RATE,
    DATA_ROOT,
    EXPECTED_PEFT_PARAMETERS,
    TrainingRunConfig,
    get_dataset,
)
from scripts.part1_data import build_loader, build_tuning_loaders
from scripts.part1_evaluate import evaluate_loader
from scripts.part1_utils import (
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    config_hash,
    set_reproducible_seed,
    sha256_file,
    utc_timestamp,
)


def _parameter_digest(model, *, trainable: bool) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad != trainable:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _peft_digest(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or name.startswith("head."):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _trainable_state(model) -> Dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _atomic_torch_save(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    os.close(descriptor)
    try:
        torch.save(value, temporary)
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
def _optimizer_groups(model, learning_rate: float, weight_decay: float):
    decay_parameters = []
    no_decay_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "bias" in name or "norm" in name:
            no_decay_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)
    grouped = [
        {
            "params": decay_parameters,
            "lr": learning_rate,
            "weight_decay": weight_decay,
        },
        {
            "params": no_decay_parameters,
            "lr": learning_rate,
            "weight_decay": 0.0,
        },
    ]
    grouped_count = sum(parameter.numel() for group in grouped for parameter in group["params"])
    expected_count = sum(parameter.numel() for parameter in trainable_parameters(model))
    if grouped_count != expected_count:
        raise RuntimeError("AdamW parameter grouping omitted a trainable parameter")
    return grouped




def _learning_rate(
    base_lr: float,
    step: int,
    total_steps: int,
    warmup_steps: int,
    minimum_lr: float = MINIMUM_LEARNING_RATE,
    warmup_lr: float = WARMUP_LEARNING_RATE,
) -> float:
    if warmup_steps and step < warmup_steps:
        progress = float(step) / float(max(1, warmup_steps - 1))
        return warmup_lr + (base_lr - warmup_lr) * progress
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return minimum_lr + (base_lr - minimum_lr) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


def _train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device: torch.device,
    *,
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    require_step_diagnostic: bool,
) -> Dict[str, Any]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    diagnostic = None
    initial_head = None
    initial_peft_digest = None
    diagnostic_steps = 0
    amp_overflow_steps = 0
    if require_step_diagnostic:
        initial_head = model.head.weight.detach().clone()
        initial_peft_digest = _peft_digest(model)
    for images, labels in loader:
        learning_rate = _learning_rate(base_lr, global_step, total_steps, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=True):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        finite_gradients = True
        nonzero_gradient_parameters = 0
        for parameter in trainable_parameters(model):
            if parameter.grad is None:
                continue
            finite_gradients = finite_gradients and bool(torch.isfinite(parameter.grad).all().item())
            nonzero_gradient_parameters += int(bool(torch.count_nonzero(parameter.grad).item()))
        _assert_gradient_safety(
            finite_gradients=finite_gradients,
            nonzero_gradient_parameters=nonzero_gradient_parameters,
            require_initial=require_step_diagnostic and diagnostic is None,
        )
        scale_before_step = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        if not finite_gradients:
            amp_overflow_steps += 1
            if not float(scaler.get_scale()) < scale_before_step:
                raise FloatingPointError("AMP overflow did not reduce gradient scale")
            if any(
                not bool(torch.isfinite(parameter).all().item())
                for parameter in trainable_parameters(model)
            ):
                raise FloatingPointError("AMP overflow left non-finite parameters")
        if require_step_diagnostic:
            diagnostic_steps += 1
            head_changed = not torch.equal(initial_head, model.head.weight.detach())
            peft_changed = initial_peft_digest != _peft_digest(model)
            if diagnostic is None:
                diagnostic = {
                    "finite_forward": bool(torch.isfinite(logits).all().item()),
                    "finite_gradients": finite_gradients,
                    "first_step_nonzero_gradient_parameters": nonzero_gradient_parameters,
                    "head_changed_after_first_step": head_changed,
                    "peft_changed_after_first_step": peft_changed,
                    "head_changed": head_changed,
                    "peft_changed": peft_changed,
                    "steps_until_peft_change": 1 if peft_changed else None,
                }
            else:
                diagnostic["finite_forward"] = (
                    diagnostic["finite_forward"]
                    and bool(torch.isfinite(logits).all().item())
                )
                diagnostic["head_changed"] = (
                    diagnostic["head_changed"] or head_changed
                )
                diagnostic["peft_changed"] = (
                    diagnostic["peft_changed"] or peft_changed
                )
                if peft_changed and diagnostic["steps_until_peft_change"] is None:
                    diagnostic["steps_until_peft_change"] = diagnostic_steps
        batch_examples = int(labels.numel())
        total_loss += float(loss.item()) * batch_examples
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_examples += batch_examples
        global_step += 1
    if require_step_diagnostic and (
        diagnostic is None
        or not diagnostic["head_changed"]
        or not diagnostic["peft_changed"]
    ):
        raise RuntimeError("optimizer-step mutation diagnostic failed within epoch 1")
    return {
        "loss": total_loss / total_examples,
        "accuracy_percent": 100.0 * total_correct / total_examples,
        "num_examples": total_examples,
        "global_step": global_step,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "amp_overflow_steps": amp_overflow_steps,
        "step_diagnostic": diagnostic,
    }


def _assert_gradient_safety(
    *,
    finite_gradients: bool,
    nonzero_gradient_parameters: int,
    require_initial: bool,
) -> None:
    """Require finite, meaningful gradients on the initial diagnostic step."""
    if require_initial and not finite_gradients:
        raise FloatingPointError("non-finite initial trainable gradients")
    if require_initial and nonzero_gradient_parameters == 0:
        raise FloatingPointError("initial trainable gradient diagnostic failed")


def train(config_path: Path) -> Dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        raw_config = json.load(handle)
    run = TrainingRunConfig.from_mapping(raw_config)
    output_dir = Path(run.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scientific = run.scientific_mapping()
    run_hash = config_hash(scientific)
    atomic_write_json(output_dir / "run_config.json", dict(raw_config, configuration_hash=run_hash))
    set_reproducible_seed(run.seed)
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Part 1 training requires a Slurm GPU job")
    if sha256_file(CHECKPOINT) != CHECKPOINT_SHA256:
        raise RuntimeError("pretrained checkpoint checksum mismatch")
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
    if not bool(torch.count_nonzero(model.head.weight).item() == 0 and torch.count_nonzero(model.head.bias).item() == 0):
        raise RuntimeError("checkpoint load did not preserve zero head")
    initial_frozen_digest = _parameter_digest(model, trainable=False)
    initial_trainable_digest = _parameter_digest(model, trainable=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model.to(device)
    tune_stage = run.stage in ("tune", "pilot_tune")
    if tune_stage:
        train_loader, validation_loader = build_tuning_loaders(
            run.dataset,
            batch_size=run.batch_size,
            num_workers=run.num_workers,
            seed=run.seed,
            data_root=DATA_ROOT,
        )
    else:
        train_loader = build_loader(
            run.dataset,
            "final_train",
            batch_size=run.batch_size,
            num_workers=run.num_workers,
            seed=run.seed,
            data_root=DATA_ROOT,
        )
        validation_loader = None
    optimizer = torch.optim.AdamW(
        _optimizer_groups(model, run.learning_rate, run.weight_decay)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    steps_per_epoch = len(train_loader)
    total_steps = run.epochs * steps_per_epoch
    warmup_steps = run.warmup_epochs * steps_per_epoch
    global_step = 0
    best_accuracy = None
    best_epoch = None
    checkpoint_path = output_dir / "trainable_checkpoint.pt"
    rows: List[Dict[str, Any]] = []
    started = time.monotonic()
    step_diagnostic = None
    for epoch in range(1, run.epochs + 1):
        training = _train_epoch(
            model, train_loader, optimizer, scaler, device,
            global_step=global_step, total_steps=total_steps,
            warmup_steps=warmup_steps, base_lr=run.learning_rate,
            require_step_diagnostic=epoch == 1,
        )
        global_step = training.pop("global_step")
        if training.get("step_diagnostic") is not None:
            step_diagnostic = training.pop("step_diagnostic")
        else:
            training.pop("step_diagnostic", None)
        row = {"epoch": epoch, "timestamp": utc_timestamp()}
        row.update({"train_" + key: value for key, value in training.items()})
        if validation_loader is not None:
            validation = evaluate_loader(model, validation_loader, device)
            row.update({"validation_" + key: value for key, value in validation.items()})
            if best_accuracy is None or validation["accuracy_percent"] > best_accuracy:
                best_accuracy = validation["accuracy_percent"]
                best_epoch = epoch
                _atomic_torch_save(
                    checkpoint_path,
                    {
                        "configuration_hash": run_hash,
                        "trainable_state": _trainable_state(model),
                        "best_validation_accuracy": best_accuracy,
                        "best_epoch": best_epoch,
                    },
                )
        rows.append(row)
        append_jsonl(output_dir / "metrics.jsonl", row)
    if validation_loader is None:
        _atomic_torch_save(
            checkpoint_path,
            {
                "configuration_hash": run_hash,
                "trainable_state": _trainable_state(model),
                "best_validation_accuracy": raw_config.get("best_validation_accuracy"),
                "best_epoch": None,
            },
        )
    final_frozen_digest = _parameter_digest(model, trainable=False)
    final_trainable_digest = _parameter_digest(model, trainable=True)
    if initial_frozen_digest != final_frozen_digest:
        raise RuntimeError("frozen backbone invariant failed")
    if initial_trainable_digest == final_trainable_digest:
        raise RuntimeError("trainable parameters did not evolve")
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
        "method": run.method,
        "stage": run.stage,
        "configuration_hash": run_hash,
        "epochs": run.epochs,
        "best_validation_accuracy": best_accuracy,
        "best_epoch": best_epoch,
        "runtime_seconds": time.monotonic() - started,
        "trainable_peft_parameters": counts.peft_parameter_count,
        "head_parameters": counts.head_parameter_count,
        "total_trainable_parameters": counts.total_trainable_parameter_count,
        "initial_frozen_digest": initial_frozen_digest,
        "final_frozen_digest": final_frozen_digest,
        "initial_trainable_digest": initial_trainable_digest,
        "final_trainable_digest": final_trainable_digest,
        "step_diagnostic": step_diagnostic,
        "gpu_type": torch.cuda.get_device_name(0),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "checkpoint": str(checkpoint_path),
    }
    atomic_write_json(output_dir / "training_result.json", result)
    atomic_write_json(output_dir / "exit_status.json", {"exit_code": 0, "status": "PASS", "timestamp": utc_timestamp()})
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = train(args.config)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as error:
        try:
            with args.config.open("r", encoding="utf-8") as handle:
                output_dir = Path(json.load(handle)["output_dir"])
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
