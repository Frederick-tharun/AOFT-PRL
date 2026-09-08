"""Consistency-regularized AOFT training and guarded evaluation.

This module is isolated from the completed Part 2 artifacts. It reuses the
validated model, optimizer, subsets, and final-test loader while changing only
training views and the objective.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import traceback
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model.vtab_methods import build_vtab_model, parameter_counts, trainable_parameters
from scripts.part1_config import (
    CHECKPOINT,
    CHECKPOINT_SHA256,
    DATA_ROOT,
    EVALUATION_BATCH_SIZE,
    EXPECTED_PEFT_PARAMETERS,
    FINAL_TRAIN_MAX_ACCURACY_DROP_POINTS,
    FINAL_TRAIN_MAX_LOSS_INCREASE_FACTOR,
    FINAL_TRAIN_MIN_COLLAPSE_LOSS,
    IMAGE_SIZE,
    get_dataset,
)
from scripts.part1_data import _seed_worker, build_loader
from scripts.part1_evaluate import evaluate_loader
from scripts.part1_train import (
    _optimizer_groups,
    _parameter_digest,
    _peft_digest,
    _trainable_state,
    _learning_rate,
)
from scripts.part1_utils import (
    append_jsonl,
    assess_training_curve_stability,
    atomic_write_csv,
    atomic_write_json,
    canonical_json,
    config_hash,
    set_reproducible_seed,
    sha256_file,
    utc_timestamp,
)
from scripts.part2_data import read_subset, subset_manifest_record


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_PART2_COMMIT = "2263048d99a912108088830f1f6f0c423827ad3a"
RESULTS_ROOT = REPO_ROOT / "results" / "part2_improvement"
TUNING_ROOT = RESULTS_ROOT / "tuning"
RUNS_ROOT = RESULTS_ROOT / "runs"
PILOT_ROOT = RESULTS_ROOT / "pilot"
FINAL_ROOT = RESULTS_ROOT / "final"
PLANS_ROOT = RESULTS_ROOT / "plans"
TEST_ACCESS_LOG = RESULTS_ROOT / "test_access_log.jsonl"
TEST_CLAIMS_ROOT = RESULTS_ROOT / "test_claims"
SELECTED_LAMBDA_PATH = RESULTS_ROOT / "selected_lambda.json"
FROZEN_HP_PATH = REPO_ROOT / "results" / "part2" / "frozen_part1_hyperparameters.json"
PART2_MANIFEST_PATH = REPO_ROOT / "results" / "part2" / "subset_manifest.json"

DATASETS = ("dtd", "eurosat", "clevr_count")
BUDGETS = (100, 50)
AOFT_METHODS = ("lora_aoft", "adapter_aoft_star")
SEEDS = (42, 43, 44)
LAMBDA_CANDIDATES = (0.1, 0.5, 1.0)
BOOTSTRAP_SEED = 20260901
BOOTSTRAP_REPLICATES = 10000

AUGMENTATION_SPEC = {
    "random_horizontal_flip_probability": 0.5,
    "color_jitter": {
        "brightness": 0.10,
        "contrast": 0.10,
        "saturation": 0.10,
        "hue": 0.0,
    },
    "post_augmentation": [
        {"resize": [IMAGE_SIZE, IMAGE_SIZE], "interpolation": "bicubic"},
        {"to_tensor": True},
        {"normalize_mean": [0.5, 0.5, 0.5], "normalize_std": [0.5, 0.5, 0.5]},
    ],
    "views": 2,
}
AUGMENTATION_FINGERPRINT = hashlib.sha256(
    canonical_json(AUGMENTATION_SPEC).encode("utf-8")
).hexdigest()


@dataclass(frozen=True)
class ImprovementRunConfig:
    stage: str
    dataset: str
    budget: int
    method: str
    condition: str
    seed: int
    lambda_consistency: float
    subset_sha256: str
    validation_subset_sha256: str
    augmentation_fingerprint: str
    frozen_hp_sha256: str
    checkpoint_sha256: str
    output_dir: str
    epochs: int = 100
    warmup_epochs: int = 10
    learning_rate: float = 0.003
    weight_decay: float = 0.0005
    drop_path: float = 0.0
    batch_size: int = 32
    num_workers: int = 6
    pilot: bool = False

    def validate(self) -> None:
        if self.stage not in {"tuning", "pilot", "final"}:
            raise ValueError(f"invalid improvement stage: {self.stage}")
        if self.dataset not in DATASETS or self.budget not in BUDGETS:
            raise ValueError("configuration outside frozen improvement matrix")
        if self.method not in AOFT_METHODS:
            raise ValueError("only canonical AOFT methods are allowed")
        if self.condition not in {"candidate", "augmentation_only", "cr_aoft"}:
            raise ValueError("invalid consistency condition")
        if self.seed not in SEEDS:
            raise ValueError("invalid training seed")
        if self.lambda_consistency < 0 or not math.isfinite(self.lambda_consistency):
            raise ValueError("lambda must be finite and nonnegative")
        if self.stage == "tuning" and (
            self.budget != 50
            or self.seed != 42
            or self.lambda_consistency not in LAMBDA_CANDIDATES
            or self.condition != "candidate"
        ):
            raise ValueError("tuning configuration violates frozen selection protocol")
        if self.stage == "pilot" and (
            self.dataset != "dtd"
            or self.budget != 50
            or self.method != "lora_aoft"
            or self.seed != 42
            or self.lambda_consistency != 0.5
        ):
            raise ValueError("pilot configuration violates frozen protocol")
        if self.stage == "final":
            expected = "augmentation_only" if self.lambda_consistency == 0 else "cr_aoft"
            if self.condition != expected:
                raise ValueError("final condition and lambda disagree")
            if self.epochs != 100 or self.warmup_epochs != 10:
                raise ValueError("final runs require the frozen 100/10 schedule")
        if self.augmentation_fingerprint != AUGMENTATION_FINGERPRINT:
            raise ValueError("augmentation fingerprint mismatch")
        if self.checkpoint_sha256 != CHECKPOINT_SHA256:
            raise ValueError("checkpoint fingerprint mismatch")
        for value, label in (
            (self.subset_sha256, "subset"),
            (self.frozen_hp_sha256, "frozen HP"),
            (self.checkpoint_sha256, "checkpoint"),
        ):
            if len(value) != 64:
                raise ValueError(f"invalid {label} fingerprint")
        if self.stage == "tuning" and len(self.validation_subset_sha256) != 64:
            raise ValueError("tuning requires a validation-subset fingerprint")

    def scientific_mapping(self) -> Dict[str, Any]:
        return {
            "study": "CR-AOFT low-data improvement",
            "base_part2_commit": BASE_PART2_COMMIT,
            "stage": self.stage,
            "dataset": self.dataset,
            "budget": self.budget,
            "method": self.method,
            "condition": self.condition,
            "seed": self.seed,
            "lambda_consistency": self.lambda_consistency,
            "temperature": 1.0,
            "subset_sha256": self.subset_sha256,
            "validation_subset_sha256": self.validation_subset_sha256,
            "augmentation_fingerprint": self.augmentation_fingerprint,
            "frozen_hp_sha256": self.frozen_hp_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "epochs": self.epochs,
            "warmup_epochs": self.warmup_epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "drop_path": self.drop_path,
            "batch_size": self.batch_size,
            "optimizer": "AdamW",
            "scheduler": "cosine_with_linear_warmup",
            "two_view_objective": "0.5*(CE(z1,y)+CE(z2,y))+lambda*JS(p1,p2)",
        }

    @property
    def configuration_hash(self) -> str:
        return config_hash(self.scientific_mapping())

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "ImprovementRunConfig":
        names = {field.name for field in fields(cls)}
        values = {key: mapping[key] for key in names}
        for key in ("budget", "seed", "epochs", "warmup_epochs", "batch_size", "num_workers"):
            values[key] = int(values[key])
        for key in ("lambda_consistency", "learning_rate", "weight_decay", "drop_path"):
            values[key] = float(values[key])
        if isinstance(values["pilot"], str):
            values["pilot"] = values["pilot"].lower() == "true"
        run = cls(**values)
        run.validate()
        supplied = mapping.get("configuration_hash")
        if supplied is not None and supplied != run.configuration_hash:
            raise RuntimeError("improvement configuration hash mismatch")
        return run


class TwoViewSubsetDataset(Dataset):
    def __init__(
        self,
        dataset: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        data_root: Path = DATA_ROOT,
        two_view: bool = True,
    ) -> None:
        self.dataset = dataset
        self.rows = [dict(row) for row in rows]
        self.root = (Path(data_root) / dataset).resolve()
        self.two_view = two_view
        self.weak_transform = weak_augmentation_transform()
        self.eval_transform = canonical_transform()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.root / str(row["path"])) as handle:
            image = handle.convert("RGB")
        label = int(row["label"])
        if self.two_view:
            return (self.weak_transform(image), self.weak_transform(image)), label
        return self.eval_transform(image), label


def weak_augmentation_transform():
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.10,
                contrast=0.10,
                saturation=0.10,
                hue=0.0,
            ),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),
        ]
    )


def canonical_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),
        ]
    )


def tuning_rows(dataset: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    small = read_subset(dataset, 50)
    large = read_subset(dataset, 100)
    small_ids = {row["source_id"] for row in small}
    validation = [row for row in large if row["source_id"] not in small_ids]
    if len(small) != 50 or len(validation) != 50:
        raise RuntimeError("invalid S50 / S100-S50 tuning split")
    validation_ids = {row["source_id"] for row in validation}
    if small_ids & validation_ids:
        raise RuntimeError("tuning train/validation overlap")
    if small_ids | validation_ids != {row["source_id"] for row in large}:
        raise RuntimeError("tuning train/validation union differs from S100")
    return small, validation


def rows_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    values = sorted(
        (str(row["source_id"]), str(row["path"]), int(row["label"]))
        for row in rows
    )
    return hashlib.sha256(canonical_json(values).encode("utf-8")).hexdigest()


def _loader(
    dataset: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    training: bool,
) -> DataLoader:
    data = TwoViewSubsetDataset(dataset, rows, two_view=training)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        data,
        batch_size=batch_size if training else EVALUATION_BATCH_SIZE,
        shuffle=training,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def build_improvement_loaders(run: ImprovementRunConfig) -> Tuple[DataLoader, DataLoader | None]:
    manifest = subset_manifest_record(run.dataset, run.budget)
    if manifest["sha256"] != run.subset_sha256:
        raise RuntimeError("frozen Part 2 subset fingerprint changed")
    if run.stage == "tuning":
        train_rows, validation_rows = tuning_rows(run.dataset)
        if rows_fingerprint(validation_rows) != run.validation_subset_sha256:
            raise RuntimeError("validation subset fingerprint changed")
        return (
            _loader(
                run.dataset,
                train_rows,
                batch_size=run.batch_size,
                num_workers=run.num_workers,
                seed=run.seed,
                training=True,
            ),
            _loader(
                run.dataset,
                validation_rows,
                batch_size=run.batch_size,
                num_workers=run.num_workers,
                seed=run.seed,
                training=False,
            ),
        )
    rows = read_subset(run.dataset, run.budget)
    return (
        _loader(
            run.dataset,
            rows,
            batch_size=run.batch_size,
            num_workers=run.num_workers,
            seed=run.seed,
            training=True,
        ),
        None,
    )


def symmetric_js_loss(logits_1: torch.Tensor, logits_2: torch.Tensor) -> torch.Tensor:
    probabilities_1 = torch.softmax(logits_1.float(), dim=-1)
    probabilities_2 = torch.softmax(logits_2.float(), dim=-1)
    epsilon = torch.finfo(probabilities_1.dtype).eps
    probabilities_1 = probabilities_1.clamp_min(epsilon)
    probabilities_2 = probabilities_2.clamp_min(epsilon)
    probabilities_1 = probabilities_1 / probabilities_1.sum(dim=-1, keepdim=True)
    probabilities_2 = probabilities_2 / probabilities_2.sum(dim=-1, keepdim=True)
    midpoint = 0.5 * (probabilities_1 + probabilities_2)
    first = torch.sum(
        probabilities_1 * (torch.log(probabilities_1) - torch.log(midpoint)),
        dim=-1,
    )
    second = torch.sum(
        probabilities_2 * (torch.log(probabilities_2) - torch.log(midpoint)),
        dim=-1,
    )
    return 0.5 * (first + second).mean()


def consistency_objective(
    logits_1: torch.Tensor,
    logits_2: torch.Tensor,
    labels: torch.Tensor,
    lambda_consistency: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ce_loss = 0.5 * (
        F.cross_entropy(logits_1, labels)
        + F.cross_entropy(logits_2, labels)
    )
    js_loss = symmetric_js_loss(logits_1, logits_2)
    total_loss = ce_loss + float(lambda_consistency) * js_loss
    return total_loss, ce_loss, js_loss


def _all_parameters_finite(model) -> bool:
    return all(bool(torch.isfinite(parameter).all().item()) for parameter in model.parameters())


def _complete_amp_step(scaler, optimizer, gradients):
    """Complete an unscaled AMP step, allowing GradScaler to recover overflows."""
    if not gradients:
        raise FloatingPointError("no trainable gradients")
    finite_gradients = all(
        bool(torch.isfinite(gradient).all().item()) for gradient in gradients
    )
    nonzero_gradients = sum(
        bool(torch.count_nonzero(gradient).item()) for gradient in gradients
    )
    if finite_gradients and nonzero_gradients == 0:
        raise FloatingPointError("zero trainable gradients")

    scale_before = float(scaler.get_scale())
    # GradScaler must observe its recorded found_inf state: step() skips the
    # optimizer update on overflow and update() lowers the scale for recovery.
    scaler.step(optimizer)
    scaler.update()
    overflow = float(scaler.get_scale()) < scale_before
    if not finite_gradients and not overflow:
        raise FloatingPointError("non-finite gradients were not handled by GradScaler")
    return finite_gradients, nonzero_gradients, overflow


def _atomic_torch_save(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    os.close(descriptor)
    try:
        torch.save(dict(value), temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _train_epoch_consistency(
    model,
    loader: DataLoader,
    optimizer,
    scaler,
    device: torch.device,
    *,
    lambda_consistency: float,
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    require_step_diagnostic: bool,
) -> Dict[str, Any]:
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_js = 0.0
    total_correct = 0
    total_predictions = 0
    amp_overflow_steps = 0
    initial_head = model.head.weight.detach().clone() if require_step_diagnostic else None
    initial_peft = _peft_digest(model) if require_step_diagnostic else None
    diagnostic = None
    for views, labels in loader:
        view_1, view_2 = views
        learning_rate = _learning_rate(base_lr, global_step, total_steps, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        view_1 = view_1.to(device, non_blocking=True)
        view_2 = view_2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=True):
            combined = model(torch.cat((view_1, view_2), dim=0))
            logits_1, logits_2 = combined.chunk(2, dim=0)
            loss, ce_loss, js_loss = consistency_objective(
                logits_1,
                logits_2,
                labels,
                lambda_consistency,
            )
        if not all(
            bool(torch.isfinite(value).item())
            for value in (loss, ce_loss, js_loss)
        ):
            raise FloatingPointError("non-finite consistency training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradients = [
            parameter.grad
            for parameter in trainable_parameters(model)
            if parameter.grad is not None
        ]
        finite_gradients, nonzero_gradients, overflow = _complete_amp_step(
            scaler,
            optimizer,
            gradients,
        )
        if overflow:
            amp_overflow_steps += 1
        if require_step_diagnostic and diagnostic is None:
            diagnostic = {
                "finite_forward": bool(torch.isfinite(combined).all().item()),
                "finite_gradients": finite_gradients,
                "nonzero_gradient_parameters": nonzero_gradients,
                "head_changed": not torch.equal(initial_head, model.head.weight.detach()),
                "peft_changed": initial_peft != _peft_digest(model),
                "two_view_batch": True,
                "amp_enabled": True,
            }
        examples = int(labels.numel())
        total_loss += float(loss.item()) * examples
        total_ce += float(ce_loss.item()) * examples
        total_js += float(js_loss.item()) * examples
        total_correct += int((logits_1.argmax(1) == labels).sum().item())
        total_correct += int((logits_2.argmax(1) == labels).sum().item())
        total_predictions += 2 * examples
        global_step += 1
    if total_predictions == 0:
        raise RuntimeError("empty improvement training loader")
    return {
        "loss": total_loss / (total_predictions / 2),
        "ce_loss": total_ce / (total_predictions / 2),
        "consistency_loss": total_js / (total_predictions / 2),
        "accuracy_percent": 100.0 * total_correct / total_predictions,
        "num_examples": int(total_predictions / 2),
        "learning_rate": optimizer.param_groups[0]["lr"],
        "amp_overflow_steps": amp_overflow_steps,
        "global_step": global_step,
        "step_diagnostic": diagnostic,
    }


def train(config_path: Path) -> Dict[str, Any]:
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    run = ImprovementRunConfig.from_mapping(raw)
    output_dir = Path(run.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "training_result.json"
    if result_path.is_file():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") == "PASS" and existing.get("configuration_hash") == run.configuration_hash:
            return existing
        raise RuntimeError("run directory contains a mismatched training result")
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CR-AOFT training requires a Slurm GPU job")
    if sha256_file(CHECKPOINT) != CHECKPOINT_SHA256:
        raise RuntimeError("pretrained checkpoint checksum mismatch")
    if sha256_file(FROZEN_HP_PATH) != run.frozen_hp_sha256:
        raise RuntimeError("frozen Part 2 hyperparameters changed")

    atomic_write_json(output_dir / "run_config.json", dict(raw, configuration_hash=run.configuration_hash))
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
    expected = EXPECTED_PEFT_PARAMETERS[run.method]
    if counts.peft_parameter_count != expected:
        raise RuntimeError("CR-AOFT changed PEFT parameter count")
    initial_frozen_digest = _parameter_digest(model, trainable=False)
    initial_trainable_digest = _parameter_digest(model, trainable=True)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model.to(device)
    train_loader, validation_loader = build_improvement_loaders(run)
    optimizer = torch.optim.AdamW(_optimizer_groups(model, run.learning_rate, run.weight_decay))
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    steps_per_epoch = len(train_loader)
    total_steps = run.epochs * steps_per_epoch
    warmup_steps = run.warmup_epochs * steps_per_epoch
    rows: List[Dict[str, Any]] = []
    global_step = 0
    step_diagnostic = None
    started = time.monotonic()
    for epoch in range(1, run.epochs + 1):
        metrics = _train_epoch_consistency(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            lambda_consistency=run.lambda_consistency,
            global_step=global_step,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            base_lr=run.learning_rate,
            require_step_diagnostic=epoch == 1,
        )
        global_step = int(metrics.pop("global_step"))
        diagnostic = metrics.pop("step_diagnostic")
        if diagnostic is not None:
            step_diagnostic = diagnostic
        row = {"epoch": epoch, "timestamp": utc_timestamp()}
        row.update({"train_" + key: value for key, value in metrics.items()})
        rows.append(row)
        append_jsonl(output_dir / "metrics.jsonl", row)

    validation = None
    if validation_loader is not None:
        validation = evaluate_loader(model, validation_loader, device)
        if not all(math.isfinite(float(validation[key])) for key in ("loss", "accuracy_percent")):
            raise FloatingPointError("non-finite validation metrics")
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
        raise RuntimeError("training-only stability gate failed")

    checkpoint_path = output_dir / "trainable_checkpoint.pt"
    _atomic_torch_save(
        checkpoint_path,
        {
            "configuration_hash": run.configuration_hash,
            "trainable_state": _trainable_state(model),
            "scientific_mapping": run.scientific_mapping(),
        },
    )
    atomic_write_csv(output_dir / "metrics.csv", rows, list(rows[0]))
    result = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "stage": run.stage,
        "dataset": run.dataset,
        "category": spec.category,
        "budget": run.budget,
        "method": run.method,
        "condition": run.condition,
        "seed": run.seed,
        "lambda_consistency": run.lambda_consistency,
        "configuration_hash": run.configuration_hash,
        "augmentation_fingerprint": run.augmentation_fingerprint,
        "subset_sha256": run.subset_sha256,
        "validation_subset_sha256": run.validation_subset_sha256,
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
        "final_train_ce_loss": rows[-1]["train_ce_loss"],
        "final_train_consistency_loss": rows[-1]["train_consistency_loss"],
        "final_train_accuracy_percent": rows[-1]["train_accuracy_percent"],
        "validation_accuracy_percent": None if validation is None else validation["accuracy_percent"],
        "validation_loss": None if validation is None else validation["loss"],
        "validation_examples": None if validation is None else validation["num_examples"],
        "gpu_type": torch.cuda.get_device_name(0),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "checkpoint": str(checkpoint_path),
        "no_test_access": run.stage != "final",
    }
    atomic_write_json(result_path, result)
    atomic_write_json(output_dir / "exit_status.json", {"status": "PASS", "exit_code": 0, "timestamp": utc_timestamp()})
    return result


def _load_trainable_checkpoint(model, path: Path, configuration_hash: str) -> None:
    bundle = torch.load(str(path), map_location="cpu", weights_only=True)
    if bundle.get("configuration_hash") != configuration_hash:
        raise RuntimeError("checkpoint/configuration hash mismatch")
    state = bundle.get("trainable_state")
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint has no trainable state")
    named = dict(model.named_parameters())
    expected = {name for name, parameter in named.items() if parameter.requires_grad}
    if set(state) != expected:
        raise RuntimeError("checkpoint trainable-state key mismatch")
    for name, tensor in state.items():
        named[name].data.copy_(tensor)


def _exclusive_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def validate_test_preconditions(run: ImprovementRunConfig, output_dir: Path) -> Mapping[str, Any]:
    if run.stage != "final" or run.pilot:
        raise RuntimeError("only prespecified final runs may access test")
    training = json.loads((output_dir / "training_result.json").read_text(encoding="utf-8"))
    checks = {
        "training_status": training.get("status") == "PASS",
        "configuration_hash": training.get("configuration_hash") == run.configuration_hash,
        "epochs_complete": training.get("epochs_complete") == 100,
        "finite_model": training.get("model_parameters_finite") is True,
        "frozen_backbone": training.get("initial_frozen_digest") == training.get("final_frozen_digest"),
        "expected_peft_count": training.get("trainable_peft_parameters") == EXPECTED_PEFT_PARAMETERS[run.method],
        "stability": training.get("training_stability", {}).get("status") == "PASS",
        "finite_metrics": all(
            math.isfinite(float(training.get(key)))
            for key in ("final_train_loss", "final_train_ce_loss", "final_train_consistency_loss")
        ),
    }
    failed = [key for key, value in checks.items() if not value]
    if failed:
        raise RuntimeError("test precondition failure: " + ", ".join(failed))
    return training


def final_evaluation(config_path: Path, checkpoint_path: Path) -> Dict[str, Any]:
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    run = ImprovementRunConfig.from_mapping(raw)
    output_dir = Path(run.output_dir)
    result_path = output_dir / "final_result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") == "PASS" and result.get("configuration_hash") == run.configuration_hash:
            return result
        raise RuntimeError("mismatched existing final result")
    training = validate_test_preconditions(run, output_dir)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CR-AOFT test evaluation requires a Slurm GPU job")

    spec = get_dataset(run.dataset)
    model = build_vtab_model(
        run.method,
        num_classes=spec.num_classes,
        checkpoint=CHECKPOINT,
        drop_path=run.drop_path,
        zero_head=True,
    )
    _load_trainable_checkpoint(model, checkpoint_path, run.configuration_hash)
    counts = parameter_counts(model)
    if counts.peft_parameter_count != EXPECTED_PEFT_PARAMETERS[run.method]:
        raise RuntimeError("PEFT parameter count changed before test")

    claim = {
        "status": "STARTED",
        "reason": "CR_AOFT_FINAL_EVALUATION",
        "dataset": run.dataset,
        "budget": run.budget,
        "method": run.method,
        "condition": run.condition,
        "seed": run.seed,
        "lambda_consistency": run.lambda_consistency,
        "configuration_hash": run.configuration_hash,
        "timestamp": utc_timestamp(),
    }
    global_claim = TEST_CLAIMS_ROOT / f"{run.configuration_hash}.json"
    local_claim = output_dir / "test_evaluation.json"
    _exclusive_json(global_claim, claim)
    _exclusive_json(local_claim, claim)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model.to(device)
    started = time.monotonic()
    loader = build_loader(
        run.dataset,
        "final_evaluation",
        batch_size=EVALUATION_BATCH_SIZE,
        num_workers=run.num_workers,
        seed=run.seed,
        data_root=DATA_ROOT,
        final_config_hash=run.configuration_hash,
        final_method=f"{run.method}:{run.condition}",
        test_access_log=TEST_ACCESS_LOG,
    )
    metrics = evaluate_loader(model, loader, device)
    result = {
        "status": "PASS",
        "reason": "CR_AOFT_FINAL_EVALUATION",
        "timestamp": utc_timestamp(),
        "dataset": run.dataset,
        "category": spec.category,
        "budget": run.budget,
        "method": run.method,
        "condition": run.condition,
        "seed": run.seed,
        "lambda_consistency": run.lambda_consistency,
        "configuration_hash": run.configuration_hash,
        "augmentation_fingerprint": run.augmentation_fingerprint,
        "subset_sha256": run.subset_sha256,
        "checkpoint_sha256": run.checkpoint_sha256,
        "training_checkpoint_sha256": sha256_file(checkpoint_path),
        "final_test_accuracy": metrics["accuracy_percent"],
        "test_loss": metrics["loss"],
        "test_examples": metrics["num_examples"],
        "evaluation_runtime_seconds": time.monotonic() - started,
        "training_runtime_seconds": training["runtime_seconds"],
        "trainable_peft_parameters": counts.peft_parameter_count,
        "head_parameters": counts.head_parameter_count,
        "total_trainable_parameters": counts.total_trainable_parameter_count,
        "final_train_loss": training["final_train_loss"],
        "final_train_ce_loss": training["final_train_ce_loss"],
        "final_train_consistency_loss": training["final_train_consistency_loss"],
        "final_train_accuracy_percent": training["final_train_accuracy_percent"],
        "gpu_type": torch.cuda.get_device_name(0),
        "peak_gpu_memory_bytes": max(
            int(training["peak_gpu_memory_bytes"]),
            int(torch.cuda.max_memory_allocated()),
        ),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_write_json(result_path, result)
    atomic_write_json(global_claim, result)
    atomic_write_json(local_claim, result)
    append_jsonl(
        TEST_ACCESS_LOG,
        {
            "event": "evaluation_complete",
            "dataset": run.dataset,
            "budget": run.budget,
            "method": run.method,
            "condition": run.condition,
            "seed": run.seed,
            "lambda_consistency": run.lambda_consistency,
            "final_configuration_hash": run.configuration_hash,
            "timestamp": utc_timestamp(),
        },
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    try:
        result = (
            final_evaluation(args.config, args.checkpoint)
            if args.evaluate
            else train(args.config)
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        try:
            raw = json.loads(args.config.read_text(encoding="utf-8"))
            output_dir = Path(raw["output_dir"])
            atomic_write_json(
                output_dir / "exit_status.json",
                {
                    "status": "FAIL",
                    "exit_code": 1,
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
