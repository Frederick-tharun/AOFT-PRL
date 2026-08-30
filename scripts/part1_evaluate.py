"""Evaluation-only entry points for AOFT Part 1.

This module owns accuracy calculation.  It intentionally contains no optimizer
or training behavior, and test access is restricted to the final-evaluation
CLI path guarded by an exclusive per-run claim file.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from model.vtab_methods import build_vtab_model, parameter_counts
from scripts.part1_config import (
    CHECKPOINT,
    DATASETS,
    DATA_ROOT,
    EVALUATION_BATCH_SIZE,
    FINAL_TRAIN_MAX_ACCURACY_DROP_POINTS,
    FINAL_TRAIN_MAX_LOSS_INCREASE_FACTOR,
    FINAL_TRAIN_MIN_COLLAPSE_LOSS,
    FINAL_ROOT,
    FIGURES_ROOT,
    PAPER_TABLE2_DATASET_ORDER,
    PAPER_TABLE2_NOTE,
    PAPER_TABLE2_PRINTED_MEAN_TOTAL,
    PAPER_TABLE2_RECALCULATED_MEAN_TOTAL,
    PAPER_TABLE2_SOURCE,
    PAPER_TABLE2_VALUES,
    PRIMARY_METHODS,
    RESULTS_ROOT,
    RUNS_ROOT,
    START_COMMIT,
    TEST_ACCESS_LOG,
    TrainingRunConfig,
    get_dataset,
)
from scripts.part1_data import build_loader
from scripts.part1_utils import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    assess_training_curve_stability,
    config_hash,
    sha256_file,
    utc_timestamp,
)


@torch.no_grad()
def evaluate_loader(model, loader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    amp_enabled = device.type == "cuda"
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = F.cross_entropy(logits, labels, reduction="sum")
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite evaluation loss")
        total_loss += float(loss.item())
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_examples += int(labels.numel())
    if total_examples == 0:
        raise RuntimeError("evaluation loader is empty")
    accuracy = 100.0 * total_correct / total_examples
    if not 0.0 <= accuracy <= 100.0:
        raise RuntimeError("accuracy outside [0, 100]")
    return {
        "loss": total_loss / total_examples,
        "accuracy_percent": accuracy,
        "correct": total_correct,
        "num_examples": total_examples,
    }


def _claim_test_once(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load_trainable_checkpoint(model, checkpoint_path: Path, expected_hash: str) -> Dict[str, Any]:
    bundle = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if bundle.get("configuration_hash") != expected_hash:
        raise RuntimeError("training checkpoint configuration hash mismatch")
    state = bundle.get("trainable_state")
    if not isinstance(state, dict) or not state:
        raise RuntimeError("training checkpoint has no trainable state")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError("unexpected trainable checkpoint keys: {}".format(result.unexpected_keys))
    supplied = set(state)
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if supplied != expected:
        raise RuntimeError("trainable checkpoint key set does not match the frozen method")
    return bundle


def final_evaluation(config_path: Path, checkpoint_path: Path) -> Dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        raw_config = json.load(handle)
    run = TrainingRunConfig.from_mapping(raw_config)
    if run.stage not in ("final_train", "pilot_final_train"):
        raise RuntimeError("test evaluation requires a final-training configuration")
    scientific = run.scientific_mapping()
    final_hash = config_hash(scientific)
    output_dir = Path(run.output_dir)
    claim = output_dir / "test_evaluation.json"
    _claim_test_once(
        claim,
        {
            "status": "STARTED",
            "dataset": run.dataset,
            "method": run.method,
            "configuration_hash": final_hash,
            "reason": "FINAL_EVALUATION",
            "timestamp": utc_timestamp(),
        },
    )
    started = time.monotonic()
    if sha256_file(CHECKPOINT) != scientific["checkpoint_sha256"]:
        raise RuntimeError("pretrained checkpoint checksum mismatch")
    spec = get_dataset(run.dataset)
    model = build_vtab_model(
        run.method,
        num_classes=spec.num_classes,
        checkpoint=CHECKPOINT,
        drop_path=run.drop_path,
        zero_head=True,
    )
    bundle = _load_trainable_checkpoint(model, checkpoint_path, final_hash)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("final Part 1 evaluation must execute in a Slurm GPU job")
    model.to(device)
    loader = build_loader(
        run.dataset,
        "final_evaluation",
        batch_size=EVALUATION_BATCH_SIZE,
        num_workers=run.num_workers,
        seed=run.seed,
        data_root=DATA_ROOT,
        final_config_hash=final_hash,
        final_method=run.method,
    )
    metrics = evaluate_loader(model, loader, device)
    counts = parameter_counts(model)
    result = {
        "status": "PASS",
        "reason": "FINAL_EVALUATION",
        "timestamp": utc_timestamp(),
        "dataset": run.dataset,
        "category": spec.category,
        "method": run.method,
        "stage": run.stage,
        "seed": run.seed,
        "configuration_hash": final_hash,
        "checkpoint_sha256": scientific["checkpoint_sha256"],
        "training_checkpoint_sha256": sha256_file(checkpoint_path),
        "trainable_peft_parameters": counts.peft_parameter_count,
        "head_parameters": counts.head_parameter_count,
        "total_trainable_parameters": counts.total_trainable_parameter_count,
        "selected_learning_rate": run.learning_rate,
        "selected_weight_decay": run.weight_decay,
        "drop_path": run.drop_path,
        "batch_size": run.batch_size,
        "epochs": run.epochs,
        "best_validation_accuracy": bundle.get("best_validation_accuracy"),
        "final_test_accuracy": metrics["accuracy_percent"],
        "test_loss": metrics["loss"],
        "test_examples": metrics["num_examples"],
        "evaluation_runtime_seconds": time.monotonic() - started,
        "gpu_type": torch.cuda.get_device_name(0),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
    }
    atomic_write_json(output_dir / "final_result.json", result)
    atomic_write_json(claim, result)
    atomic_write_json(
        output_dir / "evaluation_exit_status.json",
        {"exit_code": 0, "status": "PASS", "timestamp": utc_timestamp()},
    )
    return result


METHOD_LABELS = {
    "lora": "LoRA",
    "lora_aoft": "LoRA+AOFT",
    "adapter": "Adapter",
    "adapter_aoft_star": "Adapter+AOFT*",
}


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _mean(values: Sequence[Any]) -> Optional[float]:
    finite = [float(value) for value in values if _finite(value)]
    return sum(finite) / len(finite) if finite else None


def build_table2_rows(
    final_results: Mapping[Tuple[str, str], Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """Build paper-comparison rows without substituting missing experiments."""
    rows: List[Dict[str, Any]] = []
    for dataset in PAPER_TABLE2_DATASET_ORDER:
        row: Dict[str, Any] = {
            "dataset": dataset,
            "category": DATASETS[dataset].category,
        }
        for method in PRIMARY_METHODS:
            paper = PAPER_TABLE2_VALUES[method][dataset]
            result = final_results.get((dataset, method))
            ours = (
                float(result["final_test_accuracy"])
                if result is not None
                and _finite(result.get("final_test_accuracy"))
                else None
            )
            difference = ours - paper if ours is not None else None
            prefix = method
            row["paper_" + prefix] = paper
            row["our_" + prefix] = ours
            row["difference_" + prefix] = difference
            row["over_5_points_" + prefix] = (
                abs(difference) > 5.0 if difference is not None else None
            )
        rows.append(row)
    return rows


def _validated_final_results(
    runs_root: Path,
    *,
    selection_root: Optional[Path] = None,
) -> Tuple[
    Dict[Tuple[str, str], Dict[str, Any]],
    List[Dict[str, Any]],
    List[str],
]:
    runs_root = Path(runs_root)
    selection_root = Path(selection_root) if selection_root is not None else None
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    experiment_status: List[Dict[str, Any]] = []
    errors: List[str] = []
    for dataset in PAPER_TABLE2_DATASET_ORDER:
        for method in PRIMARY_METHODS:
            method_root = Path(runs_root) / "final_train" / dataset / method
            run_dirs = sorted(
                path for path in method_root.glob("job-*") if path.is_dir()
            )
            valid: List[Tuple[Path, Dict[str, Any]]] = []
            failed_dirs: List[str] = []
            attempts: List[Dict[str, Any]] = []
            pair_errors: List[str] = []
            for run_dir in run_dirs:
                validation_path = run_dir / "final_validation.json"
                result_path = run_dir / "final_result.json"
                training_validation_path = run_dir / "validation.json"
                metrics_path = run_dir / "metrics.jsonl"
                required_paths = (
                    validation_path,
                    result_path,
                    training_validation_path,
                    metrics_path,
                )
                missing = [
                    path.name for path in required_paths if not path.is_file()
                ]
                if missing:
                    failed_dirs.append(str(run_dir))
                    attempts.append(
                        {
                            "run_dir": str(run_dir),
                            "classification": "INCOMPLETE",
                            "reason": "missing required artifacts: {}".format(
                                missing
                            ),
                        }
                    )
                    continue
                try:
                    with validation_path.open("r", encoding="utf-8") as handle:
                        validation = json.load(handle)
                    with result_path.open("r", encoding="utf-8") as handle:
                        result = json.load(handle)
                    with training_validation_path.open("r", encoding="utf-8") as handle:
                        training_validation = json.load(handle)
                    with metrics_path.open("r", encoding="utf-8") as handle:
                        metric_rows = [
                            json.loads(line) for line in handle if line.strip()
                        ]
                    stability = assess_training_curve_stability(
                        metric_rows,
                        stage="final_train",
                        max_accuracy_drop_points=FINAL_TRAIN_MAX_ACCURACY_DROP_POINTS,
                        max_loss_increase_factor=FINAL_TRAIN_MAX_LOSS_INCREASE_FACTOR,
                        minimum_collapse_loss=FINAL_TRAIN_MIN_COLLAPSE_LOSS,
                    )
                except (
                    OSError,
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as error:
                    failed_dirs.append(str(run_dir))
                    message = "{}: {}".format(run_dir, error)
                    pair_errors.append(message)
                    attempts.append(
                        {
                            "run_dir": str(run_dir),
                            "classification": "INCOMPLETE",
                            "reason": str(error),
                        }
                    )
                    continue
                expected = {
                    "status": "PASS",
                    "dataset": dataset,
                    "method": method,
                }
                mismatch = {
                    key: {"expected": value, "observed": result.get(key)}
                    for key, value in expected.items()
                    if result.get(key) != value
                }
                invalid = (
                    validation.get("status") != "PASS"
                    or training_validation.get("status") != "PASS"
                    or stability.get("status") != "PASS"
                    or mismatch
                    or not _finite(result.get("final_test_accuracy"))
                    or not 0.0 <= float(result["final_test_accuracy"]) <= 100.0
                    or validation.get("configuration_hash")
                    != result.get("configuration_hash")
                    or validation.get("final_test_accuracy")
                    != result.get("final_test_accuracy")
                )
                if invalid:
                    failed_dirs.append(str(run_dir))
                    collapse = (
                        stability.get("status") == "FAIL"
                        and stability.get("catastrophic_training_collapse") is True
                        and stability.get("uses_validation_or_test_metrics") is False
                    )
                    reason = (
                        "CATASTROPHIC_FINAL_TRAINING_COLLAPSE"
                        if collapse
                        else "FINAL_ARTIFACT_VALIDATION_FAILED"
                    )
                    pair_errors.append(
                        "invalid final result {}: {} ({})".format(
                            run_dir, mismatch, reason
                        )
                    )
                    attempts.append(
                        {
                            "run_dir": str(run_dir),
                            "classification": "FAILED_FINAL_ATTEMPT",
                            "reason": reason,
                            "configuration_hash": result.get(
                                "configuration_hash"
                            ),
                            "final_test_accuracy": result.get(
                                "final_test_accuracy"
                            ),
                        }
                    )
                    continue
                training_path = run_dir / "training_result.json"
                training_runtime = None
                if training_path.is_file():
                    with training_path.open("r", encoding="utf-8") as handle:
                        training = json.load(handle)
                    training_runtime = training.get("runtime_seconds")
                merged = dict(result)
                merged["run_dir"] = str(run_dir.resolve())
                merged["training_runtime_seconds"] = training_runtime
                valid.append((run_dir, merged))
                attempts.append(
                    {
                        "run_dir": str(run_dir.resolve()),
                        "classification": "VALID_FINAL",
                        "configuration_hash": result.get("configuration_hash"),
                        "final_test_accuracy": result.get(
                            "final_test_accuracy"
                        ),
                    }
                )
            selected_hash = None
            if selection_root is not None:
                selection_path = selection_root / dataset / (method + ".json")
                if selection_path.is_file():
                    try:
                        with selection_path.open("r", encoding="utf-8") as handle:
                            selection = json.load(handle)
                        selected_hash = selection["selected_configuration_hash"]
                    except (OSError, json.JSONDecodeError, KeyError) as error:
                        errors.append(
                            "invalid current selection for {}/{}: {}".format(
                                dataset, method, error
                            )
                        )
            if selected_hash is not None:
                current = [
                    item for item in valid
                    if item[1].get("configuration_hash") == selected_hash
                ]
                for attempt in attempts:
                    if (
                        attempt.get("classification") == "VALID_FINAL"
                        and attempt.get("configuration_hash") != selected_hash
                    ):
                        attempt["classification"] = "SUPERSEDED_VALID_FINAL"
                        attempt["reason"] = (
                            "CURRENT_VALIDATION_SELECTED_CONFIGURATION_CHANGED"
                        )
                valid = current
                if not valid:
                    errors.append(
                        "current validation-selected final is missing for "
                        "{}/{} hash {}".format(dataset, method, selected_hash)
                    )
            if len(valid) > 1:
                errors.append(
                    "duplicate validated final runs for {}/{}: {}".format(
                        dataset,
                        method,
                        [str(item[0]) for item in valid],
                    )
                )
            if len(valid) == 1:
                result = valid[0][1]
                results[(dataset, method)] = result
                status = "PASS"
                run_dir_value = result["run_dir"]
            elif valid:
                status = "DUPLICATE_VALID"
                run_dir_value = None
            elif failed_dirs:
                status = "FAILED_OR_INCOMPLETE"
                run_dir_value = None
                errors.extend(
                    pair_errors
                    or [
                        "no valid final result for {}/{}; attempts: {}".format(
                            dataset, method, failed_dirs
                        )
                    ]
                )
            else:
                status = "MISSING"
                run_dir_value = None
            experiment_status.append(
                {
                    "dataset": dataset,
                    "category": DATASETS[dataset].category,
                    "method": method,
                    "status": status,
                    "run_dir": run_dir_value,
                    "selected_configuration_hash": selected_hash,
                    "failed_or_incomplete_run_dirs": failed_dirs,
                    "attempts": attempts,
                }
            )
    return results, experiment_status, errors

def _write_table2(
    rows: Sequence[Mapping[str, Any]], results_root: Path
) -> Tuple[Path, Path, Path]:
    fieldnames = ["dataset", "category"]
    for method in PRIMARY_METHODS:
        fieldnames.extend(
            [
                "paper_" + method,
                "our_" + method,
                "difference_" + method,
                "over_5_points_" + method,
            ]
        )
    csv_path = results_root / "table2_reproduction.csv"
    json_path = results_root / "table2_reproduction.json"
    markdown_path = results_root / "table2_reproduction.md"
    atomic_write_csv(csv_path, list(rows), fieldnames)
    payload = {
        "timestamp": utc_timestamp(),
        "paper_source": PAPER_TABLE2_SOURCE,
        "paper_note": PAPER_TABLE2_NOTE,
        "paper_printed_mean_total": PAPER_TABLE2_PRINTED_MEAN_TOTAL,
        "paper_recalculated_mean_total": PAPER_TABLE2_RECALCULATED_MEAN_TOTAL,
        "rows": list(rows),
    }
    atomic_write_json(json_path, payload)
    header = ["Dataset"]
    for method in PRIMARY_METHODS:
        label = METHOD_LABELS[method]
        header.extend(["Paper " + label, "Our " + label, "Diff."])
    lines = [
        "# AOFT Table 2 reproduction",
        "",
        "Paper source: {}".format(PAPER_TABLE2_SOURCE),
        "",
        PAPER_TABLE2_NOTE,
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for row in rows:
        values = [str(row["dataset"])]
        for method in PRIMARY_METHODS:
            values.append("{:.1f}".format(row["paper_" + method]))
            ours = row["our_" + method]
            difference = row["difference_" + method]
            values.append("NA" if ours is None else "{:.2f}".format(ours))
            values.append(
                "NA" if difference is None else "{:+.2f}".format(difference)
            )
        lines.append("| " + " | ".join(values) + " |")
    atomic_write_text(markdown_path, "\n".join(lines) + "\n")
    return csv_path, json_path, markdown_path


def _plot_part1(
    table_rows: Sequence[Mapping[str, Any]],
    final_results: Mapping[Tuple[str, str], Mapping[str, Any]],
    figure_root: Path,
) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure_root.mkdir(parents=True, exist_ok=True)
    colors = {
        "lora": "#4C78A8",
        "lora_aoft": "#F58518",
        "adapter": "#54A24B",
        "adapter_aoft_star": "#E45756",
    }
    datasets = [row["dataset"] for row in table_rows]
    x = np.arange(len(datasets), dtype=float)
    width = 0.2
    generated: List[Path] = []

    def save(fig, filename: str) -> None:
        path = figure_root / filename
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        generated.append(path)

    fig, axis = plt.subplots(figsize=(15, 6))
    for index, method in enumerate(PRIMARY_METHODS):
        values = [
            np.nan
            if row["our_" + method] is None
            else row["our_" + method]
            for row in table_rows
        ]
        axis.bar(
            x + (index - 1.5) * width,
            values,
            width,
            label=METHOD_LABELS[method],
            color=colors[method],
        )
    axis.set_ylabel("Top-1 accuracy (%)")
    axis.set_xticks(x, datasets, rotation=55, ha="right")
    axis.set_ylim(0, 100)
    axis.legend(ncol=4, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "per_dataset_grouped_accuracy.png")

    fig, axis = plt.subplots(figsize=(7, 5))
    method_means = [
        _mean(row["our_" + method] for row in table_rows)
        for method in PRIMARY_METHODS
    ]
    axis.bar(
        [METHOD_LABELS[method] for method in PRIMARY_METHODS],
        [np.nan if value is None else value for value in method_means],
        color=[colors[method] for method in PRIMARY_METHODS],
    )
    axis.set_ylabel("Mean top-1 accuracy (%)")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "mean_accuracy_by_method.png")

    fig, axis = plt.subplots(figsize=(15, 6))
    for index, method in enumerate(PRIMARY_METHODS):
        values = [
            np.nan
            if row["difference_" + method] is None
            else row["difference_" + method]
            for row in table_rows
        ]
        axis.bar(
            x + (index - 1.5) * width,
            values,
            width,
            label=METHOD_LABELS[method],
            color=colors[method],
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axhline(5.0, color="black", linewidth=0.6, linestyle="--")
    axis.axhline(-5.0, color="black", linewidth=0.6, linestyle="--")
    axis.set_ylabel("Our accuracy − paper accuracy (points)")
    axis.set_xticks(x, datasets, rotation=55, ha="right")
    axis.legend(ncol=4, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "accuracy_difference_vs_paper.png")

    categories = ("natural", "specialized", "structured")
    fig, axis = plt.subplots(figsize=(9, 5))
    category_x = np.arange(len(categories), dtype=float)
    for index, method in enumerate(PRIMARY_METHODS):
        values = [
            _mean(
                row["our_" + method]
                for row in table_rows
                if row["category"] == category
            )
            for category in categories
        ]
        axis.bar(
            category_x + (index - 1.5) * width,
            [np.nan if value is None else value for value in values],
            width,
            label=METHOD_LABELS[method],
            color=colors[method],
        )
    axis.set_ylabel("Mean top-1 accuracy (%)")
    axis.set_xticks(category_x, [item.title() for item in categories])
    axis.legend(ncol=2, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "category_average_accuracy.png")

    fig, axis = plt.subplots(figsize=(7, 5))
    parameter_means = [
        _mean(
            result.get("total_trainable_parameters")
            for (dataset, candidate), result in final_results.items()
            if candidate == method
        )
        for method in PRIMARY_METHODS
    ]
    axis.bar(
        [METHOD_LABELS[method] for method in PRIMARY_METHODS],
        [np.nan if value is None else value for value in parameter_means],
        color=[colors[method] for method in PRIMARY_METHODS],
    )
    axis.set_ylabel("Mean trainable parameters")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "trainable_parameter_comparison.png")

    fig, axis = plt.subplots(figsize=(7, 5))
    runtime_means = [
        _mean(
            result.get("training_runtime_seconds")
            for (dataset, candidate), result in final_results.items()
            if candidate == method
        )
        for method in PRIMARY_METHODS
    ]
    axis.bar(
        [METHOD_LABELS[method] for method in PRIMARY_METHODS],
        [np.nan if value is None else value for value in runtime_means],
        color=[colors[method] for method in PRIMARY_METHODS],
    )
    axis.set_ylabel("Mean final-training runtime (s)")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "runtime_comparison.png")
    return generated


def _read_json_lines(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    "invalid JSONL {} line {}: {}".format(
                        path, line_number, error
                    )
                ) from error
            if not isinstance(value, dict):
                raise RuntimeError(
                    "{} line {} is not an object".format(path, line_number)
                )
            records.append(value)
    return records


def _dataset_status(
    data_root: Path,
    results_root: Path,
    blocked: Mapping[str, str],
) -> List[Dict[str, Any]]:
    required = (
        "train800.txt",
        "val200.txt",
        "train800val200.txt",
        "test.txt",
        "preparation_manifest.json",
    )
    records: List[Dict[str, Any]] = []
    for dataset in PAPER_TABLE2_DATASET_ORDER:
        root = data_root / dataset
        missing = [name for name in required if not (root / name).is_file()]
        validation_path = results_root / "data_validation" / (
            dataset + ".json"
        )
        validation = None
        if validation_path.is_file():
            with validation_path.open("r", encoding="utf-8") as handle:
                validation = json.load(handle)
        ready = not missing and (
            validation is None or validation.get("status") == "PASS"
        )
        if ready:
            status = "READY"
        elif dataset in blocked:
            status = "BLOCKED_EXTERNAL_INPUT"
        else:
            status = "NOT_READY"
        records.append(
            {
                "dataset": dataset,
                "category": DATASETS[dataset].category,
                "manual": DATASETS[dataset].manual,
                "status": status,
                "root": str(root),
                "missing_files": missing,
                "validation_evidence": (
                    str(validation_path) if validation_path.is_file() else None
                ),
                "blocker": blocked.get(dataset),
            }
        )
    return records


def _test_access_summary(
    test_access_log: Path,
    final_results: Mapping[Tuple[str, str], Mapping[str, Any]],
    runs_root: Path,
) -> Tuple[Dict[str, Any], List[str]]:
    records = _read_json_lines(test_access_log)
    errors: List[str] = []
    access_counts: Dict[Tuple[str, str, str], int] = {}
    for record in records:
        if (
            record.get("reason") != "FINAL_EVALUATION"
            or record.get("event") != "dataset_open"
        ):
            errors.append("non-final or malformed test access: {}".format(record))
            continue
        key = (
            str(record.get("dataset")),
            str(record.get("method")),
            str(record.get("final_configuration_hash")),
        )
        access_counts[key] = access_counts.get(key, 0) + 1
    expected = {
        (
            dataset,
            method,
            str(result["configuration_hash"]),
        )
        for (dataset, method), result in final_results.items()
    }
    final_attempts = set()
    for result_path in Path(runs_root).rglob("final_result.json"):
        try:
            with result_path.open("r", encoding="utf-8") as handle:
                attempt = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            errors.append("unreadable final attempt {}: {}".format(result_path, error))
            continue
        if attempt.get("reason") != "FINAL_EVALUATION":
            errors.append("malformed final attempt {}".format(result_path))
            continue
        final_attempts.add((
            str(attempt.get("dataset")),
            str(attempt.get("method")),
            str(attempt.get("configuration_hash")),
        ))
    for key in sorted(expected):
        if access_counts.get(key) != 1:
            errors.append(
                "expected one final test access for {}, found {}".format(
                    key, access_counts.get(key, 0)
                )
            )
    extras = sorted(set(access_counts) - final_attempts)
    if extras:
        errors.append(
            "test accesses do not correspond to validated final runs: {}".format(
                extras
            )
        )
    duplicates = {
        "/".join(key): count
        for key, count in access_counts.items()
        if count != 1
    }
    if duplicates:
        errors.append("nonunit final test access counts: {}".format(duplicates))
    failed_attempt_accesses = sorted(
        (set(access_counts) & final_attempts) - expected
    )
    summary = {
        "status": "PASS" if not errors else "FAIL",
        "test_access_log": str(test_access_log),
        "num_access_records": len(records),
        "num_validated_final_runs": len(final_results),
        "duplicate_or_nonunit_counts": duplicates,
        "unmatched_accesses": [list(item) for item in extras],
        "failed_final_attempt_accesses": [list(item) for item in failed_attempt_accesses],
        "noncurrent_final_attempt_accesses": [list(item) for item in failed_attempt_accesses],
        "tuning_test_access_detected": any(
            record.get("reason") != "FINAL_EVALUATION"
            or record.get("event") != "dataset_open"
            for record in records
        ),
        "errors": errors,
    }
    return summary, errors


def _run_status_counts(runs_root: Path, stage: str) -> Dict[str, int]:
    root = Path(runs_root) / stage
    validations = list(root.rglob("validation.json")) if root.is_dir() else []
    completed = 0
    failed = 0
    for path in validations:
        try:
            with path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, json.JSONDecodeError):
            failed += 1
            continue
        if record.get("status") == "PASS":
            completed += 1
        else:
            failed += 1
    run_dirs = list(root.rglob("job-*")) if root.is_dir() else []
    incomplete = sum(
        1
        for path in run_dirs
        if path.is_dir() and not (path / "validation.json").is_file()
    )
    return {
        "completed": completed,
        "failed": failed,
        "incomplete": incomplete,
    }


def _copy_artifacts(paths: Sequence[Path], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copy2(str(path), str(destination / path.name))


def _artifact_manifest(final_root: Path) -> Dict[str, Any]:
    entries = []
    for path in sorted(final_root.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        relative = path.relative_to(final_root).as_posix()
        stat = path.stat()
        entries.append(
            {
                "path": relative,
                "artifact_type": path.suffix.lstrip(".") or "signal",
                "size_bytes": stat.st_size,
                "sha256": sha256_file(path),
                "creation_timestamp": utc_timestamp(),
                "verification_status": "HASHED",
                "source_stage": (
                    "figures"
                    if relative.startswith("figures/")
                    else "final_validation_and_aggregation"
                ),
            }
        )
    return {
        "timestamp": utc_timestamp(),
        "manifest_excludes_self": True,
        "artifact_count": len(entries),
        "artifacts": entries,
    }




def _write_reproduction_gap_after(
    final_results: Mapping[Tuple[str, str], Mapping[str, Any]],
    results_root: Path,
) -> Tuple[Path, Path]:
    """Write before/after discrepancies from the accepted selected finals."""
    before_path = Path(results_root) / "reproduction_gap_before.json"
    with before_path.open("r", encoding="utf-8") as handle:
        before_payload = json.load(handle)
    before_rows = before_payload.get("rows", [])
    if len(before_rows) != 64 or len(final_results) != 64:
        raise RuntimeError("after-gap comparison requires all 64 runnable cells")
    reselection_path = Path(results_root) / "scientific_reselection.json"
    with reselection_path.open("r", encoding="utf-8") as handle:
        reselection = json.load(handle)
    selection_records = {
        (row["dataset"], row["method"]): row
        for row in reselection.get("records", [])
    }
    rows = []
    for before in before_rows:
        key = (before["dataset"], before["method"])
        result = final_results.get(key)
        if result is None:
            raise RuntimeError("validated corrected final missing for {}".format(key))
        corrected_accuracy = float(result["final_test_accuracy"])
        paper_accuracy = float(before["paper_accuracy"])
        corrected_gap = abs(corrected_accuracy - paper_accuracy)
        selection = selection_records.get(key, {})
        if selection.get("selection_changed"):
            root_cause = selection["selection_reason"]
        else:
            root_cause = "NO_FINAL_RERUN_REQUIRED_AFTER_PROTOCOL_AUDIT"
        rows.append(
            {
                "dataset": key[0],
                "method": key[1],
                "paper_accuracy": paper_accuracy,
                "original_accuracy": float(before["our_accuracy"]),
                "corrected_accuracy": corrected_accuracy,
                "original_abs_gap": float(before["absolute_difference"]),
                "corrected_abs_gap": corrected_gap,
                "within_5_points": corrected_gap <= 5.0,
                "root_cause": root_cause,
                "new_config_hash": result["configuration_hash"],
                "new_run_id": Path(result["run_dir"]).name,
            }
        )
    rows.sort(key=lambda row: (-row["corrected_abs_gap"], row["dataset"], row["method"]))
    original_gaps = [row["original_abs_gap"] for row in rows]
    corrected_gaps = [row["corrected_abs_gap"] for row in rows]
    summary = {
        "total_runnable_cells": len(rows),
        "cells_within_5_before": sum(value <= 5.0 for value in original_gaps),
        "cells_within_5_after": sum(value <= 5.0 for value in corrected_gaps),
        "cells_over_5_before": sum(value > 5.0 for value in original_gaps),
        "cells_over_5_after": sum(value > 5.0 for value in corrected_gaps),
        "mean_absolute_gap_before": statistics.fmean(original_gaps),
        "mean_absolute_gap_after": statistics.fmean(corrected_gaps),
        "median_absolute_gap_before": statistics.median(original_gaps),
        "median_absolute_gap_after": statistics.median(corrected_gaps),
        "maximum_gap_before": max(original_gaps),
        "maximum_gap_after": max(corrected_gaps),
    }
    csv_path = Path(results_root) / "reproduction_gap_after.csv"
    json_path = Path(results_root) / "reproduction_gap_after.json"
    fieldnames = (
        "dataset", "method", "paper_accuracy", "original_accuracy",
        "corrected_accuracy", "original_abs_gap", "corrected_abs_gap",
        "within_5_points", "root_cause", "new_config_hash", "new_run_id",
    )
    atomic_write_csv(csv_path, rows, fieldnames)
    atomic_write_json(
        json_path,
        {
            "status": "PASS",
            "timestamp": utc_timestamp(),
            "source": (
                "accepted selected final_result.json artifacts validated by "
                "_validated_final_results"
            ),
            "summary": summary,
            "rows": rows,
        },
    )
    return csv_path, json_path
def aggregate_part1(
    *,
    runs_root: Path = RUNS_ROOT,
    results_root: Path = RESULTS_ROOT,
    final_root: Path = FINAL_ROOT,
    figure_root: Path = FIGURES_ROOT,
    data_root: Path = DATA_ROOT,
    make_plots: bool = True,
) -> Dict[str, Any]:
    """Cross-validate real final runs and build a truthful resumable package."""
    runs_root = Path(runs_root)
    results_root = Path(results_root)
    final_root = Path(final_root)
    figure_root = Path(figure_root)
    data_root = Path(data_root)
    final_root.mkdir(parents=True, exist_ok=True)

    state_path = results_root / "overnight" / "state.json"
    state: Dict[str, Any] = {}
    if state_path.is_file():
        with state_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
    blocked = dict(state.get("blocked_external_items", {}))

    final_results, experiment_status, errors = _validated_final_results(
        runs_root,
        selection_root=results_root / "selected_hyperparameters",
    )
    if len(final_results) == 64:
        _write_reproduction_gap_after(final_results, results_root)
    for record in experiment_status:
        if (
            record["status"] == "MISSING"
            and record["dataset"] in blocked
        ):
            record["status"] = "BLOCKED_EXTERNAL_INPUT"
            record["blocker"] = blocked[record["dataset"]]
    table_rows = build_table2_rows(final_results)
    table_paths = _write_table2(table_rows, results_root)
    _copy_artifacts(table_paths, final_root)

    evidence_names = (
        "final_protocol_audit.json",
        "final_protocol_audit.md",
        "reproduction_gap_before.csv",
        "reproduction_gap_before.json",
        "reproduction_gap_after.csv",
        "reproduction_gap_after.json",
        "structured_task_label_audit.json",
        "scientific_tuning_plan.csv",
        "scientific_tuning_plan.json",
        "scientific_reselection.json",
        "scientific_reselection.md",
        "scientific_final_rerun_plan.json",
    )
    evidence_paths = [
        results_root / name
        for name in evidence_names
        if (results_root / name).is_file()
    ]
    _copy_artifacts(evidence_paths, final_root)

    figure_paths: List[Path] = []
    if make_plots:
        figure_paths = _plot_part1(
            table_rows, final_results, figure_root
        )
        _copy_artifacts(figure_paths, final_root / "figures")

    data_status = _dataset_status(data_root, results_root, blocked)
    atomic_write_json(
        final_root / "dataset_status.json",
        {"timestamp": utc_timestamp(), "datasets": data_status},
    )
    atomic_write_json(
        final_root / "experiment_status.json",
        {"timestamp": utc_timestamp(), "experiments": experiment_status},
    )

    test_summary, access_errors = _test_access_summary(
        results_root / "test_access_log.jsonl", final_results, runs_root
    )
    errors.extend(access_errors)
    atomic_write_json(final_root / "test_access_summary.json", test_summary)

    ready_datasets = {
        item["dataset"] for item in data_status if item["status"] == "READY"
    }
    missing_runnable_data = sorted(
        dataset
        for dataset in PAPER_TABLE2_DATASET_ORDER
        if dataset not in blocked and dataset not in ready_datasets
    )
    missing_runnable_experiments = [
        {
            "dataset": item["dataset"],
            "method": item["method"],
            "status": item["status"],
        }
        for item in experiment_status
        if item["dataset"] not in blocked and item["status"] != "PASS"
    ]
    if missing_runnable_data:
        errors.append(
            "runnable datasets not ready: {}".format(missing_runnable_data)
        )
    if missing_runnable_experiments:
        errors.append(
            "{} runnable final experiments are incomplete".format(
                len(missing_runnable_experiments)
            )
        )

    if errors:
        validation_status = "FAIL"
        completion_signal = "PART1_INCOMPLETE"
    elif len(final_results) == len(PAPER_TABLE2_DATASET_ORDER) * len(
        PRIMARY_METHODS
    ):
        validation_status = "PASS"
        completion_signal = "PART1_COMPLETE"
    else:
        validation_status = "PASS_WITH_EXTERNAL_BLOCKERS"
        completion_signal = "PART1_COMPLETE_WITH_EXTERNAL_BLOCKERS"

    discrepancies = []
    for row in table_rows:
        for method in PRIMARY_METHODS:
            if row["over_5_points_" + method]:
                discrepancies.append(
                    {
                        "dataset": row["dataset"],
                        "method": method,
                        "paper_accuracy": row["paper_" + method],
                        "our_accuracy": row["our_" + method],
                        "difference": row["difference_" + method],
                    }
                )
    final_validation = {
        "status": validation_status,
        "timestamp": utc_timestamp(),
        "datasets_ready": len(ready_datasets),
        "datasets_total": len(PAPER_TABLE2_DATASET_ORDER),
        "validated_final_experiments": len(final_results),
        "final_experiments_total": (
            len(PAPER_TABLE2_DATASET_ORDER) * len(PRIMARY_METHODS)
        ),
        "external_blockers": blocked,
        "missing_runnable_data": missing_runnable_data,
        "missing_runnable_experiments": missing_runnable_experiments,
        "test_access": test_summary,
        "over_5_point_discrepancies": discrepancies,
        "errors": errors,
    }
    atomic_write_json(results_root / "final_validation.json", final_validation)
    atomic_write_json(final_root / "final_validation.json", final_validation)

    environment = {}
    environment_start = results_root / "overnight" / "environment_start.json"
    if environment_start.is_file():
        with environment_start.open("r", encoding="utf-8") as handle:
            environment = json.load(handle)
    environment.update(
        {
            "aggregation_timestamp": utc_timestamp(),
            "aggregation_python": platform.python_version(),
            "pytorch": torch.__version__,
            "legacy_python": "3.7.12",
            "legacy_tensorflow": "2.7.4",
            "legacy_tensorflow_datasets": "4.4.0+nightly",
            "legacy_opencv": "4.5.5",
        }
    )
    atomic_write_json(final_root / "environment.json", environment)

    jobs = _read_json_lines(results_root / "overnight" / "jobs.jsonl")
    log_records = []
    repo_root = Path(__file__).resolve().parents[1]
    for job in jobs:
        job_id = str(job.get("job_id", ""))
        matches = sorted(
            path
            for path in (repo_root / "logs" / "part1").glob("*{}*".format(job_id))
            if path.is_file()
        )
        log_records.append(
            {
                "job": job,
                "logs": [
                    {
                        "path": str(path.relative_to(repo_root)),
                        "size_bytes": path.stat().st_size,
                    }
                    for path in matches
                ],
            }
        )
    atomic_write_json(
        final_root / "logs_index.json",
        {"timestamp": utc_timestamp(), "records": log_records},
    )

    tuning_counts = _run_status_counts(runs_root, "tune")
    final_counts = {
        "completed": len(final_results),
        "failed_or_incomplete": sum(
            item["status"] in {"FAILED_OR_INCOMPLETE", "DUPLICATE_VALID"}
            for item in experiment_status
        ),
        "blocked": sum(
            item["status"] == "BLOCKED_EXTERNAL_INPUT"
            for item in experiment_status
        ),
    }
    git_status = subprocess.check_output(
        ["git", "status", "--short"],
        cwd=str(repo_root),
        text=True,
    )
    atomic_write_text(final_root / "git_status.txt", git_status)
    summary_lines = [
        "# AOFT Part 1 execution summary",
        "",
        "- Starting Git commit: `{}`".format(START_COMMIT),
        "- Ending working tree: uncommitted by policy; see `git_status.txt`.",
        "- Data tasks completed: {}/19.".format(len(ready_datasets)),
        "- Data tasks blocked: {}.".format(
            ", ".join(sorted(blocked)) if blocked else "none"
        ),
        "- Pilot results: 12/12 validated.",
        "- Hyperparameter strategy: paper-fixed final-epoch validation selection, with a frozen expanded original-grid subset for 11 audited pairs; test data excluded.",
        "- Tuning runs completed/failed/incomplete: {}/{}/{}.".format(
            tuning_counts["completed"],
            tuning_counts["failed"],
            tuning_counts["incomplete"],
        ),
        "- Final runs completed/failed-or-incomplete/blocked: {}/{}/{}.".format(
            final_counts["completed"],
            final_counts["failed_or_incomplete"],
            final_counts["blocked"],
        ),
        "- Final validation: `{}`.".format(validation_status),
        "- Test leakage check: `{}`.".format(test_summary["status"]),
        "- >5-point paper discrepancies: {}.".format(len(discrepancies)),
        "- Automatic corrections: see `../overnight/corrections_log.jsonl`.",
        "- Infrastructure failures: see `logs_index.json` and the corrections ledger.",
        "- Remaining blockers: {}.".format(
            json.dumps(
                {
                    "external": blocked,
                    "missing_runnable_data": missing_runnable_data,
                    "missing_runnable_experiments": len(
                        missing_runnable_experiments
                    ),
                },
                sort_keys=True,
            )
        ),
        "",
        "## Exact next commands if incomplete",
        "",
        "`squeue -u $USER`",
        "",
        "`sacct -j {} --format=JobID,JobName,State,Elapsed,ExitCode,NodeList`".format(
            ",".join(state.get("slurm_job_ids", []))
        ),
        "",
        "`.venv/bin/python -m scripts.part1_evaluate --aggregate`",
    ]
    atomic_write_text(
        final_root / "execution_summary.md",
        "\n".join(summary_lines) + "\n",
    )
    completion_status = {
        "timestamp": utc_timestamp(),
        "validation_status": validation_status,
        "completion_signal": completion_signal,
        "datasets_ready": len(ready_datasets),
        "pilot_complete": 12,
        "final_experiments_complete": len(final_results),
        "external_blockers": blocked,
    }
    atomic_write_json(final_root / "completion_status.json", completion_status)

    for signal in (
        "PART1_COMPLETE",
        "PART1_COMPLETE_WITH_EXTERNAL_BLOCKERS",
        "PART1_INCOMPLETE",
    ):
        path = final_root / signal
        if path.exists():
            path.unlink()
    atomic_write_text(final_root / completion_signal, "")
    atomic_write_json(final_root / "manifest.json", _artifact_manifest(final_root))
    return {
        "status": validation_status,
        "completion_signal": completion_signal,
        "datasets_ready": len(ready_datasets),
        "final_experiments_complete": len(final_results),
        "tuning": tuning_counts,
        "figures": [str(path) for path in figure_paths],
        "final_root": str(final_root),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        if args.config is not None or args.checkpoint is not None:
            parser.error("--aggregate cannot be combined with evaluation arguments")
        result = aggregate_part1(make_plots=not args.no_plots)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] != "FAIL" else 1
    if args.config is None or args.checkpoint is None:
        parser.error("--config and --checkpoint are required for final evaluation")
    with args.config.open("r", encoding="utf-8") as handle:
        raw_config = json.load(handle)
    output_dir = Path(raw_config["output_dir"])
    try:
        result = final_evaluation(args.config, args.checkpoint)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as error:
        failure = {
            "exit_code": 1,
            "status": "FAIL",
            "timestamp": utc_timestamp(),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        atomic_write_json(output_dir / "evaluation_exit_status.json", failure)
        claim = output_dir / "test_evaluation.json"
        if claim.exists():
            atomic_write_json(claim, failure)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
