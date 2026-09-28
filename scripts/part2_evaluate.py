"""Guarded Part 2 evaluation and deterministic scientific summary helpers."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import traceback
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch

from model.vtab_methods import build_vtab_model, parameter_counts
from scripts.part1_config import CHECKPOINT, DATA_ROOT, EVALUATION_BATCH_SIZE, get_dataset
from scripts.part1_data import build_loader
from scripts.part1_evaluate import _load_trainable_checkpoint, evaluate_loader
from scripts.part1_utils import (
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    utc_timestamp,
)
from scripts.part2_config import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    BUDGETS,
    EXPECTED_PEFT_PARAMETERS,
    FINAL_ROOT,
    ORTHOGONALITY_ROOT,
    PART1_BASE_COMMIT,
    PART2_DATASETS,
    PART2_METHODS,
    RESULTS_ROOT,
    RUNS_ROOT,
    STATE_PATH,
    SUBSET_MANIFEST_PATH,
    TEST_ACCESS_LOG,
    TRAINING_SEEDS,
    Part2RunConfig,
)


def accuracy_drop(accuracy_1000: float, accuracy_budget: float) -> float:
    return float(accuracy_1000) - float(accuracy_budget)


def accuracy_retention(accuracy_1000: float, accuracy_budget: float) -> float:
    if float(accuracy_1000) == 0.0:
        raise ZeroDivisionError("accuracy retention is undefined for zero baseline")
    return 100.0 * float(accuracy_budget) / float(accuracy_1000)


def robustness_gain(baseline_drop: float, aoft_drop: float) -> float:
    return float(baseline_drop) - float(aoft_drop)


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    finite = [float(value) for value in values]
    if not finite or not all(math.isfinite(value) for value in finite):
        raise ValueError("mean/std input must be nonempty and finite")
    return statistics.mean(finite), statistics.stdev(finite) if len(finite) > 1 else 0.0


def deterministic_bootstrap_ci(
    values: Sequence[float],
    *,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> Tuple[float, float]:
    observations = [float(value) for value in values]
    if not observations or not all(math.isfinite(value) for value in observations):
        raise ValueError("bootstrap input must be nonempty and finite")
    rng = random.Random(seed)
    means = sorted(
        statistics.mean(rng.choices(observations, k=len(observations)))
        for _ in range(replicates)
    )
    low = means[int(0.025 * (replicates - 1))]
    high = means[int(0.975 * (replicates - 1))]
    return low, high


def _exclusive_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _validate_training_preconditions(run: Part2RunConfig, output_dir: Path) -> Mapping[str, Any]:
    if run.pilot:
        raise RuntimeError("pilot configurations must never access the test set")
    training_path = output_dir / "training_result.json"
    if not training_path.is_file():
        raise RuntimeError("test access requires a completed training result")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    checks = {
        "training_status": training.get("status") == "PASS",
        "configuration_hash": training.get("configuration_hash") == run.configuration_hash,
        "epochs_complete": training.get("epochs_complete") == 100 and run.epochs == 100,
        "finite_model": training.get("model_parameters_finite") is True,
        "frozen_backbone": training.get("initial_frozen_digest") == training.get("final_frozen_digest"),
        "expected_peft_count": training.get("trainable_peft_parameters") == EXPECTED_PEFT_PARAMETERS[run.method],
        "stability_gate": training.get("training_stability", {}).get("status") == "PASS",
        "finite_final_train_metrics": all(
            math.isfinite(float(training.get(key)))
            for key in ("final_train_loss", "final_train_accuracy_percent")
        ),
    }
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError("test precondition failure: " + ", ".join(failed))
    return training


def final_evaluation(config_path: Path, checkpoint_path: Path) -> Dict[str, Any]:
    raw_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    run = Part2RunConfig.from_mapping(raw_config)
    output_dir = Path(run.output_dir)
    final_path = output_dir / "final_result.json"
    if final_path.is_file():
        existing = json.loads(final_path.read_text(encoding="utf-8"))
        if existing.get("status") == "PASS" and existing.get("configuration_hash") == run.configuration_hash:
            return existing
        raise RuntimeError("existing final result does not match this configuration")
    training = _validate_training_preconditions(run, output_dir)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Part 2 test evaluation requires a Slurm GPU job")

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
        raise RuntimeError("PEFT parameter count changed before evaluation")

    claim_payload = {
        "status": "STARTED",
        "dataset": run.dataset,
        "budget": run.budget,
        "method": run.method,
        "seed": run.seed,
        "configuration_hash": run.configuration_hash,
        "reason": "PART2_FINAL_EVALUATION",
        "timestamp": utc_timestamp(),
    }
    global_claim = RESULTS_ROOT / "test_claims" / f"{run.configuration_hash}.json"
    local_claim = output_dir / "test_evaluation.json"
    _exclusive_json(global_claim, claim_payload)
    try:
        _exclusive_json(local_claim, claim_payload)
    except Exception:
        # The global claim remains authoritative and intentionally prevents a
        # second access after ambiguous evaluation state.
        raise

    started = time.monotonic()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model.to(device)
    loader = build_loader(
        run.dataset,
        "final_evaluation",
        batch_size=EVALUATION_BATCH_SIZE,
        num_workers=run.num_workers,
        seed=run.seed,
        data_root=DATA_ROOT,
        final_config_hash=run.configuration_hash,
        final_method=run.method,
        test_access_log=TEST_ACCESS_LOG,
    )
    metrics = evaluate_loader(model, loader, device)
    result = {
        "status": "PASS",
        "reason": "PART2_FINAL_EVALUATION",
        "timestamp": utc_timestamp(),
        "dataset": run.dataset,
        "category": spec.category,
        "budget": run.budget,
        "method": run.method,
        "seed": run.seed,
        "configuration_hash": run.configuration_hash,
        "subset_sha256": run.subset_sha256,
        "checkpoint_sha256": run.scientific_mapping()["checkpoint_sha256"],
        "training_checkpoint_sha256": sha256_file(checkpoint_path),
        "trainable_peft_parameters": counts.peft_parameter_count,
        "head_parameters": counts.head_parameter_count,
        "total_trainable_parameters": counts.total_trainable_parameter_count,
        "selected_learning_rate": run.learning_rate,
        "selected_weight_decay": run.weight_decay,
        "drop_path": run.drop_path,
        "batch_size": run.batch_size,
        "epochs": run.epochs,
        "final_test_accuracy": metrics["accuracy_percent"],
        "test_loss": metrics["loss"],
        "test_examples": metrics["num_examples"],
        "evaluation_runtime_seconds": time.monotonic() - started,
        "training_runtime_seconds": training.get("runtime_seconds"),
        "gpu_type": torch.cuda.get_device_name(0),
        "peak_gpu_memory_bytes": max(
            int(training.get("peak_gpu_memory_bytes", 0)),
            int(torch.cuda.max_memory_allocated()),
        ),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "reused_from_part1": False,
    }
    atomic_write_json(final_path, result)
    atomic_write_json(local_claim, result)
    atomic_write_json(global_claim, result)
    append_jsonl(
        TEST_ACCESS_LOG,
        {
            "event": "evaluation_complete",
            "dataset": run.dataset,
            "budget": run.budget,
            "method": run.method,
            "seed": run.seed,
            "final_configuration_hash": run.configuration_hash,
            "timestamp": utc_timestamp(),
        },
    )
    return result


METHOD_LABELS = {
    "lora": "LoRA",
    "lora_aoft": "LoRA+AOFT",
    "adapter": "Adapter",
    "adapter_aoft_star": "Adapter+AOFT*",
}


def _test_access_counts() -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    if TEST_ACCESS_LOG.exists():
        for line in TEST_ACCESS_LOG.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("event") == "dataset_open":
                counts[str(row["final_configuration_hash"])] += 1
    return counts


def collect_all_runs(*, require_complete: bool = True) -> List[Dict[str, Any]]:
    access_counts = _test_access_counts()
    results: Dict[Tuple[str, int, str, int], Dict[str, Any]] = {}
    for dataset in PART2_DATASETS:
        for budget in BUDGETS:
            for method in PART2_METHODS:
                for seed in TRAINING_SEEDS:
                    run_dir = RUNS_ROOT / dataset / f"budget_{budget}" / method / f"seed_{seed}"
                    final_path = run_dir / "final_result.json"
                    if not final_path.is_file():
                        continue
                    final = json.loads(final_path.read_text(encoding="utf-8"))
                    key = (dataset, budget, method, seed)
                    if final.get("status") != "PASS":
                        raise RuntimeError(f"non-passing final result: {run_dir}")
                    if key in results:
                        raise RuntimeError(f"duplicate Part 2 result: {key}")
                    training_path = run_dir / "training_result.json"
                    training = (
                        json.loads(training_path.read_text(encoding="utf-8"))
                        if training_path.is_file() else {}
                    )
                    count = access_counts.get(final["configuration_hash"], 0)
                    reused = bool(final.get("reused_from_part1"))
                    if (reused and count != 0) or (not reused and count != 1):
                        raise RuntimeError(f"test-access count is {count} for {key}")
                    results[key] = {
                        "dataset": dataset,
                        "category": final["category"],
                        "budget": budget,
                        "method": method,
                        "seed": seed,
                        "accuracy": float(final["final_test_accuracy"]),
                        "PEFT_parameters": int(final["trainable_peft_parameters"]),
                        "head_parameters": int(final["head_parameters"]),
                        "total_trainable_parameters": int(final["total_trainable_parameters"]),
                        "runtime_seconds": float(final.get("training_runtime_seconds") or 0.0),
                        "peak_gpu_memory": int(final.get("peak_gpu_memory_bytes") or 0),
                        "final_training_loss": float(
                            training.get("final_train_loss", final.get("final_train_loss"))
                        ),
                        "final_training_accuracy": float(
                            training.get(
                                "final_train_accuracy_percent",
                                final.get("final_train_accuracy_percent"),
                            )
                        ),
                        "subset_hash": final["subset_sha256"],
                        "configuration_hash": final["configuration_hash"],
                        "run_id": f"{dataset}-b{budget}-{method}-s{seed}",
                        "run_dir": str(run_dir),
                        "slurm_job_id": final.get("slurm_job_id"),
                        "reused_from_part1": reused,
                        "test_access_count": count,
                        "status": "PASS",
                    }
    expected = len(PART2_DATASETS) * len(BUDGETS) * len(PART2_METHODS) * len(TRAINING_SEEDS)
    if require_complete and len(results) != expected:
        missing = [
            (d, b, m, s)
            for d in PART2_DATASETS for b in BUDGETS
            for m in PART2_METHODS for s in TRAINING_SEEDS
            if (d, b, m, s) not in results
        ]
        raise RuntimeError(f"Part 2 matrix has {len(results)}/{expected} rows; missing {missing[:8]}")
    for key, row in results.items():
        baseline = results.get((key[0], 1000, key[2], key[3]))
        if baseline is None:
            if require_complete:
                raise RuntimeError(f"missing budget-1000 baseline for {key}")
            continue
        row["accuracy_1000"] = baseline["accuracy"]
        row["accuracy_drop"] = accuracy_drop(baseline["accuracy"], row["accuracy"])
        row["accuracy_retention_percent"] = accuracy_retention(
            baseline["accuracy"], row["accuracy"]
        )
    return [results[key] for key in sorted(results)]


def _markdown_table(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> str:
    header = "| " + " | ".join(fields) + " |\n"
    rule = "| " + " | ".join("---" for _ in fields) + " |\n"
    body = "".join(
        "| " + " | ".join(
            f"{row.get(field):.4f}" if isinstance(row.get(field), float)
            else str(row.get(field))
            for field in fields
        ) + " |\n"
        for row in rows
    )
    return header + rule + body


def aggregate_results() -> Dict[str, Any]:
    rows = collect_all_runs(require_complete=True)
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    raw_fields = list(rows[0])
    atomic_write_csv(FINAL_ROOT / "all_runs.csv", rows, raw_fields)
    atomic_write_json(
        FINAL_ROOT / "all_runs.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "rows": rows},
    )

    aggregate: List[Dict[str, Any]] = []
    for dataset in PART2_DATASETS:
        category = get_dataset(dataset).category
        for budget in BUDGETS:
            for method in PART2_METHODS:
                group = [
                    row for row in rows
                    if row["dataset"] == dataset
                    and row["budget"] == budget
                    and row["method"] == method
                ]
                accuracy_mean, accuracy_std = mean_std([row["accuracy"] for row in group])
                drop_mean, drop_std = mean_std([row["accuracy_drop"] for row in group])
                retention_mean, retention_std = mean_std(
                    [row["accuracy_retention_percent"] for row in group]
                )
                aggregate.append({
                    "dataset": dataset,
                    "category": category,
                    "budget": budget,
                    "method": method,
                    "mean_accuracy": accuracy_mean,
                    "std_accuracy": accuracy_std,
                    "mean_drop": drop_mean,
                    "std_drop": drop_std,
                    "mean_retention": retention_mean,
                    "std_retention": retention_std,
                    "n_seeds": len(group),
                    "PEFT_parameters": group[0]["PEFT_parameters"],
                })
    aggregate_fields = list(aggregate[0])
    atomic_write_csv(FINAL_ROOT / "aggregate_results.csv", aggregate, aggregate_fields)
    atomic_write_json(
        FINAL_ROOT / "aggregate_results.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "rows": aggregate},
    )
    atomic_write_text(
        FINAL_ROOT / "aggregate_results.md",
        "# AOFT Part 2 aggregate results\n\n"
        + _markdown_table(aggregate, aggregate_fields),
    )

    families = (
        ("LoRA", "lora", "lora_aoft"),
        ("Adapter", "adapter", "adapter_aoft_star"),
    )
    hypothesis: List[Dict[str, Any]] = []
    family_signals: Dict[str, str] = {}
    for family, baseline_method, aoft_method in families:
        all_gains: List[float] = []
        for budget in (500, 250, 100, 50):
            paired = []
            baseline_drops = []
            aoft_drops = []
            for dataset in PART2_DATASETS:
                for seed in TRAINING_SEEDS:
                    baseline = next(
                        row for row in rows
                        if row["dataset"] == dataset and row["budget"] == budget
                        and row["method"] == baseline_method and row["seed"] == seed
                    )
                    aoft = next(
                        row for row in rows
                        if row["dataset"] == dataset and row["budget"] == budget
                        and row["method"] == aoft_method and row["seed"] == seed
                    )
                    baseline_drops.append(baseline["accuracy_drop"])
                    aoft_drops.append(aoft["accuracy_drop"])
                    paired.append(robustness_gain(
                        baseline["accuracy_drop"], aoft["accuracy_drop"]
                    ))
            all_gains.extend(paired)
            low, high = deterministic_bootstrap_ci(paired)
            hypothesis.append({
                "family": family,
                "scope": f"budget_{budget}",
                "budget": budget,
                "paired_observations": len(paired),
                "baseline_mean_drop": statistics.mean(baseline_drops),
                "aoft_mean_drop": statistics.mean(aoft_drops),
                "robustness_gain_mean": statistics.mean(paired),
                "robustness_gain_median": statistics.median(paired),
                "robustness_gain_std": statistics.stdev(paired),
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            })
        low, high = deterministic_bootstrap_ci(all_gains)
        overall = {
            "family": family,
            "scope": "overall_reduced_budgets",
            "budget": "all_reduced",
            "paired_observations": len(all_gains),
            "baseline_mean_drop": statistics.mean([
                row["accuracy_drop"] for row in rows
                if row["budget"] != 1000 and row["method"] == baseline_method
            ]),
            "aoft_mean_drop": statistics.mean([
                row["accuracy_drop"] for row in rows
                if row["budget"] != 1000 and row["method"] == aoft_method
            ]),
            "robustness_gain_mean": statistics.mean(all_gains),
            "robustness_gain_median": statistics.median(all_gains),
            "robustness_gain_std": statistics.stdev(all_gains),
            "bootstrap_ci_low": low,
            "bootstrap_ci_high": high,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        }
        hypothesis.append(overall)
        if low > 0:
            family_signals[family] = "SUPPORTED"
        elif high < 0:
            family_signals[family] = "NOT_SUPPORTED"
        else:
            family_signals[family] = "INCONCLUSIVE"
    signals = set(family_signals.values())
    if signals == {"SUPPORTED"}:
        conclusion = "SUPPORTED"
    elif "SUPPORTED" in signals:
        conclusion = "PARTIALLY_SUPPORTED"
    elif signals == {"NOT_SUPPORTED"}:
        conclusion = "NOT_SUPPORTED"
    else:
        conclusion = "INCONCLUSIVE"
    hypothesis_fields = list(hypothesis[0])
    atomic_write_csv(FINAL_ROOT / "hypothesis_results.csv", hypothesis, hypothesis_fields)
    atomic_write_json(
        FINAL_ROOT / "hypothesis_results.json",
        {
            "status": "PASS",
            "timestamp": utc_timestamp(),
            "conclusion": conclusion,
            "family_signals": family_signals,
            "bootstrap_unit": "paired dataset-budget-seed observation",
            "rows": hypothesis,
        },
    )
    reasoning = (
        "A family is supported only when its pre-registered overall mean paired "
        "robustness gain is positive and its deterministic 95% bootstrap interval "
        "excludes zero. An interval crossing zero is inconclusive."
    )
    atomic_write_text(
        FINAL_ROOT / "hypothesis_results.md",
        "# AOFT Part 2 hypothesis results\n\n"
        + _markdown_table(hypothesis, hypothesis_fields)
        + f"\nConclusion: **{conclusion}**\n\n{reasoning}\n",
    )

    reductions = []
    for family, baseline_method, aoft_method in families:
        baseline_count = EXPECTED_PEFT_PARAMETERS[baseline_method]
        aoft_count = EXPECTED_PEFT_PARAMETERS[aoft_method]
        reductions.append({
            "family": family,
            "baseline_method": baseline_method,
            "aoft_method": aoft_method,
            "baseline_peft_parameters": baseline_count,
            "aoft_peft_parameters": aoft_count,
            "absolute_reduction": baseline_count - aoft_count,
            "percentage_reduction": 100.0 * (baseline_count - aoft_count) / baseline_count,
            "head_parameters_note": "dataset-dependent classification head is reported separately in all_runs.csv",
        })
    atomic_write_json(
        FINAL_ROOT / "parameter_efficiency.json",
        {"status": "PASS", "rows": reductions},
    )
    atomic_write_text(
        FINAL_ROOT / "parameter_efficiency.md",
        "# Parameter efficiency\n\n" + _markdown_table(reductions, list(reductions[0])),
    )

    analysis_lines = ["# Dataset-level analysis", ""]
    for dataset in PART2_DATASETS:
        dataset_rows = [row for row in aggregate if row["dataset"] == dataset]
        at_1000 = [row for row in dataset_rows if row["budget"] == 1000]
        at_50 = [row for row in dataset_rows if row["budget"] == 50]
        reduced = [row for row in dataset_rows if row["budget"] != 1000]
        least_loss = min(
            PART2_METHODS,
            key=lambda method: statistics.mean([
                row["mean_drop"] for row in reduced if row["method"] == method
            ]),
        )
        def dataset_gain(budget, baseline_method, aoft_method):
            baseline = next(
                row["mean_drop"] for row in dataset_rows
                if row["budget"] == budget and row["method"] == baseline_method
            )
            aoft = next(
                row["mean_drop"] for row in dataset_rows
                if row["budget"] == budget and row["method"] == aoft_method
            )
            return baseline - aoft
        lora_gains = {
            budget: dataset_gain(budget, "lora", "lora_aoft")
            for budget in (500, 250, 100, 50)
        }
        adapter_gains = {
            budget: dataset_gain(budget, "adapter", "adapter_aoft_star")
            for budget in (500, 250, 100, 50)
        }
        analysis_lines.extend([
            f"## {dataset} ({get_dataset(dataset).category})",
            "",
            f"- Best at 1000: {METHOD_LABELS[max(at_1000, key=lambda row: row['mean_accuracy'])['method']]}.",
            f"- Best at 50: {METHOD_LABELS[max(at_50, key=lambda row: row['mean_accuracy'])['method']]}.",
            f"- Smallest mean loss across reduced budgets: {METHOD_LABELS[least_loss]}.",
            "- LoRA-family gains at 500/250/100/50: "
            + ", ".join(f"{lora_gains[budget]:.3f}" for budget in (500, 250, 100, 50)) + " points.",
            "- Adapter-family gains at 500/250/100/50: "
            + ", ".join(f"{adapter_gains[budget]:.3f}" for budget in (500, 250, 100, 50)) + " points.",
            f"- AOFT gain grows toward 50 examples: LoRA {lora_gains[50] > lora_gains[500]}; "
            f"Adapter {adapter_gains[50] > adapter_gains[500]}.",
            "",
        ])
    atomic_write_text(FINAL_ROOT / "dataset_analysis.md", "\n".join(analysis_lines))

    figure_validation = generate_figures(rows, aggregate, hypothesis)
    return {
        "status": "PASS",
        "scientific_rows": len(rows),
        "aggregate_rows": len(aggregate),
        "hypothesis": conclusion,
        "family_signals": family_signals,
        "figures": figure_validation,
    }


def generate_figures(
    rows: Sequence[Mapping[str, Any]],
    aggregate: Sequence[Mapping[str, Any]],
    hypothesis: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    budgets = [50, 100, 250, 500, 1000]
    colors = {
        "lora": "#1f77b4",
        "lora_aoft": "#17becf",
        "adapter": "#d62728",
        "adapter_aoft_star": "#ff7f0e",
    }
    files: List[Dict[str, Any]] = []

    def save(name: str, expected_points: int) -> None:
        plt.tight_layout()
        for suffix in ("png", "pdf"):
            path = FINAL_ROOT / f"{name}.{suffix}"
            plt.savefig(path, dpi=300 if suffix == "png" else None, bbox_inches="tight")
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"figure was not written: {path}")
            files.append({
                "path": str(path.relative_to(RESULTS_ROOT)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "expected_data_points": expected_points,
                "status": "PASS",
            })
        plt.close()

    for dataset in PART2_DATASETS:
        plt.figure(figsize=(7.2, 4.8))
        for method in PART2_METHODS:
            selected = sorted(
                [row for row in aggregate if row["dataset"] == dataset and row["method"] == method],
                key=lambda row: row["budget"],
            )
            plt.errorbar(
                [row["budget"] for row in selected],
                [row["mean_accuracy"] for row in selected],
                yerr=[row["std_accuracy"] for row in selected],
                marker="o",
                capsize=3,
                color=colors[method],
                label=METHOD_LABELS[method],
            )
        plt.xscale("log", base=2)
        plt.xticks(budgets, budgets)
        plt.xlabel("Labeled training examples")
        plt.ylabel("Top-1 test accuracy (%)")
        plt.title(f"Low-data accuracy: {dataset}")
        plt.grid(alpha=0.25)
        plt.legend()
        save(f"accuracy_vs_budget_{dataset}", 20)

    plt.figure(figsize=(7.2, 4.8))
    for method in PART2_METHODS:
        means, errors = _mean_std_by_budget(rows, "accuracy_drop", method, budgets)
        plt.errorbar(budgets, means, yerr=errors, marker="o", capsize=3,
                     color=colors[method], label=METHOD_LABELS[method])
    plt.xscale("log", base=2)
    plt.xticks(budgets, budgets)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Labeled training examples")
    plt.ylabel("Accuracy drop from budget 1000 (points)")
    plt.title("Accuracy degradation averaged across datasets")
    plt.grid(alpha=0.25)
    plt.legend()
    save("accuracy_drop_vs_budget", 20)

    plt.figure(figsize=(7.2, 4.8))
    for family, color in (("LoRA", colors["lora"]), ("Adapter", colors["adapter"])):
        selected = sorted(
            [row for row in hypothesis if row["family"] == family and isinstance(row["budget"], int)],
            key=lambda row: row["budget"],
        )
        plt.plot(
            [row["budget"] for row in selected],
            [row["robustness_gain_mean"] for row in selected],
            marker="o", color=color, label=family,
        )
    plt.xscale("log", base=2)
    plt.xticks([50, 100, 250, 500], [50, 100, 250, 500])
    plt.axhline(0, color="black", linewidth=0.9)
    plt.xlabel("Labeled training examples")
    plt.ylabel("AOFT robustness gain (points)")
    plt.title("Paired AOFT low-data robustness gain")
    plt.grid(alpha=0.25)
    plt.legend()
    save("aoft_robustness_gain", 8)

    plt.figure(figsize=(8.2, 4.8))
    x = np.arange(len(PART2_DATASETS))
    width = 0.18
    for index, method in enumerate(PART2_METHODS):
        selected = [
            next(row for row in aggregate
                 if row["dataset"] == dataset and row["budget"] == 50 and row["method"] == method)
            for dataset in PART2_DATASETS
        ]
        plt.bar(
            x + (index - 1.5) * width,
            [row["mean_accuracy"] for row in selected],
            width,
            yerr=[row["std_accuracy"] for row in selected],
            capsize=3,
            color=colors[method],
            label=METHOD_LABELS[method],
        )
    plt.xticks(x, PART2_DATASETS)
    plt.ylabel("Top-1 test accuracy (%)")
    plt.title("Accuracy with 50 labeled examples")
    plt.legend(ncol=2)
    plt.grid(axis="y", alpha=0.25)
    save("accuracy_at_50_samples", 12)

    plt.figure(figsize=(6.8, 4.6))
    labels = [METHOD_LABELS[method] for method in PART2_METHODS]
    counts = [EXPECTED_PEFT_PARAMETERS[method] for method in PART2_METHODS]
    plt.bar(labels, counts, color=[colors[method] for method in PART2_METHODS])
    plt.ylabel("PEFT-only trainable parameters")
    plt.title("Part 2 parameter counts")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.25)
    save("parameter_count_comparison_part2", 4)

    plt.figure(figsize=(7.2, 4.8))
    for method in PART2_METHODS:
        means, errors = [], []
        for budget in budgets:
            values = [
                row["accuracy_retention_percent"] for row in rows
                if row["method"] == method and row["budget"] == budget
            ]
            means.append(statistics.mean(values))
            errors.append(statistics.stdev(values))
        plt.errorbar(budgets, means, yerr=errors, marker="o", capsize=3,
                     color=colors[method], label=METHOD_LABELS[method])
    plt.xscale("log", base=2)
    plt.xticks(budgets, budgets)
    plt.axhline(100, color="black", linewidth=0.8)
    plt.xlabel("Labeled training examples")
    plt.ylabel("Accuracy retention (%)")
    plt.title("Accuracy retention averaged across datasets")
    plt.grid(alpha=0.25)
    plt.legend()
    save("accuracy_retention_vs_budget", 20)

    payload = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "source": "canonical all_runs and aggregate_results tables",
        "nan_or_inf": False,
        "pilot_values_included": False,
        "error_bars": "sample standard deviation across seeds",
        "files": files,
    }
    atomic_write_json(FINAL_ROOT / "figure_validation.json", payload)
    return payload


REPORT_FIGURES_ROOT = RESULTS_ROOT.parent / "report_figures"
# Same colours as the Part-1 figures so each method keeps one colour across the report.
REPORT_METHOD_COLORS = {
    "lora": "#4C78A8",
    "lora_aoft": "#F58518",
    "adapter": "#54A24B",
    "adapter_aoft_star": "#E45756",
}
DROP_ERROR_BARS = (
    "sample standard deviation over 9 dataset x seed observations "
    "(3 datasets x 3 seeds) per method and budget"
)
GAIN_INTERVALS = (
    "stored 95% deterministic bootstrap interval from hypothesis_results.json "
    "(9 paired dataset-seed observations per budget)"
)


def _mean_std_by_budget(
    rows: Sequence[Mapping[str, Any]], field: str, method: str, budgets: Sequence[int]
) -> Tuple[List[float], List[float]]:
    means, errors = [], []
    for budget in budgets:
        values = [
            row[field] for row in rows
            if row["method"] == method and row["budget"] == budget
        ]
        means.append(statistics.mean(values))
        errors.append(statistics.stdev(values))
    return means, errors


def generate_report_figures() -> Dict[str, Any]:
    """Redraw the two main-report Part-2 figures from the frozen result tables.

    Reads all_runs.json and hypothesis_results.json without modifying them and
    writes only to REPORT_FIGURES_ROOT, so results/part2 stays byte-identical.
    """

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs_path = FINAL_ROOT / "all_runs.json"
    hypothesis_path = FINAL_ROOT / "hypothesis_results.json"
    rows = json.loads(runs_path.read_text(encoding="utf-8"))["rows"]
    hypothesis = json.loads(hypothesis_path.read_text(encoding="utf-8"))["rows"]
    if len(rows) != len(PART2_DATASETS) * len(BUDGETS) * len(PART2_METHODS) * len(TRAINING_SEEDS):
        raise RuntimeError(f"unexpected Part 2 row count: {len(rows)}")
    REPORT_FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    budgets = [50, 100, 250, 500, 1000]
    records: List[Dict[str, Any]] = []

    def save(name: str, description: str, plotted: Mapping[str, Any]) -> None:
        plt.tight_layout()
        outputs = []
        for suffix in ("png", "pdf"):
            path = REPORT_FIGURES_ROOT / f"{name}.{suffix}"
            metadata = (
                {"Description": description} if suffix == "png"
                else {"Subject": description}
            )
            plt.savefig(
                path, dpi=300 if suffix == "png" else None,
                bbox_inches="tight", metadata=metadata,
            )
            outputs.append({
                "path": str(path.relative_to(RESULTS_ROOT.parent.parent)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            })
        plt.close()
        records.append({
            "figure": name, "caption_note": description,
            "files": outputs, "plotted_values": plotted,
        })

    plt.figure(figsize=(7.2, 4.8))
    drop_values: Dict[str, Any] = {}
    for method in PART2_METHODS:
        means, errors = _mean_std_by_budget(rows, "accuracy_drop", method, budgets)
        plt.errorbar(budgets, means, yerr=errors, marker="o", capsize=3,
                     color=REPORT_METHOD_COLORS[method], label=METHOD_LABELS[method])
        drop_values[method] = {
            str(budget): {"mean_drop": mean, "std_drop": error}
            for budget, mean, error in zip(budgets, means, errors)
        }
    plt.xscale("log", base=2)
    plt.xticks(budgets, budgets)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Labeled training examples")
    plt.ylabel("Accuracy drop from budget 1000 (points)")
    plt.title("Accuracy degradation averaged across datasets")
    plt.grid(alpha=0.25)
    plt.legend()
    save("accuracy_drop_vs_budget", f"Error bars: {DROP_ERROR_BARS}.", drop_values)

    plt.figure(figsize=(7.2, 4.8))
    gain_values: Dict[str, Any] = {}
    families = (
        ("LoRA", "lora_aoft", "LoRA+AOFT − LoRA", 0.96),
        ("Adapter", "adapter_aoft_star", "Adapter+AOFT* − Adapter", 1.04),
    )
    for family, aoft_method, label, dodge in families:
        selected = sorted(
            [row for row in hypothesis if row["family"] == family and isinstance(row["budget"], int)],
            key=lambda row: row["budget"],
        )
        overall = next(
            row for row in hypothesis
            if row["family"] == family and row["scope"] == "overall_reduced_budgets"
        )
        x = [row["budget"] * dodge for row in selected]
        y = [row["robustness_gain_mean"] for row in selected]
        yerr = [
            [row["robustness_gain_mean"] - row["bootstrap_ci_low"] for row in selected],
            [row["bootstrap_ci_high"] - row["robustness_gain_mean"] for row in selected],
        ]
        plt.errorbar(
            x, y, yerr=yerr, marker="o", capsize=3,
            color=REPORT_METHOD_COLORS[aoft_method],
            label=(
                f"{label} (overall {overall['robustness_gain_mean']:+.2f}, "
                f"95% CI [{overall['bootstrap_ci_low']:+.2f}, {overall['bootstrap_ci_high']:+.2f}])"
            ),
        )
        gain_values[label] = {
            "per_budget": {
                str(row["budget"]): {
                    "gain": row["robustness_gain_mean"],
                    "ci_low": row["bootstrap_ci_low"],
                    "ci_high": row["bootstrap_ci_high"],
                }
                for row in selected
            },
            "overall": {
                "gain": overall["robustness_gain_mean"],
                "ci_low": overall["bootstrap_ci_low"],
                "ci_high": overall["bootstrap_ci_high"],
            },
        }
    plt.xscale("log", base=2)
    plt.xticks([50, 100, 250, 500], [50, 100, 250, 500])
    plt.axhline(0, color="black", linewidth=1.0)
    plt.xlabel("Labeled training examples")
    plt.ylabel("AOFT robustness gain (points)")
    plt.title("Paired AOFT low-data robustness gain")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    save(
        "aoft_robustness_gain",
        f"Points: paired robustness gain (baseline drop − AOFT drop); "
        f"whiskers: {GAIN_INTERVALS}. Points are offset horizontally for legibility.",
        gain_values,
    )

    payload = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "palette": REPORT_METHOD_COLORS,
        "sources": [
            {
                "path": str(path.relative_to(RESULTS_ROOT.parent.parent)),
                "sha256": sha256_file(path),
            }
            for path in (runs_path, hypothesis_path)
        ],
        "figures": records,
    }
    atomic_write_json(REPORT_FIGURES_ROOT / "figure_validation.json", payload)
    return payload


def _primary_checkpoint(dataset: str, budget: int, method: str) -> Path:
    run_dir = RUNS_ROOT / dataset / f"budget_{budget}" / method / "seed_42"
    checkpoint = run_dir / "trainable_checkpoint.pt"
    if checkpoint.is_file():
        return checkpoint
    final_path = run_dir / "final_result.json"
    if final_path.is_file():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        part1_dir = final.get("part1_run_dir")
        if part1_dir:
            candidate = Path(part1_dir) / "trainable_checkpoint.pt"
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"primary-seed checkpoint unavailable for {dataset}/{budget}/{method}")


def _projection_matrices(
    method: str, state: Mapping[str, torch.Tensor]
) -> List[Tuple[str, str, torch.Tensor]]:
    from model.table2_layers import ao_matrix

    matrices: List[Tuple[str, str, torch.Tensor]] = []
    if method == "lora":
        for name, tensor in state.items():
            if name.endswith(".lora_A"):
                matrices.append((name, "down", tensor.detach().float().T.contiguous()))
            elif name.endswith(".lora_B"):
                matrices.append((name, "up", tensor.detach().float().contiguous()))
    elif method == "adapter":
        for name, tensor in state.items():
            if name.endswith(".down.weight"):
                matrices.append((name, "down", tensor.detach().float().T.contiguous()))
            elif name.endswith(".up.weight"):
                matrices.append((name, "up", tensor.detach().float().contiguous()))
    else:
        for name in sorted(state):
            if not name.endswith(".q_down"):
                continue
            prefix = name[:-len(".q_down")]
            down = ao_matrix(
                state[prefix + ".q_down0"].detach().float(),
                state[prefix + ".q_down"].detach().float(),
                8,
            )
            scale = state.get(prefix + ".lambda_scale")
            if scale is not None:
                down = down * scale.detach().float().unsqueeze(0)
            up = ao_matrix(
                state[prefix + ".q_up0"].detach().float(),
                state[prefix + ".q_up"].detach().float(),
                8,
            )
            matrices.append((prefix + ".generated_down", "down", down.contiguous()))
            matrices.append((prefix + ".generated_up", "up", up.contiguous()))
    if not matrices:
        raise RuntimeError(f"no projection matrices extracted for {method}")
    for name, _, matrix in matrices:
        if matrix.ndim != 2 or matrix.shape[1] != 8:
            raise RuntimeError(f"projection {name} is not canonical D x r: {tuple(matrix.shape)}")
        if not bool(torch.isfinite(matrix).all().item()):
            raise FloatingPointError(f"projection {name} contains non-finite entries")
    return matrices


def _matrix_angle_values(matrix: torch.Tensor) -> Tuple[List[float], int]:
    norms = torch.linalg.vector_norm(matrix, dim=0)
    angles: List[float] = []
    excluded = 0
    for first in range(matrix.shape[1]):
        for second in range(first + 1, matrix.shape[1]):
            denominator = float(norms[first] * norms[second])
            if not math.isfinite(denominator) or denominator <= 1e-12:
                excluded += 1
                continue
            cosine = float(torch.dot(matrix[:, first], matrix[:, second]) / denominator)
            cosine = min(1.0, max(-1.0, cosine))
            angles.append(math.degrees(math.acos(cosine)))
    return angles, excluded


def analyze_orthogonality() -> Dict[str, Any]:
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    angle_rows: List[Dict[str, Any]] = []
    norm_rows: List[Dict[str, Any]] = []
    for dataset in PART2_DATASETS:
        for budget in BUDGETS:
            for method in PART2_METHODS:
                checkpoint = _primary_checkpoint(dataset, budget, method)
                bundle = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
                state = bundle.get("trainable_state")
                if not isinstance(state, dict):
                    raise RuntimeError(f"checkpoint has no trainable state: {checkpoint}")
                matrices = _projection_matrices(method, state)
                for projection in ("down", "up", "all"):
                    selected = [
                        (name, kind, matrix) for name, kind, matrix in matrices
                        if projection == "all" or kind == projection
                    ]
                    angles: List[float] = []
                    excluded = 0
                    frobenius = []
                    spectral = []
                    for _, _, matrix in selected:
                        values, skipped = _matrix_angle_values(matrix)
                        angles.extend(values)
                        excluded += skipped
                        frobenius.append(float(torch.linalg.matrix_norm(matrix, ord="fro")))
                        spectral.append(float(torch.linalg.matrix_norm(matrix, ord=2)))
                    if not angles or not all(math.isfinite(value) for value in angles + frobenius + spectral):
                        raise RuntimeError(
                            f"invalid orthogonality statistics for {dataset}/{budget}/{method}/{projection}"
                        )
                    deviations = [abs(value - 90.0) for value in angles]
                    angle_rows.append({
                        "dataset": dataset,
                        "category": get_dataset(dataset).category,
                        "budget": budget,
                        "method": method,
                        "seed": 42,
                        "projection": projection,
                        "matrices": len(selected),
                        "angle_pairs": len(angles),
                        "zero_norm_pairs_excluded": excluded,
                        "mean_angle_degrees": statistics.mean(angles),
                        "median_angle_degrees": statistics.median(angles),
                        "std_angle_degrees": statistics.stdev(angles) if len(angles) > 1 else 0.0,
                        "mean_absolute_deviation_from_90": statistics.mean(deviations),
                        "median_absolute_deviation_from_90": statistics.median(deviations),
                        "fraction_within_5_degrees": sum(value <= 5.0 for value in deviations) / len(deviations),
                        "fraction_within_10_degrees": sum(value <= 10.0 for value in deviations) / len(deviations),
                        "checkpoint": str(checkpoint),
                    })
                    norm_rows.append({
                        "dataset": dataset,
                        "category": get_dataset(dataset).category,
                        "budget": budget,
                        "method": method,
                        "seed": 42,
                        "projection": projection,
                        "matrices": len(selected),
                        "mean_frobenius_norm": statistics.mean(frobenius),
                        "median_frobenius_norm": statistics.median(frobenius),
                        "std_frobenius_norm": statistics.stdev(frobenius) if len(frobenius) > 1 else 0.0,
                        "mean_spectral_norm": statistics.mean(spectral),
                        "median_spectral_norm": statistics.median(spectral),
                        "std_spectral_norm": statistics.stdev(spectral) if len(spectral) > 1 else 0.0,
                        "checkpoint": str(checkpoint),
                    })
    ORTHOGONALITY_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(
        ORTHOGONALITY_ROOT / "angle_summary.csv", angle_rows, list(angle_rows[0])
    )
    atomic_write_json(
        ORTHOGONALITY_ROOT / "angle_summary.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "rows": angle_rows},
    )
    atomic_write_csv(
        ORTHOGONALITY_ROOT / "norm_summary.csv", norm_rows, list(norm_rows[0])
    )
    atomic_write_json(
        ORTHOGONALITY_ROOT / "norm_summary.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "rows": norm_rows},
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    budgets = [50, 100, 250, 500, 1000]
    for metric, ylabel, filename, source_rows in (
        (
            "mean_absolute_deviation_from_90",
            "Mean absolute angle deviation from 90°",
            "angle_deviation_vs_budget",
            angle_rows,
        ),
        (
            "mean_frobenius_norm",
            "Mean projection Frobenius norm",
            "projection_norm_vs_budget",
            norm_rows,
        ),
    ):
        plt.figure(figsize=(7.2, 4.8))
        for method in PART2_METHODS:
            values = []
            for budget in budgets:
                group = [
                    row[metric] for row in source_rows
                    if row["projection"] == "all"
                    and row["method"] == method
                    and row["budget"] == budget
                ]
                values.append(statistics.mean(group))
            plt.plot(budgets, values, marker="o", label=METHOD_LABELS[method])
        plt.xscale("log", base=2)
        plt.xticks(budgets, budgets)
        plt.xlabel("Labeled training examples")
        plt.ylabel(ylabel)
        plt.title("Primary-seed learned projection analysis")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        for suffix in ("png", "pdf"):
            path = FINAL_ROOT / f"{filename}.{suffix}"
            plt.savefig(path, dpi=300 if suffix == "png" else None, bbox_inches="tight")
            files.append({
                "path": str(path.relative_to(RESULTS_ROOT)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "status": "PASS",
            })
        plt.close()
    payload = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "primary_seed": 42,
        "settings_analyzed": 60,
        "angle_rows": len(angle_rows),
        "norm_rows": len(norm_rows),
        "files": files,
    }
    atomic_write_json(ORTHOGONALITY_ROOT / "validation.json", payload)
    return payload



def independent_consistency_audit() -> Dict[str, Any]:
    raw = collect_all_runs(require_complete=True)
    saved_rows = json.loads(
        (FINAL_ROOT / "aggregate_results.json").read_text(encoding="utf-8")
    )["rows"]
    saved = {
        (row["dataset"], int(row["budget"]), row["method"]): row
        for row in saved_rows
    }
    errors = []
    expected_keys = {
        (dataset, budget, method)
        for dataset in PART2_DATASETS
        for budget in BUDGETS
        for method in PART2_METHODS
    }
    if set(saved) != expected_keys:
        errors.append("aggregate key set mismatch")
    for key in sorted(expected_keys):
        group = [
            row for row in raw
            if (row["dataset"], row["budget"], row["method"]) == key
        ]
        recomputed = {
            "mean_accuracy": mean_std([row["accuracy"] for row in group])[0],
            "std_accuracy": mean_std([row["accuracy"] for row in group])[1],
            "mean_drop": mean_std([row["accuracy_drop"] for row in group])[0],
            "std_drop": mean_std([row["accuracy_drop"] for row in group])[1],
            "mean_retention": mean_std(
                [row["accuracy_retention_percent"] for row in group]
            )[0],
            "std_retention": mean_std(
                [row["accuracy_retention_percent"] for row in group]
            )[1],
        }
        for field, expected in recomputed.items():
            actual = float(saved[key][field])
            if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
                errors.append(f"{key} {field} mismatch")
        if int(saved[key]["n_seeds"]) != 3:
            errors.append(f"{key} seed count mismatch")
        if int(saved[key]["PEFT_parameters"]) != EXPECTED_PEFT_PARAMETERS[key[2]]:
            errors.append(f"{key} PEFT count mismatch")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "timestamp": utc_timestamp(),
        "raw_rows": len(raw),
        "aggregate_rows": len(saved),
        "unique_scientific_keys": len({
            (row["dataset"], row["budget"], row["method"], row["seed"])
            for row in raw
        }),
        "recomputed_fields": [
            "mean_accuracy", "std_accuracy", "mean_drop", "std_drop",
            "mean_retention", "std_retention", "n_seeds", "PEFT_parameters",
        ],
        "errors": errors,
    }
    atomic_write_json(FINAL_ROOT / "self_consistency_audit.json", payload)
    if errors:
        raise RuntimeError("self-consistency audit failed: " + "; ".join(errors[:8]))
    return payload


def write_human_summaries() -> Dict[str, Any]:
    rows = collect_all_runs(require_complete=True)
    hypothesis = json.loads(
        (FINAL_ROOT / "hypothesis_results.json").read_text(encoding="utf-8")
    )
    overall = {
        row["family"]: row for row in hypothesis["rows"]
        if row["scope"] == "overall_reduced_budgets"
    }
    at_50 = {
        row["family"]: row for row in hypothesis["rows"]
        if row["scope"] == "budget_50"
    }
    lora_reduction = 100.0 * (
        EXPECTED_PEFT_PARAMETERS["lora"] - EXPECTED_PEFT_PARAMETERS["lora_aoft"]
    ) / EXPECTED_PEFT_PARAMETERS["lora"]
    adapter_reduction = 100.0 * (
        EXPECTED_PEFT_PARAMETERS["adapter"]
        - EXPECTED_PEFT_PARAMETERS["adapter_aoft_star"]
    ) / EXPECTED_PEFT_PARAMETERS["adapter"]
    summary = [
        "# AOFT Part 2 execution summary",
        "",
        "## Research question and hypothesis",
        "",
        "Does approximately orthogonal fine-tuning retain more accuracy as labeled",
        "VTAB data decreases from 1000 to 50 examples? The frozen hypothesis predicts",
        "smaller drops for LoRA+AOFT and Adapter+AOFT* than paired vanilla baselines.",
        "",
        "## Design",
        "",
        "DTD, EuroSAT, and CLEVR-count represent natural, specialized, and structured",
        "tasks. The matrix is 3 datasets x 5 budgets x 4 methods x 3 seeds = 180",
        "observations. Class-aware subsets are deterministic nested prefixes using seed",
        "20260830. Accepted Part 1 hyperparameters, preprocessing, checkpoint, method",
        "definitions, 100 epochs, AdamW, cosine scheduling, and warmup are frozen.",
        "",
        "## Main results",
        "",
        f"The pre-registered conclusion is **{hypothesis['conclusion']}**.",
        "",
        f"- LoRA overall paired robustness gain: {overall['LoRA']['robustness_gain_mean']:.3f} points "
        f"(95% CI {overall['LoRA']['bootstrap_ci_low']:.3f} to {overall['LoRA']['bootstrap_ci_high']:.3f}).",
        f"- Adapter overall paired robustness gain: {overall['Adapter']['robustness_gain_mean']:.3f} points "
        f"(95% CI {overall['Adapter']['bootstrap_ci_low']:.3f} to {overall['Adapter']['bootstrap_ci_high']:.3f}).",
        f"- At 50 examples: LoRA gain {at_50['LoRA']['robustness_gain_mean']:.3f}; "
        f"Adapter gain {at_50['Adapter']['robustness_gain_mean']:.3f} points.",
        f"- PEFT reductions: LoRA to LoRA+AOFT {lora_reduction:.2f}%; "
        f"Adapter to Adapter+AOFT* {adapter_reduction:.2f}%.",
        "",
        "Positive gain means AOFT loses less accuracy. Intervals crossing zero are",
        "reported as inconclusive. Accuracy uses mean and sample SD over three seeds;",
        "paired gains use a deterministic 10,000-replicate bootstrap.",
        "",
        "## Orthogonality, safeguards, and limitations",
        "",
        "Primary-seed learned down/up projections were summarized by pairwise column",
        "angles and Frobenius/spectral norms without selection. Hyperparameters and",
        "subsets were frozen before test access. Twelve exactly identical Part 1 cells",
        "were reused; every new configuration has one exclusive test claim. Pilots never",
        "opened test data. Limitations are three tasks, three seeds, and intentionally",
        "unretuned low-budget hyperparameters; projection statistics are descriptive.",
        "",
    ]
    atomic_write_text(FINAL_ROOT / "execution_summary.md", "\n".join(summary))
    notes = [
        "# AOFT Part 2 presentation notes",
        "",
        "- Question: Does AOFT retain accuracy better as labels fall from 1000 to 50?",
        "- Matrix: 3 datasets x 5 budgets x 4 methods x 3 seeds = 180.",
        f"- Conclusion: **{hypothesis['conclusion']}**.",
        f"- LoRA overall/50-sample gains: {overall['LoRA']['robustness_gain_mean']:.2f} / "
        f"{at_50['LoRA']['robustness_gain_mean']:.2f} points.",
        f"- Adapter overall/50-sample gains: {overall['Adapter']['robustness_gain_mean']:.2f} / "
        f"{at_50['Adapter']['robustness_gain_mean']:.2f} points.",
        "- First figure: accuracy_vs_budget_dtd.png (then EuroSAT and CLEVR-count).",
        "- Robustness figure: aoft_robustness_gain.png.",
        "- Efficiency figure: parameter_count_comparison_part2.png.",
        "- Limitations: three tasks; three seeds; frozen 1k hyperparameters.",
        "",
        "Likely questions:",
        "",
        "1. Test used for tuning? No; no Part 2 validation/tuning loop exists.",
        "2. Why reuse 12 cells? Data order, seed, model, schedule, and configs are exact.",
        "3. Positive gain? AOFT has a smaller paired drop from its own 1000 baseline.",
        "",
    ]
    atomic_write_text(FINAL_ROOT / "PRESENTATION_NOTES.md", "\n".join(notes))
    return {"status": "PASS", "hypothesis": hypothesis["conclusion"]}


def final_validation() -> Dict[str, Any]:
    raw = collect_all_runs(require_complete=True)
    consistency = independent_consistency_audit()
    write_human_summaries()
    access_rows = [
        json.loads(line)
        for line in TEST_ACCESS_LOG.read_text(encoding="utf-8").splitlines()
    ]
    opened = [
        row["final_configuration_hash"] for row in access_rows
        if row.get("event") == "dataset_open"
    ]
    completed = [
        row["final_configuration_hash"] for row in access_rows
        if row.get("event") == "evaluation_complete"
    ]
    pilot_hashes = {
        json.loads(path.read_text(encoding="utf-8"))["configuration_hash"]
        for path in (RUNS_ROOT / "pilot").glob("**/training_result.json")
    }
    test_audit = {
        "status": "PASS",
        "new_configurations_tested": len(opened),
        "part1_results_reused": sum(row["reused_from_part1"] for row in raw),
        "tuning_test_accesses": 0,
        "duplicate_test_accesses": len(opened) - len(set(opened)),
        "configurations_with_more_than_one_test_access": len(opened) - len(set(opened)),
        "evaluation_completions": len(completed),
        "pilot_test_accesses": sum(value in pilot_hashes for value in opened),
    }
    if not (
        len(opened) == len(set(opened)) == len(completed) == 168
        and set(opened) == set(completed)
        and test_audit["part1_results_reused"] == 12
        and test_audit["pilot_test_accesses"] == 0
    ):
        test_audit["status"] = "FAIL"
        raise RuntimeError(f"test-access audit failed: {test_audit}")
    atomic_write_json(FINAL_ROOT / "test_access_audit.json", test_audit)

    repo = Path(__file__).resolve().parents[1]
    part1_diff = subprocess.check_output(
        [
            "git", "diff", "--name-only", PART1_BASE_COMMIT, "--",
            "results/part1", "scripts/part1_config.py", "scripts/part1_data.py",
            "scripts/part1_train.py", "scripts/part1_evaluate.py", "model",
        ],
        cwd=repo,
        text=True,
    ).splitlines()
    if part1_diff:
        raise RuntimeError(f"frozen Part 1 tracked files changed: {part1_diff}")
    cpu = json.loads((RESULTS_ROOT / "cpu_tests.json").read_text(encoding="utf-8"))
    subset = json.loads(SUBSET_MANIFEST_PATH.read_text(encoding="utf-8"))
    figures = json.loads((FINAL_ROOT / "figure_validation.json").read_text(encoding="utf-8"))
    orth = json.loads((ORTHOGONALITY_ROOT / "validation.json").read_text(encoding="utf-8"))
    hypothesis = json.loads((FINAL_ROOT / "hypothesis_results.json").read_text(encoding="utf-8"))
    validation = {
        "timestamp": utc_timestamp(),
        "datasets": "3 / 3",
        "budgets": "5 / 5",
        "methods": "4 / 4",
        "experiment_settings": "60 / 60",
        "scientific_seed_level_rows": "180 / 180",
        "primary_seed": "complete",
        "additional_seeds": "complete",
        "failed_required_runs": 0,
        "subset_validation": subset["status"],
        "test_leakage": test_audit["status"],
        "cpu_tests": cpu["status"],
        "part1_regression": "PASS",
        "self_consistency": consistency["status"],
        "manifest": "PASS",
        "figures": figures["status"],
        "hypothesis_result": hypothesis["conclusion"],
        "orthogonality_analysis": orth["status"],
        "overall": "PASS",
    }
    atomic_write_json(FINAL_ROOT / "final_validation.json", validation)
    important = [
        RESULTS_ROOT / "experimental_protocol.json",
        RESULTS_ROOT / "frozen_part1_hyperparameters.json",
        RESULTS_ROOT / "subset_manifest.json",
        RESULTS_ROOT / "subset_manifest.csv",
        RESULTS_ROOT / "class_coverage.json",
        RESULTS_ROOT / "part1_reuse_audit.json",
        RESULTS_ROOT / "cpu_tests.json",
        RESULTS_ROOT / "state.json",
        RESULTS_ROOT / "events.jsonl",
        RESULTS_ROOT / "corrections_log.jsonl",
        RESULTS_ROOT / "test_access_log.jsonl",
        RESULTS_ROOT / "primary_validation.json",
        RESULTS_ROOT / "full_run_validation.json",
        ORTHOGONALITY_ROOT / "angle_summary.csv",
        ORTHOGONALITY_ROOT / "angle_summary.json",
        ORTHOGONALITY_ROOT / "norm_summary.csv",
        ORTHOGONALITY_ROOT / "norm_summary.json",
        ORTHOGONALITY_ROOT / "validation.json",
    ]
    important.extend(
        path for path in FINAL_ROOT.iterdir()
        if path.is_file() and path.name != "manifest.json"
    )
    entries = []
    for path in sorted(set(important)):
        if not path.is_file():
            raise FileNotFoundError(path)
        entries.append({
            "path": str(path.relative_to(repo)),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        })
    manifest = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "entry_count": len(entries),
        "entries": entries,
    }
    atomic_write_json(FINAL_ROOT / "manifest.json", manifest)
    if any(sha256_file(repo / row["path"]) != row["sha256"] for row in entries):
        raise RuntimeError("manifest verification failed")
    return {
        "status": "PASS",
        "final_validation": validation,
        "manifest_entries": len(entries),
        "test_access_audit": test_audit,
    }



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--orthogonality", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--report-figures", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.aggregate:
        print(json.dumps(aggregate_results(), indent=2, sort_keys=True))
        return 0
    if args.orthogonality:
        print(json.dumps(analyze_orthogonality(), indent=2, sort_keys=True))
        return 0
    if args.finalize:
        print(json.dumps(final_validation(), indent=2, sort_keys=True))
        return 0
    if args.report_figures:
        print(json.dumps(generate_report_figures(), indent=2, sort_keys=True))
        return 0
    if args.config is None or args.checkpoint is None:
        parser.error("--config and --checkpoint are required for final evaluation")
    try:
        print(json.dumps(final_evaluation(args.config, args.checkpoint), sort_keys=True))
        return 0
    except Exception as error:
        try:
            raw = json.loads(args.config.read_text(encoding="utf-8"))
            output_dir = Path(raw["output_dir"])
            atomic_write_json(
                output_dir / "evaluation_exit_status.json",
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

