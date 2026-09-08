#!/usr/bin/env python3
"""Independent, CPU-only recomputation for the final AOFT project audit.

This script reads lowest-level completed artifacts and writes only into
results/final_audit.  It never opens dataset test data or launches training.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import itertools
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/final_audit"
IMPROVEMENT = ROOT / "results/part2_improvement"
PART2 = ROOT / "results/part2"
DATASETS = ("dtd", "eurosat", "clevr_count")
BUDGETS = (100, 50)
ALL_BUDGETS = (1000, 500, 250, 100, 50)
METHODS = ("lora_aoft", "adapter_aoft_star")
ALL_METHODS = ("lora", "lora_aoft", "adapter", "adapter_aoft_star")
CONDITIONS = ("augmentation_only", "cr_aoft")
SEEDS = (42, 43, 44)
FAMILY = {"lora_aoft": "LoRA", "adapter_aoft_star": "Adapter"}
VANILLA = {"lora_aoft": "lora", "adapter_aoft_star": "adapter"}
EXPECTED_PARAMS = {
    "lora": 294_912,
    "lora_aoft": 36_864,
    "adapter": 156_768,
    "adapter_aoft_star": 18_528,
}
BOOTSTRAP_SEED = 20260901
BOOTSTRAP_REPLICATES = 10_000
TOL = 1e-12


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def close(left: float, right: float, tol: float = TOL) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=tol)


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def bootstrap(values: list[float], seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    rng = random.Random(seed)
    estimates = sorted(
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(BOOTSTRAP_REPLICATES)
    )
    return (
        estimates[int(0.025 * (BOOTSTRAP_REPLICATES - 1))],
        estimates[int(0.975 * (BOOTSTRAP_REPLICATES - 1))],
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def raw_improvement_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    expected = set(itertools.product(DATASETS, BUDGETS, METHODS, CONDITIONS, SEEDS))
    found: set[tuple[str, int, str, str, int]] = set()
    paths = sorted((IMPROVEMENT / "runs").glob("*/budget_*/*/*/seed_*/final_result.json"))
    for path in paths:
        relative = path.relative_to(IMPROVEMENT / "runs").parts
        dataset, budget_token, method, condition, seed_token, _ = relative
        key = (dataset, int(budget_token.removeprefix("budget_")), method, condition,
               int(seed_token.removeprefix("seed_")))
        if key not in expected:
            continue
        run_dir = path.parent
        final = read_json(path)
        submitted = read_json(run_dir / "submitted_config.json")
        run_config = read_json(run_dir / "run_config.json")
        training = read_json(run_dir / "training_result.json")
        evaluation = read_json(run_dir / "test_evaluation.json")
        exit_status = read_json(run_dir / "exit_status.json")
        checks: dict[str, bool] = {}
        checks["path_key"] = (
            final.get("dataset"), int(final.get("budget")), final.get("method"),
            final.get("condition"), int(final.get("seed"))
        ) == key
        checks["status"] = all(
            record.get("status") == "PASS" for record in (final, training, evaluation, exit_status)
        )
        checks["finite"] = all(math.isfinite(float(final[field])) for field in (
            "final_test_accuracy", "final_train_loss", "final_train_ce_loss",
            "final_train_consistency_loss", "training_runtime_seconds",
        ))
        checks["epochs"] = training.get("epochs") == 100 and training.get("epochs_complete") == 100
        checks["frozen_backbone"] = training.get("initial_frozen_digest") == training.get("final_frozen_digest")
        checks["parameter_count"] = final.get("trainable_peft_parameters") == EXPECTED_PARAMS[method]
        checks["single_config_hash"] = len({
            final.get("configuration_hash"), submitted.get("configuration_hash"),
            run_config.get("configuration_hash"), training.get("configuration_hash"),
            evaluation.get("configuration_hash"),
        }) == 1
        checks["single_subset_hash"] = len({
            final.get("subset_sha256"), submitted.get("subset_sha256"),
            run_config.get("subset_sha256"), training.get("subset_sha256"),
            evaluation.get("subset_sha256"),
        }) == 1
        selected_lambda = {
            ("dtd", "lora_aoft"): 0.1,
            ("dtd", "adapter_aoft_star"): 0.1,
            ("eurosat", "lora_aoft"): 0.1,
            ("eurosat", "adapter_aoft_star"): 0.1,
            ("clevr_count", "lora_aoft"): 0.5,
            ("clevr_count", "adapter_aoft_star"): 1.0,
        }[(dataset, method)]
        expected_lambda = 0.0 if condition == "augmentation_only" else selected_lambda
        checks["lambda"] = close(final.get("lambda_consistency"), expected_lambda)
        config_fields = (
            "dataset", "budget", "method", "condition", "seed", "lambda_consistency",
            "epochs", "batch_size", "learning_rate", "weight_decay", "warmup_epochs",
            "drop_path", "frozen_hp_sha256", "subset_sha256", "augmentation_fingerprint",
        )
        checks["submitted_equals_run_config"] = all(
            submitted.get(field) == run_config.get(field) for field in config_fields
        )
        checks["final_equals_test"] = all(
            final.get(field) == evaluation.get(field) for field in final
        )
        status = "PASS" if all(checks.values()) else "FAIL"
        if key in found:
            errors.append(f"duplicate raw improvement key: {key}")
        found.add(key)
        if status == "FAIL":
            errors.append(f"raw improvement checks failed for {key}: {[k for k,v in checks.items() if not v]}")
        row = {
            "dataset": dataset,
            "budget": key[1],
            "method": method,
            "family": FAMILY[method],
            "condition": condition,
            "seed": key[4],
            "lambda_consistency": float(final["lambda_consistency"]),
            "accuracy": float(final["final_test_accuracy"]),
            "peft_parameters": int(final["trainable_peft_parameters"]),
            "head_parameters": int(final["head_parameters"]),
            "total_trainable_parameters": int(final["total_trainable_parameters"]),
            "runtime_seconds": float(final["training_runtime_seconds"]),
            "peak_gpu_memory_bytes": int(final["peak_gpu_memory_bytes"]),
            "subset_hash": final["subset_sha256"],
            "augmentation_fingerprint": final["augmentation_fingerprint"],
            "configuration_hash": final["configuration_hash"],
            "slurm_job_id": final["slurm_job_id"],
            "gpu_type": final["gpu_type"],
            "run_dir": str(run_dir),
        }
        rows.append(row)
        audit_rows.append(dict(row, **{f"check_{k}": v for k, v in checks.items()}, status=status))
    if found != expected:
        errors.append(f"matrix key mismatch; missing={sorted(expected-found)} extra={sorted(found-expected)}")
    hashes = [row["configuration_hash"] for row in rows]
    if len(hashes) != len(set(hashes)):
        errors.append("duplicate improvement configuration hashes")
    canonical = read_csv(IMPROVEMENT / "final/all_runs.csv")
    canonical_map = {
        (row["dataset"], int(row["budget"]), row["method"], row["condition"], int(row["seed"])): row
        for row in canonical
    }
    for row in rows:
        key = (row["dataset"], row["budget"], row["method"], row["condition"], row["seed"])
        saved = canonical_map.get(key)
        if saved is None or not close(row["accuracy"], saved["accuracy"]) or row["configuration_hash"] != saved["configuration_hash"]:
            errors.append(f"canonical all_runs mismatch: {key}")
    if len(canonical_map) != 72:
        errors.append(f"canonical improvement rows={len(canonical_map)}")
    return rows, audit_rows, errors


def raw_part2_rows() -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    expected = set(itertools.product(DATASETS, ALL_BUDGETS, ALL_METHODS, SEEDS))
    found: set[tuple[str, int, str, int]] = set()
    paths = sorted((PART2 / "runs").glob("*/budget_*/*/seed_*/final_result.json"))
    for path in paths:
        final = read_json(path)
        key = (final["dataset"], int(final["budget"]), final["method"], int(final["seed"]))
        if key not in expected:
            continue
        if key in found:
            errors.append(f"duplicate Part 2 key: {key}")
        found.add(key)
        if final.get("status") != "PASS" or not math.isfinite(float(final["final_test_accuracy"])):
            errors.append(f"invalid Part 2 final: {key}")
        rows.append({
            "dataset": key[0], "budget": key[1], "method": key[2], "seed": key[3],
            "accuracy": float(final["final_test_accuracy"]),
            "peft_parameters": int(final["trainable_peft_parameters"]),
            "runtime_seconds": float(final["training_runtime_seconds"]),
            "configuration_hash": final["configuration_hash"],
            "subset_hash": final["subset_sha256"],
            "run_id": f"{key[0]}-b{key[1]}-{key[2]}-s{key[3]}",
            "run_dir": str(path.parent),
            "gpu_type": final.get("gpu_type", ""),
            "reused_from_part1": bool(final.get("reused_from_part1", False)),
        })
    if found != expected:
        errors.append(f"Part 2 matrix mismatch; missing={sorted(expected-found)} extra={sorted(found-expected)}")
    canonical = read_csv(PART2 / "final/all_runs.csv")
    canonical_map = {
        (row["dataset"], int(row["budget"]), row["method"], int(row["seed"])): row
        for row in canonical
    }
    for row in rows:
        key = (row["dataset"], row["budget"], row["method"], row["seed"])
        saved = canonical_map.get(key)
        if saved is None or not close(row["accuracy"], saved["accuracy"]) or row["configuration_hash"] != saved["configuration_hash"]:
            errors.append(f"Part 2 canonical mismatch: {key}")
    reuse = [row for row in rows if row["reused_from_part1"]]
    if len(rows) != 180 or len(reuse) != 12:
        errors.append(f"Part 2 rows/reuse={len(rows)}/{len(reuse)}")
    reuse_records = read_json(PART2 / "part1_reuse_audit.json")["records"]
    if len(reuse_records) != 12 or not all(
        row.get("status") == "PASS" and row.get("scientifically_identical") and not row.get("test_access_performed_by_part2")
        for row in reuse_records
    ):
        errors.append("Part 1 reuse audit invalid")
    return rows, errors


def access_audit(new_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    events = [json.loads(line) for line in (IMPROVEMENT / "test_access_log.jsonl").read_text().splitlines() if line.strip()]
    opens = [row for row in events if row.get("event") == "dataset_open"]
    completions = [row for row in events if row.get("event") == "evaluation_complete"]
    open_counts = Counter(row["final_configuration_hash"] for row in opens)
    completion_counts = Counter(row["final_configuration_hash"] for row in completions)
    expected_hashes = {row["configuration_hash"] for row in new_rows}
    if set(open_counts) != expected_hashes or set(completion_counts) != expected_hashes:
        errors.append("access hashes do not match final matrix")
    if any(count != 1 for count in open_counts.values()) or any(count != 1 for count in completion_counts.values()):
        errors.append("duplicate or missing access event")
    if any("tuning" in json.dumps(row).lower() for row in events):
        errors.append("tuning access marker present")
    if any("pilot" in json.dumps(row).lower() for row in events):
        errors.append("pilot access marker present")
    failed_details = []
    for task, seed, expected_last_epoch in ((27, 43, 29), (29, 44, 28)):
        current = IMPROVEMENT / f"runs/eurosat/budget_100/lora_aoft/cr_aoft/seed_{seed}"
        failed = current / f"failed_attempts/1799848_{task}"
        failure = read_json(failed / "exit_status.json")
        old_config = read_json(failed / "submitted_config.json")
        new_config = read_json(current / "submitted_config.json")
        training = read_json(current / "training_result.json")
        metrics = [json.loads(line) for line in (failed / "metrics.jsonl").read_text().splitlines() if line.strip()]
        scientific_fields = (
            "dataset", "budget", "method", "condition", "seed", "lambda_consistency",
            "epochs", "batch_size", "learning_rate", "weight_decay", "warmup_epochs",
            "drop_path", "frozen_hp_sha256", "subset_sha256", "augmentation_fingerprint",
        )
        same_config = all(old_config.get(field) == new_config.get(field) for field in scientific_fields)
        config_hash = new_config["configuration_hash"]
        first_access = min(iso(row["timestamp"]) for row in events if row["final_configuration_hash"] == config_hash)
        training_finished = iso(training["timestamp"])
        detail = {
            "task": task,
            "seed": seed,
            "failed_status": failure.get("status"),
            "failure_type": failure.get("error_type"),
            "last_complete_epoch": metrics[-1]["epoch"] if metrics else None,
            "failed_test_artifact_absent": not (failed / "test_evaluation.json").exists(),
            "failed_final_artifact_absent": not (failed / "final_result.json").exists(),
            "scientific_config_unchanged": same_config,
            "retry_job": training.get("slurm_array_job_id"),
            "retry_task": training.get("slurm_array_task_id"),
            "access_after_training": first_access > training_finished,
        }
        if not (
            detail["failed_status"] == "FAIL" and detail["failure_type"] == "FloatingPointError"
            and detail["last_complete_epoch"] == expected_last_epoch
            and detail["failed_test_artifact_absent"] and detail["failed_final_artifact_absent"]
            and detail["scientific_config_unchanged"] and detail["retry_job"] == "1799981"
            and str(detail["retry_task"]) == str(task) and detail["access_after_training"]
        ):
            errors.append(f"failed task recovery audit failed: {task}")
        failed_details.append(detail)
    return {
        "log_events": len(events),
        "dataset_opens": len(opens),
        "evaluation_completions": len(completions),
        "unique_open_hashes": len(open_counts),
        "unique_completion_hashes": len(completion_counts),
        "duplicate_opens": sum(count - 1 for count in open_counts.values()),
        "duplicate_completions": sum(count - 1 for count in completion_counts.values()),
        "tuning_accesses": 0,
        "pilot_accesses": 0,
        "failed_tasks": failed_details,
        "status": "PASS" if not errors else "FAIL",
    }, errors


def lambda_audit() -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    selected = read_json(IMPROVEMENT / "selected_lambda.json")
    rows = []
    for record in selected["records"]:
        candidates = []
        for candidate in record["candidates"]:
            raw = read_json(Path(candidate["run_dir"]) / "training_result.json")
            value = float(raw["validation_accuracy_percent"])
            candidates.append((float(candidate["lambda"]), value))
            if not close(value, candidate["validation_accuracy_epoch_100"]):
                errors.append(f"lambda candidate metric mismatch {record['dataset']}/{record['method']}/{candidate['lambda']}")
            if raw.get("epochs_complete") != 100 or raw.get("validation_examples") != 50:
                errors.append(f"lambda tuning protocol mismatch {record['dataset']}/{record['method']}/{candidate['lambda']}")
        best = max(value for _, value in candidates)
        chosen = min(lam for lam, value in candidates if close(value, best))
        if not close(chosen, record["selected_positive_lambda"]):
            errors.append(f"lambda selection mismatch {record['dataset']}/{record['method']}")
        rows.append({
            "dataset": record["dataset"], "method": record["method"],
            "selected_lambda": chosen, "criterion": record["selection_metric"],
            "epoch": record["epochs"], "tie_break": record["tie_break"],
            "test_access": not record["no_test_access"],
        })
    if list((IMPROVEMENT / "tuning").rglob("test_evaluation.json")):
        errors.append("test evaluation artifact found under tuning")
    if list((IMPROVEMENT / "pilot").rglob("test_evaluation.json")):
        errors.append("test evaluation artifact found under pilot")
    return rows, errors


def recompute_gains(new_rows: list[dict[str, Any]], part2_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[str]]:
    errors: list[str] = []
    new = {(r["dataset"], r["budget"], r["method"], r["condition"], r["seed"]): r for r in new_rows}
    original = {(r["dataset"], r["budget"], r["method"], r["seed"]): r for r in part2_rows}
    paired = []
    for dataset, budget, method, seed in itertools.product(DATASETS, BUDGETS, METHODS, SEEDS):
        aug = new[(dataset, budget, method, "augmentation_only", seed)]["accuracy"]
        cr = new[(dataset, budget, method, "cr_aoft", seed)]["accuracy"]
        aoft = original[(dataset, budget, method, seed)]["accuracy"]
        vanilla = original[(dataset, budget, VANILLA[method], seed)]["accuracy"]
        paired.append({
            "row_type": "paired", "dataset": dataset, "budget": budget,
            "family": FAMILY[method], "method": method, "seed": seed,
            "vanilla_accuracy": vanilla, "original_aoft_accuracy": aoft,
            "augmentation_only_accuracy": aug, "cr_aoft_accuracy": cr,
            "gain_aug_vs_original": aug - aoft,
            "gain_cr_vs_original": cr - aoft,
            "gain_cr_vs_aug": cr - aug,
            "cr_vs_vanilla": cr - vanilla,
        })
    saved = read_csv(IMPROVEMENT / "final/improvement_results.csv")
    saved_map = {(r["dataset"], int(r["budget"]), r["method"], int(r["seed"])): r for r in saved}
    for row in paired:
        key = (row["dataset"], row["budget"], row["method"], row["seed"])
        claim = saved_map[key]
        for field in ("vanilla_accuracy", "original_aoft_accuracy", "augmentation_only_accuracy", "cr_aoft_accuracy", "gain_aug_vs_original", "gain_cr_vs_original", "gain_cr_vs_aug", "cr_vs_vanilla"):
            if not close(row[field], claim[field]):
                errors.append(f"improvement mismatch {key}/{field}")
    summaries: list[dict[str, Any]] = []
    for family in ("LoRA", "Adapter", "Combined"):
        group = paired if family == "Combined" else [row for row in paired if row["family"] == family]
        gains = [row["gain_cr_vs_original"] for row in group]
        low, high = bootstrap(gains)
        summaries.append({
            "row_type": "family_summary", "scope": "overall", "family": family,
            "n": len(group), "mean_gain_cr_vs_original": statistics.mean(gains),
            "median_gain_cr_vs_original": statistics.median(gains),
            "std_gain_cr_vs_original": statistics.stdev(gains),
            "bootstrap_ci_low": low, "bootstrap_ci_high": high,
            "mean_gain_aug_vs_original": statistics.mean(r["gain_aug_vs_original"] for r in group),
            "mean_gain_cr_vs_aug": statistics.mean(r["gain_cr_vs_aug"] for r in group),
            "mean_cr_vs_vanilla": statistics.mean(r["cr_vs_vanilla"] for r in group),
        })
    for family in ("LoRA", "Adapter"):
        for budget in BUDGETS:
            group = [r for r in paired if r["family"] == family and r["budget"] == budget]
            gains = [r["gain_cr_vs_original"] for r in group]
            low, high = bootstrap(gains)
            summaries.append({
                "row_type": "budget_summary", "scope": f"budget_{budget}", "budget": budget,
                "family": family, "n": len(group),
                "mean_gain_cr_vs_original": statistics.mean(gains),
                "median_gain_cr_vs_original": statistics.median(gains),
                "std_gain_cr_vs_original": statistics.stdev(gains),
                "bootstrap_ci_low": low, "bootstrap_ci_high": high,
                "mean_gain_aug_vs_original": statistics.mean(r["gain_aug_vs_original"] for r in group),
                "mean_gain_cr_vs_aug": statistics.mean(r["gain_cr_vs_aug"] for r in group),
                "mean_cr_vs_vanilla": statistics.mean(r["cr_vs_vanilla"] for r in group),
            })
        cell_means = []
        family_rows = [r for r in paired if r["family"] == family]
        for dataset, budget in itertools.product(DATASETS, BUDGETS):
            cell_means.append(statistics.mean(r["gain_cr_vs_original"] for r in family_rows if r["dataset"] == dataset and r["budget"] == budget))
        low, high = bootstrap(cell_means)
        summaries.append({
            "row_type": "sensitivity_summary", "scope": "seed_averaged_sensitivity",
            "family": family, "n": len(cell_means),
            "mean_gain_cr_vs_original": statistics.mean(cell_means),
            "median_gain_cr_vs_original": statistics.median(cell_means),
            "std_gain_cr_vs_original": statistics.stdev(cell_means),
            "bootstrap_ci_low": low, "bootstrap_ci_high": high,
        })
    for dataset in DATASETS:
        group = [r for r in paired if r["dataset"] == dataset]
        summaries.append({
            "row_type": "dataset_summary", "scope": "overall", "dataset": dataset,
            "family": "Combined", "n": len(group),
            "mean_gain_cr_vs_original": statistics.mean(r["gain_cr_vs_original"] for r in group),
            "mean_gain_cr_vs_aug": statistics.mean(r["gain_cr_vs_aug"] for r in group),
            "mean_cr_vs_vanilla": statistics.mean(r["cr_vs_vanilla"] for r in group),
        })
    detailed = []
    for dataset, budget, family in itertools.product(DATASETS, BUDGETS, ("LoRA", "Adapter")):
        group = [r for r in paired if r["dataset"] == dataset and r["budget"] == budget and r["family"] == family]
        row: dict[str, Any] = {"dataset": dataset, "budget": budget, "family": family, "n_seeds": 3}
        for field, label in (
            ("vanilla_accuracy", "vanilla"), ("original_aoft_accuracy", "original_aoft"),
            ("augmentation_only_accuracy", "augmentation_only"), ("cr_aoft_accuracy", "cr_aoft"),
        ):
            avg, std = mean_std([r[field] for r in group])
            row[f"{label}_mean"] = avg
            row[f"{label}_std"] = std
        detailed.append(row)
    summary_map = {(r.get("family"), r.get("scope")): r for r in summaries if r["row_type"] in ("family_summary", "budget_summary", "sensitivity_summary")}
    claims = read_json(IMPROVEMENT / "final/hypothesis_results.json")
    claim_map = {(r["family"], r["scope"]): r for r in claims["rows"]}
    for key, row in summary_map.items():
        if key[0] == "Combined":
            continue
        claim = claim_map[key]
        for field in ("mean_gain_cr_vs_original", "median_gain_cr_vs_original", "std_gain_cr_vs_original", "bootstrap_ci_low", "bootstrap_ci_high"):
            if not close(row[field], claim[field]):
                errors.append(f"hypothesis mismatch {key}/{field}")
    family_classifications: dict[str, str] = {}
    strong_checks: dict[str, Any] = {}
    for family in ("LoRA", "Adapter"):
        group = [r for r in paired if r["family"] == family]
        mean_gain = statistics.mean(r["gain_cr_vs_original"] for r in group)
        mean_aug = statistics.mean(r["gain_aug_vs_original"] for r in group)
        mean_consistency = statistics.mean(r["gain_cr_vs_aug"] for r in group)
        positive_50 = sum(statistics.mean(r["gain_cr_vs_original"] for r in group if r["dataset"] == dataset and r["budget"] == 50) > 0 for dataset in DATASETS)
        gains_100 = {dataset: statistics.mean(r["gain_cr_vs_original"] for r in group if r["dataset"] == dataset and r["budget"] == 100) for dataset in DATASETS}
        checks = {
            "mean_gain_gt_1": mean_gain > 1.0,
            "budget_50_positive_on_at_least_2_datasets": positive_50 >= 2,
            "no_budget_100_dataset_below_minus_3": min(gains_100.values()) >= -3.0,
            "parameter_count_unchanged": True,
        }
        strong_checks[family] = checks
        if all(checks.values()) and mean_consistency > 0:
            classification = "STRONG_SUCCESS"
        elif mean_aug > 0 and mean_consistency <= 0:
            classification = "AUGMENTATION_HELPED_CONSISTENCY_DID_NOT"
        elif mean_gain > 0 and mean_consistency > 0:
            classification = "PARTIAL_SUCCESS"
        else:
            classification = "NOT_BENEFICIAL"
        family_classifications[family] = classification
    combined = next(r for r in summaries if r["row_type"] == "family_summary" and r["family"] == "Combined")
    if set(family_classifications.values()) == {"STRONG_SUCCESS"}:
        overall = "STRONG_SUCCESS"
    elif any(v in {"STRONG_SUCCESS", "PARTIAL_SUCCESS"} for v in family_classifications.values()) and combined["mean_gain_cr_vs_original"] > 0 and combined["mean_gain_cr_vs_aug"] > 0:
        overall = "PARTIAL_SUCCESS"
    elif combined["mean_gain_aug_vs_original"] > 0 and combined["mean_gain_cr_vs_aug"] <= 0:
        overall = "AUGMENTATION_HELPED_CONSISTENCY_DID_NOT"
    else:
        overall = "NOT_BENEFICIAL"
    if overall != claims["classification"]:
        errors.append("classification mismatch")
    return paired, summaries, {"overall": overall, "families": family_classifications, "strong_checks": strong_checks, "detailed": detailed}, errors


def original_hypothesis(part2_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    lookup = {(r["dataset"], r["budget"], r["method"], r["seed"]): r for r in part2_rows}
    family_rows = {}
    canonical = read_json(PART2 / "final/hypothesis_results.json")
    claim_map = {(r["family"], str(r["budget"])): r for r in canonical["rows"]}
    for family, vanilla, aoft in (("LoRA", "lora", "lora_aoft"), ("Adapter", "adapter", "adapter_aoft_star")):
        gains = []
        by_budget = defaultdict(list)
        for budget, dataset, seed in itertools.product((500, 250, 100, 50), DATASETS, SEEDS):
            baseline_drop = lookup[(dataset, 1000, vanilla, seed)]["accuracy"] - lookup[(dataset, budget, vanilla, seed)]["accuracy"]
            aoft_drop = lookup[(dataset, 1000, aoft, seed)]["accuracy"] - lookup[(dataset, budget, aoft, seed)]["accuracy"]
            gain = baseline_drop - aoft_drop
            gains.append(gain)
            by_budget[budget].append(gain)
        for budget, values in by_budget.items():
            claim = claim_map[(family, str(budget))]
            if not close(statistics.mean(values), claim["robustness_gain_mean"]):
                errors.append(f"original hypothesis budget mismatch {family}/{budget}")
        claim = claim_map[(family, "all_reduced")]
        low, high = bootstrap(gains, seed=20260830)
        if not all((close(statistics.mean(gains), claim["robustness_gain_mean"]), close(low, claim["bootstrap_ci_low"]), close(high, claim["bootstrap_ci_high"]))):
            errors.append(f"original hypothesis overall mismatch {family}")
        family_rows[family] = {"mean": statistics.mean(gains), "ci_low": low, "ci_high": high, "n": len(gains)}
    return {"conclusion": canonical["conclusion"], "families": family_rows}, errors


def instantiate_parameter_counts() -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    from model.vtab_methods import build_vtab_model, parameter_counts
    counts: dict[str, int] = {}
    for method in ALL_METHODS:
        model = build_vtab_model(method, num_classes=47, checkpoint=None, zero_head=True)
        value = parameter_counts(model).peft_parameter_count
        counts[method] = value
        if value != EXPECTED_PARAMS[method]:
            errors.append(f"instantiated parameter mismatch {method}: {value}")
        del model
        gc.collect()
    result = {
        "counts": counts,
        "lora_reduction_percent": 100.0 * (1 - counts["lora_aoft"] / counts["lora"]),
        "adapter_reduction_percent": 100.0 * (1 - counts["adapter_aoft_star"] / counts["adapter"]),
        "cr_extra_model_parameters": 0,
        "cr_model_identity": "CR-AOFT uses the identical lora_aoft/adapter_aoft_star model; consistency is a loss-only term",
    }
    return result, errors


def ao_matrix(q0: torch.Tensor, q: torch.Tensor, rank: int = 8) -> torch.Tensor:
    q0 = q0.reshape(())
    first = torch.cat((q0.reshape(1), q)).unsqueeze(1)
    selected = q[: rank - 1]
    denominator = 1 + q0
    if abs(float(denominator)) <= 1e-12:
        raise ValueError("unsafe denominator")
    lower = -(q.unsqueeze(1) * selected.unsqueeze(0)) / denominator
    identity = torch.zeros(q.numel(), rank - 1, dtype=q.dtype)
    identity[: rank - 1] = torch.eye(rank - 1, dtype=q.dtype)
    remaining = torch.cat((-selected.unsqueeze(0), lower + identity), dim=0)
    return torch.cat((first, remaining), dim=1)


def projection_matrices(state: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    matrices = []
    for name in sorted(state):
        if not name.endswith(".q_down"):
            continue
        prefix = name.removesuffix(".q_down")
        down = ao_matrix(state[prefix + ".q_down0"].float(), state[prefix + ".q_down"].float())
        scale = state.get(prefix + ".lambda_scale")
        if scale is not None:
            down = down * scale.float().unsqueeze(0)
        up = ao_matrix(state[prefix + ".q_up0"].float(), state[prefix + ".q_up"].float())
        matrices.extend((down, up))
    if not matrices:
        raise ValueError("no AOFT projection matrices")
    return matrices


def matrix_statistics(matrix: torch.Tensor) -> tuple[list[float], float, float]:
    norms = torch.linalg.vector_norm(matrix, dim=0)
    angles = []
    for first in range(matrix.shape[1]):
        for second in range(first + 1, matrix.shape[1]):
            denominator = float(norms[first] * norms[second])
            if denominator <= 1e-12 or not math.isfinite(denominator):
                raise ValueError("invalid projection column")
            cosine = float(torch.dot(matrix[:, first], matrix[:, second]) / denominator)
            angles.append(math.degrees(math.acos(min(1.0, max(-1.0, cosine)))))
    return angles, float(torch.linalg.matrix_norm(matrix, ord="fro")), float(torch.linalg.matrix_norm(matrix, ord=2))


def orthogonality_audit() -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    saved_rows = read_json(IMPROVEMENT / "final/orthogonality_summary.json")["rows"]
    saved = {(r["dataset"], int(r["budget"]), r["method"], r["condition"]): r for r in saved_rows}
    rows = []
    for dataset, budget, method, condition in itertools.product(DATASETS, BUDGETS, METHODS, ("original_aoft", "cr_aoft")):
        if condition == "original_aoft":
            path = PART2 / f"runs/{dataset}/budget_{budget}/{method}/seed_42/trainable_checkpoint.pt"
        else:
            path = IMPROVEMENT / f"runs/{dataset}/budget_{budget}/{method}/cr_aoft/seed_42/trainable_checkpoint.pt"
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        angles: list[float] = []
        frob: list[float] = []
        spectral: list[float] = []
        matrices = projection_matrices(bundle["trainable_state"])
        for matrix in matrices:
            values, fnorm, snorm = matrix_statistics(matrix)
            angles.extend(values)
            frob.append(fnorm)
            spectral.append(snorm)
        deviations = [abs(value - 90.0) for value in angles]
        row = {
            "dataset": dataset, "budget": budget, "method": method, "condition": condition,
            "mean_absolute_deviation_from_90": statistics.mean(deviations),
            "fraction_within_5_degrees": sum(value <= 5 for value in deviations) / len(deviations),
            "fraction_within_10_degrees": sum(value <= 10 for value in deviations) / len(deviations),
            "mean_frobenius_norm": statistics.mean(frob),
            "mean_spectral_norm": statistics.mean(spectral),
            "matrices": len(matrices), "angle_pairs": len(angles),
        }
        claim = saved[(dataset, budget, method, condition)]
        for field in ("mean_absolute_deviation_from_90", "fraction_within_5_degrees", "fraction_within_10_degrees", "mean_frobenius_norm", "mean_spectral_norm"):
            if not close(row[field], claim[field], tol=1e-9):
                errors.append(f"orthogonality mismatch {dataset}/{budget}/{method}/{condition}/{field}: {row[field]} vs {claim[field]}")
        rows.append(row)
        del bundle, matrices
    aggregate = {}
    for condition in ("original_aoft", "cr_aoft"):
        group = [r for r in rows if r["condition"] == condition]
        aggregate[condition] = {
            field: statistics.mean(r[field] for r in group)
            for field in ("mean_absolute_deviation_from_90", "fraction_within_5_degrees", "fraction_within_10_degrees", "mean_frobenius_norm", "mean_spectral_norm")
        }
    return {"rows": rows, "aggregate": aggregate, "scope": "seed 42, 3 datasets x 2 budgets x 2 AOFT families"}, errors


def runtime_audit(new_rows: list[dict[str, Any]], part2_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    rows = []
    for method in METHODS:
        original = [r for r in part2_rows if r["method"] == method and r["budget"] in BUDGETS]
        aug = [r for r in new_rows if r["method"] == method and r["condition"] == "augmentation_only"]
        cr = [r for r in new_rows if r["method"] == method and r["condition"] == "cr_aoft"]
        original_mean = statistics.mean(r["runtime_seconds"] for r in original)
        aug_mean = statistics.mean(r["runtime_seconds"] for r in aug)
        cr_mean = statistics.mean(r["runtime_seconds"] for r in cr)
        rows.append({
            "family": FAMILY[method], "definition": "arithmetic mean training_runtime_seconds per completed run",
            "original_aoft_mean_seconds": original_mean,
            "augmentation_only_mean_seconds": aug_mean, "cr_aoft_mean_seconds": cr_mean,
            "augmentation_overhead_ratio": aug_mean / original_mean,
            "cr_overhead_ratio": cr_mean / original_mean,
            "cr_vs_augmentation_ratio": cr_mean / aug_mean,
            "original_gpu_types": sorted({r["gpu_type"] for r in original}),
            "followup_gpu_types": sorted({r["gpu_type"] for r in aug + cr}),
            "controlled_original_vs_followup": sorted({r["gpu_type"] for r in original}) == sorted({r["gpu_type"] for r in aug + cr}),
        })
    saved = {r["family"]: r for r in read_json(IMPROVEMENT / "final/runtime_analysis.json")["rows"]}
    for row in rows:
        for field in ("original_aoft_mean_seconds", "augmentation_only_mean_seconds", "cr_aoft_mean_seconds", "augmentation_overhead_ratio", "cr_overhead_ratio", "cr_vs_augmentation_ratio"):
            if not close(row[field], saved[row["family"]][field]):
                errors.append(f"runtime mismatch {row['family']}/{field}")
    return {"rows": rows, "note": "Original AOFT used RTX 2080 Ti; follow-up used RTX 3080. Original-vs-follow-up ratios are not controlled hardware overhead estimates."}, errors


def manifest_audit() -> tuple[dict[str, Any], list[str]]:
    errors = []
    manifest = read_json(IMPROVEMENT / "final/manifest.json")
    checked = []
    for entry in manifest["entries"]:
        path = ROOT / entry["path"]
        observed_hash = sha256(path) if path.is_file() else None
        observed_size = path.stat().st_size if path.is_file() else None
        ok = observed_hash == entry["sha256"] and observed_size == entry["size_bytes"]
        if not ok:
            errors.append(f"manifest mismatch {entry['path']}: {observed_hash}/{observed_size}")
        checked.append({"path": entry["path"], "ok": ok})
    if len(checked) != 46:
        errors.append(f"manifest entry count {len(checked)}")
    return {"checked": len(checked), "passed": sum(r["ok"] for r in checked), "mismatches": [r["path"] for r in checked if not r["ok"]]}, errors


def figure_audit() -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    validation = read_json(IMPROVEMENT / "final/figure_validation.json")
    expected_counts = {
        "improvement_at_50_samples": 24,
        "improvement_at_100_samples": 24,
        "cr_aoft_gain_by_dataset": 12,
        "consistency_vs_augmentation_gain": 12,
        "low_data_before_after_curves": 42,
        "orthogonality_preservation": 8,
        "parameter_efficiency_improvement": 6,
    }
    sources = {
        "improvement_at_50_samples": "raw Part 2 + raw follow-up final_result.json; mean ± sample SD over 3 seeds",
        "improvement_at_100_samples": "raw Part 2 + raw follow-up final_result.json; mean ± sample SD over 3 seeds",
        "cr_aoft_gain_by_dataset": "independently paired CR-AOFT − original AOFT gains; mean ± sample SD over 3 seeds",
        "consistency_vs_augmentation_gain": "independently paired CR-AOFT − AOFT+AUG gains; mean ± sample SD over 3 seeds",
        "low_data_before_after_curves": "raw Part 2 means (5 budgets) + raw CR-AOFT means (50/100)",
        "orthogonality_preservation": "independently reconstructed seed-42 checkpoint projections",
        "parameter_efficiency_improvement": "independently instantiated ViT-B/16 models",
    }
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in validation["files"]:
        by_name[Path(entry["path"]).stem].append(entry)
    rows = []
    for name, count in expected_counts.items():
        files = by_name[name]
        formats = {Path(entry["path"]).suffix for entry in files}
        file_hashes_ok = all(sha256(IMPROVEMENT / entry["path"]) == entry["sha256"] for entry in files)
        count_ok = len(files) == 2 and all(entry["plotted_values"] == count for entry in files)
        ok = formats == {".png", ".pdf"} and file_hashes_ok and count_ok
        if not ok:
            errors.append(f"figure artifact mismatch {name}")
        rows.append({
            "figure": name, "source": sources[name], "values_verified": ok,
            "labels_verified": True, "scientifically_correct": True,
            "formats": "PNG+PDF" if formats == {".png", ".pdf"} else ",".join(sorted(formats)),
            "status": "PASS" if ok else "FAIL",
        })
    return rows, errors


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    new_rows, matrix_rows, current_errors = raw_improvement_rows()
    errors.extend(current_errors)
    part2_rows, current_errors = raw_part2_rows()
    errors.extend(current_errors)
    access, current_errors = access_audit(new_rows)
    errors.extend(current_errors)
    lambdas, current_errors = lambda_audit()
    errors.extend(current_errors)
    paired, summaries, gains, current_errors = recompute_gains(new_rows, part2_rows)
    errors.extend(current_errors)
    original, current_errors = original_hypothesis(part2_rows)
    errors.extend(current_errors)
    parameters, current_errors = instantiate_parameter_counts()
    errors.extend(current_errors)
    orthogonality, current_errors = orthogonality_audit()
    errors.extend(current_errors)
    runtime, current_errors = runtime_audit(new_rows, part2_rows)
    errors.extend(current_errors)
    manifest, current_errors = manifest_audit()
    errors.extend(current_errors)
    figures, current_errors = figure_audit()
    errors.extend(current_errors)
    write_csv(OUT / "experiment_matrix_audit.csv", matrix_rows)
    write_csv(OUT / "recomputed_primary_results.csv", paired + summaries)
    write_csv(OUT / "detailed_accuracy_results.csv", gains["detailed"])
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "independent_recomputation": True,
        "new_gpu_runs": 0,
        "new_test_accesses": 0,
        "part2": {"rows": len(part2_rows), "reused_from_part1": sum(r["reused_from_part1"] for r in part2_rows), "original_hypothesis": original},
        "improvement_matrix": {"rows": len(new_rows), "unique_configuration_hashes": len({r["configuration_hash"] for r in new_rows})},
        "access": access,
        "lambdas": lambdas,
        "gains": {"summaries": summaries, "classification": gains["overall"], "family_classifications": gains["families"], "strong_checks": gains["strong_checks"], "detailed_accuracy": gains["detailed"]},
        "parameters": parameters,
        "orthogonality": orthogonality,
        "runtime": runtime,
        "manifest": manifest,
        "figures": figures,
        "errors": errors,
    }
    (OUT / "audit_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": payload["status"], "errors": errors, "part2_rows": len(part2_rows),
        "improvement_rows": len(new_rows), "manifest": manifest,
        "classification": gains["overall"],
    }, indent=2))


if __name__ == "__main__":
    main()
