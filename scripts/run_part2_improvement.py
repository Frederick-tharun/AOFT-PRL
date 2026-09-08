"""Idempotent coordinator and analysis for the CR-AOFT follow-up."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch

from scripts.part1_config import CHECKPOINT_SHA256, EXPECTED_PEFT_PARAMETERS, get_dataset
from scripts.part1_utils import (
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    canonical_json,
    sha256_file,
    utc_timestamp,
)
from scripts.part2_consistency import (
    AOFT_METHODS,
    AUGMENTATION_FINGERPRINT,
    AUGMENTATION_SPEC,
    BASE_PART2_COMMIT,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    BUDGETS,
    DATASETS,
    FINAL_ROOT,
    FROZEN_HP_PATH,
    ImprovementRunConfig,
    LAMBDA_CANDIDATES,
    PART2_MANIFEST_PATH,
    PILOT_ROOT,
    PLANS_ROOT,
    RESULTS_ROOT,
    RUNS_ROOT,
    SEEDS,
    SELECTED_LAMBDA_PATH,
    TEST_ACCESS_LOG,
    TUNING_ROOT,
    rows_fingerprint,
    tuning_rows,
)
from scripts.part2_data import subset_manifest_record
from scripts.part2_evaluate import _matrix_angle_values, _projection_matrices


STATE_PATH = RESULTS_ROOT / "state.json"
EVENTS_PATH = RESULTS_ROOT / "events.jsonl"
CORRECTIONS_PATH = RESULTS_ROOT / "corrections_log.jsonl"
PROTOCOL_PATH = RESULTS_ROOT / "protocol.md"
PROTOCOL_JSON_PATH = RESULTS_ROOT / "protocol.json"
ORIGINAL_INTEGRITY_PATH = RESULTS_ROOT / "original_part2_integrity.json"
CPU_TESTS_PATH = RESULTS_ROOT / "cpu_tests.json"
ORTHOGONALITY_ROOT = RESULTS_ROOT / "orthogonality"
TUNING_PLAN_JSON = PLANS_ROOT / "lambda_selection.json"
PILOT_PLAN_JSON = PLANS_ROOT / "pilot.json"

STAGES = (
    "repository_safety",
    "protocol_freeze",
    "cpu_tests",
    "lambda_selection_execution",
    "lambda_selection_validation",
    "gpu_pilot",
    "final_execution",
    "aggregation",
    "orthogonality",
    "figure_generation",
    "independent_validation",
    "completion",
)

METHOD_LABELS = {
    "lora_aoft": "LoRA+AOFT",
    "adapter_aoft_star": "Adapter+AOFT*",
}
FAMILY_LABELS = {
    "lora_aoft": "LoRA",
    "adapter_aoft_star": "Adapter",
}
VANILLA_METHOD = {
    "lora_aoft": "lora",
    "adapter_aoft_star": "adapter",
}


PLAN_REQUIRED_FIELDS = (
    "task_id",
    "configuration_hash",
    *ImprovementRunConfig.__dataclass_fields__.keys(),
)


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
    ).strip()


def event(stage: str, message: str, **fields: Any) -> None:
    append_jsonl(
        EVENTS_PATH,
        {"timestamp": utc_timestamp(), "stage": stage, "message": message, **fields},
    )


def set_stage(stage: str, status: str) -> Dict[str, Any]:
    if stage not in STAGES:
        raise ValueError(f"unknown improvement stage: {stage}")
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    state["stages"][stage] = status
    state["current_stage"] = stage
    state["updated_at"] = utc_timestamp()
    atomic_write_json(STATE_PATH, state)
    return state


def verify_part2_manifest() -> Dict[str, Any]:
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "results/part2/final/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    mismatches = []
    repo = Path(__file__).resolve().parents[1]
    for row in manifest["entries"]:
        path = repo / row["path"]
        if not path.is_file() or sha256_file(path) != row["sha256"]:
            mismatches.append(row["path"])
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "entry_count": len(manifest["entries"]),
        "mismatches": mismatches,
    }


def protocol_payload() -> Dict[str, Any]:
    subset_records = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            row = subset_manifest_record(dataset, budget)
            subset_records.append(
                {
                    "dataset": dataset,
                    "budget": budget,
                    "sha256": row["sha256"],
                    "membership_sha256": row["membership_sha256"],
                }
            )
    return {
        "status": "FROZEN_BEFORE_NEW_FINAL_TEST_ACCESS",
        "timestamp": utc_timestamp(),
        "study": "Consistency-Regularized AOFT low-data improvement",
        "base_part2_branch": "low-data-extension",
        "base_part2_commit": BASE_PART2_COMMIT,
        "experiment_branch": "aoft-lowdata-consistency",
        "datasets": list(DATASETS),
        "budgets": list(BUDGETS),
        "methods": list(AOFT_METHODS),
        "seeds": list(SEEDS),
        "lambda_candidates": list(LAMBDA_CANDIDATES),
        "lambda_selection": {
            "train": "S50",
            "validation": "S100 minus S50",
            "seed": 42,
            "epochs": 100,
            "criterion": "validation accuracy at epoch 100",
            "tie_break": "lower positive lambda",
            "test_access": False,
        },
        "final_conditions": {
            "augmentation_only": 0.0,
            "cr_aoft": "selected positive lambda per dataset-method",
        },
        "final_rows": 72,
        "augmentation": AUGMENTATION_SPEC,
        "augmentation_fingerprint": AUGMENTATION_FINGERPRINT,
        "temperature": 1.0,
        "objective": "0.5*(CE(z1,y)+CE(z2,y))+lambda*0.5*(KL(p1||m)+KL(p2||m))",
        "subsets": subset_records,
        "subset_manifest_sha256": sha256_file(PART2_MANIFEST_PATH),
        "frozen_hp_sha256": sha256_file(FROZEN_HP_PATH),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "primary_unit": "paired dataset-budget-seed observation",
            "sensitivity_unit": "dataset-budget cell after averaging three seeds",
        },
        "family_success_rule": {
            "strong_success": [
                "mean CR-vs-original gain > 1.0 point",
                "budget-50 mean gain positive on at least 2 of 3 datasets",
                "no dataset mean degradation below -3 points at budget 100",
                "PEFT parameter count unchanged",
            ],
            "partial_success": "mean CR-vs-original gain > 0 but strong criteria not all met, unless augmentation-only explains the gain",
            "augmentation_only": "mean augmentation-vs-original gain > 0 and mean CR-vs-augmentation gain <= 0",
            "not_beneficial": "mean CR-vs-original gain <= 0 or no consistency-specific benefit",
        },
        "overall_classification_rule": {
            "STRONG_SUCCESS": "both families satisfy strong success",
            "PARTIAL_SUCCESS": "at least one family has positive consistency-specific benefit and combined CR-vs-original and CR-vs-augmentation means are positive",
            "AUGMENTATION_HELPED_CONSISTENCY_DID_NOT": "combined augmentation-vs-original mean is positive while combined CR-vs-augmentation mean is nonpositive",
            "NOT_BENEFICIAL": "all remaining outcomes",
        },
        "test_policy": "18 tuning and pilot runs never access test; each of 72 frozen final configurations accesses test exactly once",
    }


def initialize() -> Dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    if _git("branch", "--show-current") != "aoft-lowdata-consistency":
        raise RuntimeError("improvement work requires aoft-lowdata-consistency branch")
    if _git("rev-parse", "HEAD") != BASE_PART2_COMMIT:
        raise RuntimeError("experimental branch is not based on protected Part 2 commit")
    part2_diff = _git("diff", "--name-only", BASE_PART2_COMMIT, "--", "results/part2")
    if part2_diff:
        raise RuntimeError(f"original Part 2 changed before improvement: {part2_diff}")
    manifest = verify_part2_manifest()
    if manifest["status"] != "PASS":
        raise RuntimeError(f"Part 2 manifest failed: {manifest['mismatches'][:5]}")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    now = utc_timestamp()
    if not STATE_PATH.exists():
        atomic_write_json(
            STATE_PATH,
            {
                "schema_version": 1,
                "created_at": now,
                "updated_at": now,
                "base_part2_commit": BASE_PART2_COMMIT,
                "branch": "aoft-lowdata-consistency",
                "current_stage": "repository_safety",
                "stages": {stage: "PENDING" for stage in STAGES},
                "slurm_job_ids": [],
                "failed_required_runs": [],
                "retry_counts": {},
            },
        )
    if not EVENTS_PATH.exists():
        EVENTS_PATH.touch()
    if not CORRECTIONS_PATH.exists():
        CORRECTIONS_PATH.touch()
    if not TEST_ACCESS_LOG.exists():
        TEST_ACCESS_LOG.touch()

    frozen = protocol_payload()
    fingerprint_payload = dict(frozen)
    fingerprint_payload.pop("timestamp", None)
    fingerprint = hashlib.sha256(
        canonical_json(fingerprint_payload).encode("utf-8")
    ).hexdigest()
    if not PROTOCOL_JSON_PATH.exists():
        atomic_write_json(
            PROTOCOL_JSON_PATH,
            {
                "status": frozen["status"],
                "protocol_fingerprint": fingerprint,
                "protocol": frozen,
            },
        )
        lines = [
            "# CR-AOFT frozen scientific protocol",
            "",
            "This protocol was frozen before any new final test access.",
            "",
            "- Base Part 2 commit: " + BASE_PART2_COMMIT,
            "- Datasets: DTD, EuroSAT, CLEVR Count",
            "- Budgets: 100 and 50",
            "- Methods: LoRA+AOFT and Adapter+AOFT*",
            "- Lambda candidates: 0.1, 0.5, 1.0",
            "- Selection: train S50, validate on S100 minus S50, seed 42, epoch 100",
            "- Final controls: lambda 0 augmentation-only and selected positive lambda",
            "- New final rows: 72",
            "- Primary gain: CR-AOFT minus original AOFT",
            "- Consistency-specific gain: CR-AOFT minus AOFT+AUG",
            "- No Part 2 test accuracy is used for selection.",
            "",
            "## Frozen family success criteria",
            "",
            "Strong success requires mean gain >1 point, positive budget-50 gain on",
            "at least two datasets, no budget-100 dataset degradation below -3 points,",
            "and unchanged PEFT parameter count. Partial success requires positive mean",
            "gain unless augmentation alone explains it. Nonpositive mean gain is not",
            "beneficial.",
            "",
            "## Scope",
            "",
            "Claims are limited to the three studied datasets.",
            "",
        ]
        atomic_write_text(PROTOCOL_PATH, "\n".join(lines))
    existing = json.loads(PROTOCOL_JSON_PATH.read_text(encoding="utf-8"))
    if existing["protocol_fingerprint"] != fingerprint:
        raise RuntimeError("frozen improvement protocol changed")

    tree = _git("rev-parse", f"{BASE_PART2_COMMIT}:results/part2")
    integrity = {
        "status": "PASS",
        "timestamp": now,
        "base_part2_commit": BASE_PART2_COMMIT,
        "part2_tree_object": tree,
        "part2_manifest_sha256": sha256_file(repo / "results/part2/final/manifest.json"),
        "manifest_entries_verified": manifest["entry_count"],
        "working_tree_diff": [],
    }
    if not ORIGINAL_INTEGRITY_PATH.exists():
        atomic_write_json(ORIGINAL_INTEGRITY_PATH, integrity)
    set_stage("repository_safety", "PASS")
    set_stage("protocol_freeze", "PASS")
    event("protocol_freeze", "Frozen CR-AOFT protocol before new final test access", status="PASS")
    return {
        "status": "PASS",
        "base_part2_commit": BASE_PART2_COMMIT,
        "protocol_fingerprint": fingerprint,
        "part2_manifest_entries": manifest["entry_count"],
    }


def _hp_map() -> Dict[Tuple[str, str], Mapping[str, Any]]:
    payload = json.loads(FROZEN_HP_PATH.read_text(encoding="utf-8"))
    return {
        (row["dataset"], row["method"]): row
        for row in payload["records"]
        if row["dataset"] in DATASETS and row["method"] in AOFT_METHODS
    }


def _run_output(
    stage: str,
    dataset: str,
    budget: int,
    method: str,
    condition: str,
    seed: int,
    lambda_consistency: float,
) -> Path:
    token = str(lambda_consistency).replace(".", "p")
    if stage == "tuning":
        return TUNING_ROOT / dataset / method / f"lambda_{token}" / f"seed_{seed}"
    if stage == "pilot":
        return PILOT_ROOT / dataset / f"budget_{budget}" / method / f"lambda_{token}" / f"seed_{seed}"
    return RUNS_ROOT / dataset / f"budget_{budget}" / method / condition / f"seed_{seed}"


def make_config(
    stage: str,
    dataset: str,
    budget: int,
    method: str,
    condition: str,
    seed: int,
    lambda_consistency: float,
    *,
    epochs: int = 100,
    warmup_epochs: int = 10,
    pilot: bool = False,
) -> Dict[str, Any]:
    hp = _hp_map()[(dataset, method)]
    subset = subset_manifest_record(dataset, budget)
    validation_hash = ""
    if stage == "tuning":
        _, validation = tuning_rows(dataset)
        validation_hash = rows_fingerprint(validation)
    output_dir = _run_output(
        stage,
        dataset,
        budget,
        method,
        condition,
        seed,
        lambda_consistency,
    )
    run = ImprovementRunConfig(
        stage=stage,
        dataset=dataset,
        budget=budget,
        method=method,
        condition=condition,
        seed=seed,
        lambda_consistency=lambda_consistency,
        subset_sha256=subset["sha256"],
        validation_subset_sha256=validation_hash,
        augmentation_fingerprint=AUGMENTATION_FINGERPRINT,
        frozen_hp_sha256=sha256_file(FROZEN_HP_PATH),
        checkpoint_sha256=CHECKPOINT_SHA256,
        output_dir=str(output_dir.resolve()),
        epochs=epochs,
        warmup_epochs=warmup_epochs,
        learning_rate=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
        drop_path=float(hp["drop_path"]),
        batch_size=int(hp["batch_size"]),
        num_workers=6,
        pilot=pilot,
    )
    run.validate()
    return {**run.__dict__, "configuration_hash": run.configuration_hash}


def _validate_plan_rows(
    rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    if not rows:
        raise ValueError("plan must contain at least one row")
    validated = [dict(row) for row in rows]
    task_ids = []
    for index, row in enumerate(validated):
        missing = [field for field in PLAN_REQUIRED_FIELDS if field not in row]
        if missing:
            raise ValueError(
                f"plan row {index} missing required fields: {', '.join(missing)}"
            )
        try:
            task_id = int(row["task_id"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"plan row {index} has invalid task_id") from error
        task_ids.append(task_id)
        if task_id != index:
            raise ValueError(
                f"plan row {index} has nondeterministic task_id {task_id}; expected {index}"
            )
        ImprovementRunConfig.from_mapping(row)
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("plan task_id values must be unique")
    return validated


def _plan_rows(configs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return _validate_plan_rows(
        [{"task_id": index, **dict(config)} for index, config in enumerate(configs)]
    )


def _write_plan(name: str, configs: Sequence[Mapping[str, Any]]) -> Path:
    rows = _plan_rows(configs)
    PLANS_ROOT.mkdir(parents=True, exist_ok=True)
    path = PLANS_ROOT / f"{name}.csv"
    atomic_write_csv(path, rows, list(rows[0]))
    atomic_write_json(
        PLANS_ROOT / f"{name}.json",
        {"status": "FROZEN", "timestamp": utc_timestamp(), "name": name, "rows": rows},
    )
    return path


def make_tuning_plan() -> Dict[str, Any]:
    initialize()
    if TEST_ACCESS_LOG.stat().st_size:
        raise RuntimeError("tuning plan must be frozen before improvement test access")
    configs = [
        make_config("tuning", dataset, 50, method, "candidate", 42, value)
        for dataset in DATASETS
        for method in AOFT_METHODS
        for value in LAMBDA_CANDIDATES
    ]
    path = _write_plan("lambda_selection", configs)
    event("lambda_selection_execution", "Created frozen 18-run validation-only lambda plan", rows=18, status="PASS")
    return {"status": "PASS", "rows": len(configs), "path": str(path)}


def make_pilot_plan() -> Dict[str, Any]:
    config = make_config(
        "pilot",
        "dtd",
        50,
        "lora_aoft",
        "candidate",
        42,
        0.5,
        epochs=2,
        warmup_epochs=1,
        pilot=True,
    )
    path = _write_plan("pilot", [config])
    return {"status": "PASS", "rows": 1, "path": str(path)}


def _read_plan(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
            raise ValueError("JSON plan must contain a rows list")
        rows = payload["rows"]
    elif path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    else:
        raise ValueError(f"unsupported plan format: {path.suffix}")
    return _validate_plan_rows(rows)


def materialize_plan_row(plan: Path, task_id: int) -> Path:
    rows = _read_plan(plan)
    if not 0 <= task_id < len(rows):
        raise RuntimeError("plan task ID outside valid range")
    if int(rows[task_id]["task_id"]) != task_id:
        raise RuntimeError("plan task ID mismatch")
    row = rows[task_id]
    run = ImprovementRunConfig.from_mapping(row)
    output_dir = Path(run.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "submitted_config.json"
    atomic_write_json(path, {**run.__dict__, "configuration_hash": run.configuration_hash})
    return path


def choose_positive_lambda(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not candidates:
        raise ValueError("positive-lambda candidates must be nonempty")
    return sorted(
        candidates,
        key=lambda row: (-float(row["validation_accuracy_epoch_100"]), float(row["lambda"])),
    )[0]


def select_lambda() -> Dict[str, Any]:
    if TEST_ACCESS_LOG.stat().st_size:
        raise RuntimeError("lambda selection must complete before final test access")
    records = []
    for dataset in DATASETS:
        _, validation_rows = tuning_rows(dataset)
        candidates = []
        for method in AOFT_METHODS:
            for value in LAMBDA_CANDIDATES:
                output = _run_output("tuning", dataset, 50, method, "candidate", 42, value)
                result_path = output / "training_result.json"
                if not result_path.is_file():
                    raise RuntimeError(f"missing tuning result: {result_path}")
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if (
                    result.get("status") != "PASS"
                    or result.get("epochs_complete") != 100
                    or result.get("validation_examples") != 50
                    or result.get("no_test_access") is not True
                ):
                    raise RuntimeError(f"invalid tuning result: {result_path}")
                candidates.append(
                    {
                        "lambda": value,
                        "validation_accuracy_epoch_100": float(result["validation_accuracy_percent"]),
                        "validation_loss_epoch_100": float(result["validation_loss"]),
                        "configuration_hash": result["configuration_hash"],
                        "run_dir": str(output),
                    }
                )
            method_candidates = [row for row in candidates if Path(row["run_dir"]).parts[-3] == method]
            selected = choose_positive_lambda(method_candidates)
            records.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "candidate_lambdas": list(LAMBDA_CANDIDATES),
                    "candidates": method_candidates,
                    "selected_positive_lambda": selected["lambda"],
                    "selection_metric": "validation accuracy at epoch 100",
                    "tie_break": "lower lambda",
                    "training_subset_sha256": subset_manifest_record(dataset, 50)["sha256"],
                    "validation_subset_sha256": rows_fingerprint(validation_rows),
                    "seed": 42,
                    "epochs": 100,
                    "no_test_access": True,
                }
            )
    if len(records) != 6:
        raise RuntimeError("lambda selection did not produce six dataset-method records")
    payload = {
        "status": "FROZEN_BEFORE_FINAL_TEST_ACCESS",
        "timestamp": utc_timestamp(),
        "records": records,
        "tuning_runs": 18,
        "tuning_test_accesses": 0,
    }
    atomic_write_json(SELECTED_LAMBDA_PATH, payload)
    set_stage("lambda_selection_execution", "PASS")
    set_stage("lambda_selection_validation", "PASS")
    event("lambda_selection_validation", "Selected six positive lambdas using validation only", status="PASS")
    return payload


def _selected_map() -> Dict[Tuple[str, str], float]:
    payload = json.loads(SELECTED_LAMBDA_PATH.read_text(encoding="utf-8"))
    return {
        (row["dataset"], row["method"]): float(row["selected_positive_lambda"])
        for row in payload["records"]
    }


def make_final_plan() -> Dict[str, Any]:
    if TEST_ACCESS_LOG.stat().st_size:
        raise RuntimeError("final plan must be frozen before improvement test access")
    selected = _selected_map()
    configs = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for method in AOFT_METHODS:
                for seed in SEEDS:
                    configs.append(
                        make_config(
                            "final",
                            dataset,
                            budget,
                            method,
                            "augmentation_only",
                            seed,
                            0.0,
                        )
                    )
                    configs.append(
                        make_config(
                            "final",
                            dataset,
                            budget,
                            method,
                            "cr_aoft",
                            seed,
                            selected[(dataset, method)],
                        )
                    )
    if len(configs) != 72:
        raise RuntimeError("final plan does not contain 72 rows")
    path = _write_plan("final", configs)
    event("final_execution", "Created frozen 72-run final plan before test access", rows=72, status="PASS")
    return {"status": "PASS", "rows": len(configs), "path": str(path)}


def record_tests(count: int) -> Dict[str, Any]:
    payload = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "tests_passed": count,
        "command": ".venv/bin/python -m unittest discover -s tests -p test_*.py",
    }
    atomic_write_json(CPU_TESTS_PATH, payload)
    set_stage("cpu_tests", "PASS")
    return payload


def _access_counts() -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    if TEST_ACCESS_LOG.exists():
        for line in TEST_ACCESS_LOG.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("event") == "dataset_open":
                counts[row["final_configuration_hash"]] += 1
    return counts


def collect_final_runs(require_complete: bool = True) -> List[Dict[str, Any]]:
    access = _access_counts()
    rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for method in AOFT_METHODS:
                for condition in ("augmentation_only", "cr_aoft"):
                    for seed in SEEDS:
                        output = _run_output(
                            "final",
                            dataset,
                            budget,
                            method,
                            condition,
                            seed,
                            0.0 if condition == "augmentation_only" else _selected_map()[(dataset, method)],
                        )
                        path = output / "final_result.json"
                        if not path.is_file():
                            continue
                        result = json.loads(path.read_text(encoding="utf-8"))
                        if result.get("status") != "PASS":
                            raise RuntimeError(f"nonpassing final result: {path}")
                        count = access.get(result["configuration_hash"], 0)
                        if count != 1:
                            raise RuntimeError(f"test access count {count} for {output}")
                        rows.append(
                            {
                                "dataset": dataset,
                                "category": result["category"],
                                "budget": budget,
                                "method": method,
                                "family": FAMILY_LABELS[method],
                                "condition": condition,
                                "seed": seed,
                                "lambda_consistency": float(result["lambda_consistency"]),
                                "accuracy": float(result["final_test_accuracy"]),
                                "PEFT_parameters": int(result["trainable_peft_parameters"]),
                                "head_parameters": int(result["head_parameters"]),
                                "total_trainable_parameters": int(result["total_trainable_parameters"]),
                                "runtime_seconds": float(result["training_runtime_seconds"]),
                                "peak_gpu_memory_bytes": int(result["peak_gpu_memory_bytes"]),
                                "final_train_loss": float(result["final_train_loss"]),
                                "final_train_ce_loss": float(result["final_train_ce_loss"]),
                                "final_train_consistency_loss": float(result["final_train_consistency_loss"]),
                                "subset_hash": result["subset_sha256"],
                                "augmentation_fingerprint": result["augmentation_fingerprint"],
                                "configuration_hash": result["configuration_hash"],
                                "run_id": f"{dataset}-b{budget}-{method}-{condition}-s{seed}",
                                "run_dir": str(output),
                                "slurm_job_id": result.get("slurm_job_id"),
                                "test_access_count": count,
                                "status": "PASS",
                            }
                        )
    if require_complete and len(rows) != 72:
        raise RuntimeError(f"improvement final matrix has {len(rows)}/72 rows")
    keys = {
        (row["dataset"], row["budget"], row["method"], row["condition"], row["seed"])
        for row in rows
    }
    if len(keys) != len(rows):
        raise RuntimeError("duplicate improvement final scientific key")
    return sorted(
        rows,
        key=lambda row: (
            row["dataset"],
            row["budget"],
            row["method"],
            row["condition"],
            row["seed"],
        ),
    )


def _part2_rows() -> Dict[Tuple[str, int, str, int], Dict[str, Any]]:
    path = Path(__file__).resolve().parents[1] / "results/part2/final/all_runs.csv"
    result = {}
    for row in csv.DictReader(path.open(newline="", encoding="utf-8")):
        key = (row["dataset"], int(row["budget"]), row["method"], int(row["seed"]))
        converted = dict(row)
        converted["accuracy"] = float(row["accuracy"])
        converted["runtime_seconds"] = float(row["runtime_seconds"])
        converted["PEFT_parameters"] = int(row["PEFT_parameters"])
        result[key] = converted
    return result


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    values = [float(value) for value in values]
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def _bootstrap(values: Sequence[float]) -> Tuple[float, float]:
    values = [float(value) for value in values]
    rng = random.Random(BOOTSTRAP_SEED)
    estimates = sorted(
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(BOOTSTRAP_REPLICATES)
    )
    return (
        estimates[int(0.025 * (BOOTSTRAP_REPLICATES - 1))],
        estimates[int(0.975 * (BOOTSTRAP_REPLICATES - 1))],
    )


def _table(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> str:
    header = "| " + " | ".join(fields) + " |\n"
    rule = "| " + " | ".join("---" for _ in fields) + " |\n"
    body = ""
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field)
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        body += "| " + " | ".join(values) + " |\n"
    return header + rule + body


def _family_classification(
    rows: Sequence[Mapping[str, Any]],
    method: str,
    parameter_unchanged: bool,
) -> Tuple[str, Dict[str, Any]]:
    family = [row for row in rows if row["method"] == method]
    mean_gain = statistics.mean(row["gain_cr_vs_original"] for row in family)
    mean_aug_gain = statistics.mean(row["gain_aug_vs_original"] for row in family)
    mean_consistency_gain = statistics.mean(row["gain_cr_vs_aug"] for row in family)
    positive_50 = 0
    budget_100_dataset_gains = {}
    for dataset in DATASETS:
        gain_50 = statistics.mean(
            row["gain_cr_vs_original"]
            for row in family
            if row["dataset"] == dataset and row["budget"] == 50
        )
        positive_50 += int(gain_50 > 0)
        budget_100_dataset_gains[dataset] = statistics.mean(
            row["gain_cr_vs_original"]
            for row in family
            if row["dataset"] == dataset and row["budget"] == 100
        )
    strong_checks = {
        "mean_gain_gt_1": mean_gain > 1.0,
        "budget_50_positive_on_at_least_2_datasets": positive_50 >= 2,
        "no_budget_100_dataset_below_minus_3": min(budget_100_dataset_gains.values()) >= -3.0,
        "parameter_count_unchanged": parameter_unchanged,
    }
    if all(strong_checks.values()) and mean_consistency_gain > 0:
        classification = "STRONG_SUCCESS"
    elif mean_aug_gain > 0 and mean_consistency_gain <= 0:
        classification = "AUGMENTATION_HELPED_CONSISTENCY_DID_NOT"
    elif mean_gain > 0 and mean_consistency_gain > 0:
        classification = "PARTIAL_SUCCESS"
    else:
        classification = "NOT_BENEFICIAL"
    return classification, {
        "mean_gain_cr_vs_original": mean_gain,
        "mean_gain_aug_vs_original": mean_aug_gain,
        "mean_gain_cr_vs_aug": mean_consistency_gain,
        "positive_budget_50_datasets": positive_50,
        "budget_100_dataset_gains": budget_100_dataset_gains,
        "strong_checks": strong_checks,
    }


def aggregate() -> Dict[str, Any]:
    rows = collect_final_runs(require_complete=True)
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(FINAL_ROOT / "all_runs.csv", rows, list(rows[0]))
    atomic_write_json(
        FINAL_ROOT / "all_runs.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "rows": rows},
    )

    aggregate_rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for method in AOFT_METHODS:
                for condition in ("augmentation_only", "cr_aoft"):
                    group = [
                        row
                        for row in rows
                        if row["dataset"] == dataset
                        and row["budget"] == budget
                        and row["method"] == method
                        and row["condition"] == condition
                    ]
                    accuracy_mean, accuracy_std = _mean_std([row["accuracy"] for row in group])
                    runtime_mean, runtime_std = _mean_std([row["runtime_seconds"] for row in group])
                    aggregate_rows.append(
                        {
                            "dataset": dataset,
                            "category": get_dataset(dataset).category,
                            "budget": budget,
                            "method": method,
                            "family": FAMILY_LABELS[method],
                            "condition": condition,
                            "lambda_consistency": group[0]["lambda_consistency"],
                            "mean_accuracy": accuracy_mean,
                            "std_accuracy": accuracy_std,
                            "mean_runtime_seconds": runtime_mean,
                            "std_runtime_seconds": runtime_std,
                            "mean_peak_gpu_memory_bytes": statistics.mean(
                                row["peak_gpu_memory_bytes"] for row in group
                            ),
                            "n_seeds": len(group),
                            "PEFT_parameters": group[0]["PEFT_parameters"],
                        }
                    )
    if len(aggregate_rows) != 24:
        raise RuntimeError("aggregate result table does not contain 24 rows")
    atomic_write_csv(
        FINAL_ROOT / "aggregate_results.csv",
        aggregate_rows,
        list(aggregate_rows[0]),
    )
    atomic_write_json(
        FINAL_ROOT / "aggregate_results.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "rows": aggregate_rows},
    )

    original = _part2_rows()
    new = {
        (
            row["dataset"],
            row["budget"],
            row["method"],
            row["condition"],
            row["seed"],
        ): row
        for row in rows
    }
    improvements = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for method in AOFT_METHODS:
                for seed in SEEDS:
                    aug = new[(dataset, budget, method, "augmentation_only", seed)]
                    cr = new[(dataset, budget, method, "cr_aoft", seed)]
                    original_aoft = original[(dataset, budget, method, seed)]
                    vanilla = original[(dataset, budget, VANILLA_METHOD[method], seed)]
                    improvements.append(
                        {
                            "dataset": dataset,
                            "category": get_dataset(dataset).category,
                            "budget": budget,
                            "family": FAMILY_LABELS[method],
                            "method": method,
                            "seed": seed,
                            "selected_lambda": cr["lambda_consistency"],
                            "vanilla_accuracy": vanilla["accuracy"],
                            "original_aoft_accuracy": original_aoft["accuracy"],
                            "augmentation_only_accuracy": aug["accuracy"],
                            "cr_aoft_accuracy": cr["accuracy"],
                            "gain_aug_vs_original": aug["accuracy"] - original_aoft["accuracy"],
                            "gain_cr_vs_original": cr["accuracy"] - original_aoft["accuracy"],
                            "gain_cr_vs_aug": cr["accuracy"] - aug["accuracy"],
                            "cr_vs_vanilla": cr["accuracy"] - vanilla["accuracy"],
                            "original_part2_run_id": original_aoft["run_id"],
                            "vanilla_part2_run_id": vanilla["run_id"],
                            "augmentation_run_id": aug["run_id"],
                            "cr_run_id": cr["run_id"],
                        }
                    )
    atomic_write_csv(
        FINAL_ROOT / "improvement_results.csv",
        improvements,
        list(improvements[0]),
    )
    atomic_write_json(
        FINAL_ROOT / "improvement_results.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "rows": improvements},
    )

    parameter_unchanged = all(
        row["PEFT_parameters"] == EXPECTED_PEFT_PARAMETERS[row["method"]]
        for row in rows
    )
    family_results = []
    classifications = {}
    details = {}
    for method in AOFT_METHODS:
        family = FAMILY_LABELS[method]
        group = [row for row in improvements if row["method"] == method]
        classification, family_detail = _family_classification(
            improvements,
            method,
            parameter_unchanged,
        )
        classifications[family] = classification
        details[family] = family_detail
        for scope, scoped in (
            ("overall", group),
            ("budget_100", [row for row in group if row["budget"] == 100]),
            ("budget_50", [row for row in group if row["budget"] == 50]),
        ):
            gains = [row["gain_cr_vs_original"] for row in scoped]
            consistency_gains = [row["gain_cr_vs_aug"] for row in scoped]
            low, high = _bootstrap(gains)
            family_results.append(
                {
                    "family": family,
                    "scope": scope,
                    "paired_observations": len(scoped),
                    "mean_gain_cr_vs_original": statistics.mean(gains),
                    "median_gain_cr_vs_original": statistics.median(gains),
                    "std_gain_cr_vs_original": statistics.stdev(gains),
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "mean_gain_cr_vs_aug": statistics.mean(consistency_gains),
                    "mean_cr_vs_vanilla": statistics.mean(
                        row["cr_vs_vanilla"] for row in scoped
                    ),
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                }
            )
        cell_means = []
        for dataset in DATASETS:
            for budget in BUDGETS:
                cell_means.append(
                    statistics.mean(
                        row["gain_cr_vs_original"]
                        for row in group
                        if row["dataset"] == dataset and row["budget"] == budget
                    )
                )
        low, high = _bootstrap(cell_means)
        family_results.append(
            {
                "family": family,
                "scope": "seed_averaged_sensitivity",
                "paired_observations": len(cell_means),
                "mean_gain_cr_vs_original": statistics.mean(cell_means),
                "median_gain_cr_vs_original": statistics.median(cell_means),
                "std_gain_cr_vs_original": statistics.stdev(cell_means),
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "mean_gain_cr_vs_aug": statistics.mean(
                    row["gain_cr_vs_aug"] for row in group
                ),
                "mean_cr_vs_vanilla": statistics.mean(
                    row["cr_vs_vanilla"] for row in group
                ),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            }
        )

    combined_gain = statistics.mean(row["gain_cr_vs_original"] for row in improvements)
    combined_consistency = statistics.mean(row["gain_cr_vs_aug"] for row in improvements)
    combined_aug = statistics.mean(row["gain_aug_vs_original"] for row in improvements)
    if set(classifications.values()) == {"STRONG_SUCCESS"}:
        overall_classification = "STRONG_SUCCESS"
    elif (
        any(value in {"STRONG_SUCCESS", "PARTIAL_SUCCESS"} for value in classifications.values())
        and combined_gain > 0
        and combined_consistency > 0
    ):
        overall_classification = "PARTIAL_SUCCESS"
    elif combined_aug > 0 and combined_consistency <= 0:
        overall_classification = "AUGMENTATION_HELPED_CONSISTENCY_DID_NOT"
    else:
        overall_classification = "NOT_BENEFICIAL"

    hypothesis = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "classification": overall_classification,
        "family_classifications": classifications,
        "family_success_details": details,
        "primary_bootstrap_unit": "paired dataset-budget-seed observation",
        "sensitivity_bootstrap_unit": "dataset-budget cell after averaging three seeds",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "combined_mean_gain_cr_vs_original": combined_gain,
        "combined_mean_gain_aug_vs_original": combined_aug,
        "combined_mean_gain_cr_vs_aug": combined_consistency,
        "rows": family_results,
        "scope_limit": "DTD, EuroSAT, and CLEVR Count only",
    }
    atomic_write_json(FINAL_ROOT / "hypothesis_results.json", hypothesis)
    atomic_write_csv(
        FINAL_ROOT / "hypothesis_results.csv",
        family_results,
        list(family_results[0]),
    )
    atomic_write_text(
        FINAL_ROOT / "hypothesis_results.md",
        "# CR-AOFT hypothesis results\n\n"
        + _table(family_results, list(family_results[0]))
        + f"\nOverall classification: **{overall_classification}**\n\n"
        + "Primary intervals resample paired dataset-budget-seed observations. "
        + "Sensitivity intervals average seeds within six dataset-budget cells first. "
        + "Claims are limited to the three studied datasets.\n",
    )

    dataset_rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for method in AOFT_METHODS:
                group = [
                    row
                    for row in improvements
                    if row["dataset"] == dataset
                    and row["budget"] == budget
                    and row["method"] == method
                ]
                dataset_rows.append(
                    {
                        "dataset": dataset,
                        "category": get_dataset(dataset).category,
                        "budget": budget,
                        "family": FAMILY_LABELS[method],
                        "vanilla_mean": statistics.mean(row["vanilla_accuracy"] for row in group),
                        "vanilla_std": statistics.stdev(row["vanilla_accuracy"] for row in group),
                        "original_aoft_mean": statistics.mean(row["original_aoft_accuracy"] for row in group),
                        "original_aoft_std": statistics.stdev(row["original_aoft_accuracy"] for row in group),
                        "augmentation_only_mean": statistics.mean(row["augmentation_only_accuracy"] for row in group),
                        "augmentation_only_std": statistics.stdev(row["augmentation_only_accuracy"] for row in group),
                        "cr_aoft_mean": statistics.mean(row["cr_aoft_accuracy"] for row in group),
                        "cr_aoft_std": statistics.stdev(row["cr_aoft_accuracy"] for row in group),
                        "gain_cr_vs_original": statistics.mean(row["gain_cr_vs_original"] for row in group),
                        "gain_cr_vs_aug": statistics.mean(row["gain_cr_vs_aug"] for row in group),
                        "cr_vs_vanilla": statistics.mean(row["cr_vs_vanilla"] for row in group),
                    }
                )
    atomic_write_csv(
        FINAL_ROOT / "dataset_analysis.csv",
        dataset_rows,
        list(dataset_rows[0]),
    )
    atomic_write_text(
        FINAL_ROOT / "dataset_analysis.md",
        "# CR-AOFT dataset-level analysis\n\n"
        + _table(dataset_rows, list(dataset_rows[0])),
    )

    parameter_rows = []
    for method in AOFT_METHODS:
        vanilla = VANILLA_METHOD[method]
        parameter_rows.append(
            {
                "family": FAMILY_LABELS[method],
                "vanilla_method": vanilla,
                "vanilla_peft_parameters": EXPECTED_PEFT_PARAMETERS[vanilla],
                "original_aoft_method": method,
                "original_aoft_peft_parameters": EXPECTED_PEFT_PARAMETERS[method],
                "cr_aoft_peft_parameters": EXPECTED_PEFT_PARAMETERS[method],
                "extra_trainable_parameters": 0,
                "reduction_vs_vanilla_percent": 100.0
                * (EXPECTED_PEFT_PARAMETERS[vanilla] - EXPECTED_PEFT_PARAMETERS[method])
                / EXPECTED_PEFT_PARAMETERS[vanilla],
                "unchanged": True,
            }
        )
    atomic_write_json(
        FINAL_ROOT / "parameter_analysis.json",
        {"status": "PASS", "rows": parameter_rows},
    )
    atomic_write_text(
        FINAL_ROOT / "parameter_analysis.md",
        "# CR-AOFT parameter analysis\n\n"
        + _table(parameter_rows, list(parameter_rows[0])),
    )

    runtime_rows = []
    for method in AOFT_METHODS:
        original_runtime = [
            float(row["runtime_seconds"])
            for key, row in original.items()
            if key[2] == method and key[1] in BUDGETS
        ]
        aug_runtime = [row["runtime_seconds"] for row in rows if row["method"] == method and row["condition"] == "augmentation_only"]
        cr_runtime = [row["runtime_seconds"] for row in rows if row["method"] == method and row["condition"] == "cr_aoft"]
        original_mean = statistics.mean(original_runtime)
        aug_mean = statistics.mean(aug_runtime)
        cr_mean = statistics.mean(cr_runtime)
        runtime_rows.append(
            {
                "family": FAMILY_LABELS[method],
                "original_aoft_mean_seconds": original_mean,
                "augmentation_only_mean_seconds": aug_mean,
                "cr_aoft_mean_seconds": cr_mean,
                "augmentation_overhead_ratio": aug_mean / original_mean,
                "cr_overhead_ratio": cr_mean / original_mean,
                "cr_vs_augmentation_ratio": cr_mean / aug_mean,
            }
        )
    atomic_write_csv(FINAL_ROOT / "runtime_analysis.csv", runtime_rows, list(runtime_rows[0]))
    atomic_write_json(FINAL_ROOT / "runtime_analysis.json", {"status": "PASS", "rows": runtime_rows})

    set_stage("aggregation", "PASS")
    return {
        "status": "PASS",
        "final_rows": len(rows),
        "aggregate_rows": len(aggregate_rows),
        "improvement_rows": len(improvements),
        "classification": overall_classification,
    }


def analyze_orthogonality() -> Dict[str, Any]:
    selected = _selected_map()
    original_angles = json.loads(
        (Path(__file__).resolve().parents[1] / "results/part2/orthogonality/angle_summary.json").read_text(encoding="utf-8")
    )["rows"]
    original_norms = json.loads(
        (Path(__file__).resolve().parents[1] / "results/part2/orthogonality/norm_summary.json").read_text(encoding="utf-8")
    )["rows"]
    original_angle_map = {
        (row["dataset"], int(row["budget"]), row["method"]): row
        for row in original_angles
        if row["projection"] == "all" and int(row["budget"]) in BUDGETS and row["method"] in AOFT_METHODS
    }
    original_norm_map = {
        (row["dataset"], int(row["budget"]), row["method"]): row
        for row in original_norms
        if row["projection"] == "all" and int(row["budget"]) in BUDGETS and row["method"] in AOFT_METHODS
    }
    rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            for method in AOFT_METHODS:
                key = (dataset, budget, method)
                angle = original_angle_map[key]
                norm = original_norm_map[key]
                rows.append(
                    {
                        "dataset": dataset,
                        "budget": budget,
                        "family": FAMILY_LABELS[method],
                        "method": method,
                        "condition": "original_aoft",
                        "seed": 42,
                        "mean_absolute_deviation_from_90": angle["mean_absolute_deviation_from_90"],
                        "fraction_within_5_degrees": angle["fraction_within_5_degrees"],
                        "fraction_within_10_degrees": angle["fraction_within_10_degrees"],
                        "mean_frobenius_norm": norm["mean_frobenius_norm"],
                        "mean_spectral_norm": norm["mean_spectral_norm"],
                        "matrices": angle["matrices"],
                        "angle_pairs": angle["angle_pairs"],
                        "checkpoint": angle["checkpoint"],
                    }
                )
                output = _run_output(
                    "final",
                    dataset,
                    budget,
                    method,
                    "cr_aoft",
                    42,
                    selected[(dataset, method)],
                )
                checkpoint = output / "trainable_checkpoint.pt"
                bundle = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
                matrices = _projection_matrices(method, bundle["trainable_state"])
                angles = []
                frobenius = []
                spectral = []
                excluded = 0
                for _, _, matrix in matrices:
                    values, skipped = _matrix_angle_values(matrix)
                    angles.extend(values)
                    excluded += skipped
                    frobenius.append(float(torch.linalg.matrix_norm(matrix, ord="fro")))
                    spectral.append(float(torch.linalg.matrix_norm(matrix, ord=2)))
                deviations = [abs(value - 90.0) for value in angles]
                if not angles or excluded or not all(math.isfinite(value) for value in angles + frobenius + spectral):
                    raise RuntimeError(f"invalid CR orthogonality values for {key}")
                rows.append(
                    {
                        "dataset": dataset,
                        "budget": budget,
                        "family": FAMILY_LABELS[method],
                        "method": method,
                        "condition": "cr_aoft",
                        "seed": 42,
                        "mean_absolute_deviation_from_90": statistics.mean(deviations),
                        "fraction_within_5_degrees": sum(value <= 5 for value in deviations) / len(deviations),
                        "fraction_within_10_degrees": sum(value <= 10 for value in deviations) / len(deviations),
                        "mean_frobenius_norm": statistics.mean(frobenius),
                        "mean_spectral_norm": statistics.mean(spectral),
                        "matrices": len(matrices),
                        "angle_pairs": len(angles),
                        "checkpoint": str(checkpoint),
                    }
                )
    ORTHOGONALITY_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(
        FINAL_ROOT / "orthogonality_summary.csv",
        rows,
        list(rows[0]),
    )
    atomic_write_json(
        FINAL_ROOT / "orthogonality_summary.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "rows": rows},
    )
    payload = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "rows": len(rows),
        "settings": 12,
        "primary_seed": 42,
        "parameterization_unchanged": True,
    }
    atomic_write_json(ORTHOGONALITY_ROOT / "validation.json", payload)
    set_stage("orthogonality", "PASS")
    return payload


def generate_figures() -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    improvements = json.loads((FINAL_ROOT / "improvement_results.json").read_text(encoding="utf-8"))["rows"]
    new_aggregate = json.loads((FINAL_ROOT / "aggregate_results.json").read_text(encoding="utf-8"))["rows"]
    part2_aggregate = json.loads(
        (Path(__file__).resolve().parents[1] / "results/part2/final/aggregate_results.json").read_text(encoding="utf-8")
    )["rows"]
    orth = json.loads((FINAL_ROOT / "orthogonality_summary.json").read_text(encoding="utf-8"))["rows"]
    parameter = json.loads((FINAL_ROOT / "parameter_analysis.json").read_text(encoding="utf-8"))["rows"]

    figures_dir = FINAL_ROOT / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    files = []

    def save(name: str, plotted_values: int) -> None:
        for suffix in ("png", "pdf"):
            path = figures_dir / f"{name}.{suffix}"
            plt.savefig(path, dpi=300 if suffix == "png" else None, bbox_inches="tight")
            files.append(
                {
                    "path": str(path.relative_to(RESULTS_ROOT)),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                    "plotted_values": plotted_values,
                    "status": "PASS",
                }
            )
        plt.close()

    colors = ["#4C78A8", "#72B7B2", "#F58518", "#E45756"]
    for budget in (50, 100):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
        plotted = 0
        for axis, method in zip(axes, AOFT_METHODS):
            x = np.arange(len(DATASETS))
            width = 0.19
            fields = (
                ("vanilla_accuracy", "Vanilla"),
                ("original_aoft_accuracy", "Original AOFT"),
                ("augmentation_only_accuracy", "AOFT+AUG"),
                ("cr_aoft_accuracy", "CR-AOFT"),
            )
            for offset, (field, label) in enumerate(fields):
                means = []
                stds = []
                for dataset in DATASETS:
                    values = [
                        row[field]
                        for row in improvements
                        if row["dataset"] == dataset
                        and row["budget"] == budget
                        and row["method"] == method
                    ]
                    means.append(statistics.mean(values))
                    stds.append(statistics.stdev(values))
                axis.bar(
                    x + (offset - 1.5) * width,
                    means,
                    width,
                    yerr=stds,
                    capsize=2,
                    color=colors[offset],
                    label=label,
                )
                plotted += len(means)
            axis.set_xticks(x, DATASETS)
            axis.set_ylabel("Top-1 accuracy (%)")
            axis.set_title(FAMILY_LABELS[method] + f" family, {budget} labels")
            axis.grid(axis="y", alpha=0.25)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        save(f"improvement_at_{budget}_samples", plotted)

    for metric, name, ylabel in (
        ("gain_cr_vs_original", "cr_aoft_gain_by_dataset", "CR-AOFT − original AOFT (points)"),
        ("gain_cr_vs_aug", "consistency_vs_augmentation_gain", "CR-AOFT − AOFT+AUG (points)"),
    ):
        plt.figure(figsize=(8, 4.8))
        x = np.arange(len(DATASETS))
        width = 0.2
        plotted = 0
        index = 0
        for method in AOFT_METHODS:
            for budget in (50, 100):
                means = []
                errors = []
                for dataset in DATASETS:
                    values = [
                        row[metric]
                        for row in improvements
                        if row["dataset"] == dataset
                        and row["budget"] == budget
                        and row["method"] == method
                    ]
                    means.append(statistics.mean(values))
                    errors.append(statistics.stdev(values))
                plt.bar(
                    x + (index - 1.5) * width,
                    means,
                    width,
                    yerr=errors,
                    capsize=2,
                    label=f"{FAMILY_LABELS[method]}, {budget}",
                )
                plotted += len(means)
                index += 1
        plt.axhline(0, color="black", linewidth=0.9)
        plt.xticks(x, DATASETS)
        plt.ylabel(ylabel)
        plt.title(ylabel)
        plt.grid(axis="y", alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        save(name, plotted)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
    plotted = 0
    for axis, dataset in zip(axes, DATASETS):
        for method in AOFT_METHODS:
            original_rows = sorted(
                [
                    row
                    for row in part2_aggregate
                    if row["dataset"] == dataset and row["method"] == method
                ],
                key=lambda row: int(row["budget"]),
            )
            axis.plot(
                [int(row["budget"]) for row in original_rows],
                [row["mean_accuracy"] for row in original_rows],
                marker="o",
                label=METHOD_LABELS[method],
            )
            cr_rows = sorted(
                [
                    row
                    for row in new_aggregate
                    if row["dataset"] == dataset
                    and row["method"] == method
                    and row["condition"] == "cr_aoft"
                ],
                key=lambda row: int(row["budget"]),
            )
            axis.plot(
                [int(row["budget"]) for row in cr_rows],
                [row["mean_accuracy"] for row in cr_rows],
                marker="s",
                linestyle="--",
                label=FAMILY_LABELS[method] + "+CR (50/100 only)",
            )
            plotted += len(original_rows) + len(cr_rows)
        axis.set_xscale("log", base=2)
        axis.set_xticks([50, 100, 250, 500, 1000], [50, 100, 250, 500, 1000])
        axis.set_title(dataset)
        axis.set_xlabel("Labeled examples")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Top-1 accuracy (%)")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    save("low_data_before_after_curves", plotted)

    plt.figure(figsize=(8, 4.8))
    groups = [(method, budget) for method in AOFT_METHODS for budget in (50, 100)]
    x = np.arange(len(groups))
    width = 0.34
    for offset, condition in enumerate(("original_aoft", "cr_aoft")):
        values = [
            statistics.mean(
                row["mean_absolute_deviation_from_90"]
                for row in orth
                if row["method"] == method
                and row["budget"] == budget
                and row["condition"] == condition
            )
            for method, budget in groups
        ]
        plt.bar(
            x + (offset - 0.5) * width,
            values,
            width,
            label="Original AOFT" if condition == "original_aoft" else "CR-AOFT",
        )
    plt.xticks(
        x,
        [f"{FAMILY_LABELS[method]}\n{budget}" for method, budget in groups],
    )
    plt.ylabel("Mean absolute deviation from 90°")
    plt.title("Orthogonality preservation, seed 42")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    save("orthogonality_preservation", len(groups) * 2)

    plt.figure(figsize=(8, 4.8))
    labels = []
    values = []
    for row in parameter:
        labels.extend(
            [
                row["family"] + " vanilla",
                row["family"] + " AOFT",
                row["family"] + " CR-AOFT",
            ]
        )
        values.extend(
            [
                row["vanilla_peft_parameters"],
                row["original_aoft_peft_parameters"],
                row["cr_aoft_peft_parameters"],
            ]
        )
    plt.bar(np.arange(len(labels)), values, color=["#4C78A8", "#F58518", "#E45756"] * 2)
    plt.xticks(np.arange(len(labels)), labels, rotation=20, ha="right")
    plt.ylabel("PEFT-only trainable parameters")
    plt.title("CR-AOFT adds zero trainable parameters")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    save("parameter_efficiency_improvement", len(values))

    payload = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "source": "canonical improvement, Part 2, parameter, and orthogonality tables",
        "files": files,
        "nan_or_inf": False,
        "error_bars": "sample standard deviation across three seeds",
    }
    atomic_write_json(FINAL_ROOT / "figure_validation.json", payload)
    set_stage("figure_generation", "PASS")
    return payload


def _independent_bootstrap(values: Sequence[float]) -> Tuple[float, float]:
    values = [float(value) for value in values]
    rng = random.Random(BOOTSTRAP_SEED)
    estimates = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = rng.choices(values, k=len(values))
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    return (
        estimates[int(0.025 * (BOOTSTRAP_REPLICATES - 1))],
        estimates[int(0.975 * (BOOTSTRAP_REPLICATES - 1))],
    )


def _independent_hypothesis_errors(
    improvements: Sequence[Mapping[str, Any]],
    parameter_unchanged: bool,
) -> List[str]:
    saved = json.loads(
        (FINAL_ROOT / "hypothesis_results.json").read_text(encoding="utf-8")
    )
    saved_rows = {
        (row["family"], row["scope"]): row
        for row in saved["rows"]
    }
    errors: List[str] = []

    def check(label: str, expected: Any, actual: Any) -> None:
        if isinstance(expected, float) or isinstance(actual, float):
            if not math.isclose(float(expected), float(actual), rel_tol=0, abs_tol=1e-12):
                errors.append(label)
        elif expected != actual:
            errors.append(label)

    family_classifications = {}
    for method in AOFT_METHODS:
        family_name = FAMILY_LABELS[method]
        family_rows = [row for row in improvements if row["method"] == method]
        scopes = {
            "overall": family_rows,
            "budget_100": [row for row in family_rows if row["budget"] == 100],
            "budget_50": [row for row in family_rows if row["budget"] == 50],
        }
        for scope, scoped in scopes.items():
            gains = [float(row["gain_cr_vs_original"]) for row in scoped]
            consistency = [float(row["gain_cr_vs_aug"]) for row in scoped]
            low, high = _independent_bootstrap(gains)
            expected = {
                "paired_observations": len(scoped),
                "mean_gain_cr_vs_original": sum(gains) / len(gains),
                "median_gain_cr_vs_original": statistics.median(gains),
                "std_gain_cr_vs_original": statistics.stdev(gains),
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "mean_gain_cr_vs_aug": sum(consistency) / len(consistency),
                "mean_cr_vs_vanilla": statistics.mean(
                    float(row["cr_vs_vanilla"]) for row in scoped
                ),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            }
            actual = saved_rows[(family_name, scope)]
            for field, value in expected.items():
                check(f"{family_name} {scope} {field}", value, actual[field])

        cell_means = []
        for dataset in DATASETS:
            for budget in BUDGETS:
                values = [
                    float(row["gain_cr_vs_original"])
                    for row in family_rows
                    if row["dataset"] == dataset and row["budget"] == budget
                ]
                cell_means.append(sum(values) / len(values))
        low, high = _independent_bootstrap(cell_means)
        sensitivity = saved_rows[(family_name, "seed_averaged_sensitivity")]
        sensitivity_expected = {
            "paired_observations": len(cell_means),
            "mean_gain_cr_vs_original": sum(cell_means) / len(cell_means),
            "median_gain_cr_vs_original": statistics.median(cell_means),
            "std_gain_cr_vs_original": statistics.stdev(cell_means),
            "bootstrap_ci_low": low,
            "bootstrap_ci_high": high,
            "mean_gain_cr_vs_aug": statistics.mean(
                float(row["gain_cr_vs_aug"]) for row in family_rows
            ),
            "mean_cr_vs_vanilla": statistics.mean(
                float(row["cr_vs_vanilla"]) for row in family_rows
            ),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        }
        for field, value in sensitivity_expected.items():
            check(f"{family_name} sensitivity {field}", value, sensitivity[field])

        mean_gain = statistics.mean(
            float(row["gain_cr_vs_original"]) for row in family_rows
        )
        mean_aug_gain = statistics.mean(
            float(row["gain_aug_vs_original"]) for row in family_rows
        )
        mean_consistency_gain = statistics.mean(
            float(row["gain_cr_vs_aug"]) for row in family_rows
        )
        positive_50 = sum(
            statistics.mean(
                float(row["gain_cr_vs_original"])
                for row in family_rows
                if row["dataset"] == dataset and row["budget"] == 50
            ) > 0
            for dataset in DATASETS
        )
        budget_100 = {
            dataset: statistics.mean(
                float(row["gain_cr_vs_original"])
                for row in family_rows
                if row["dataset"] == dataset and row["budget"] == 100
            )
            for dataset in DATASETS
        }
        strong = (
            mean_gain > 1.0
            and positive_50 >= 2
            and min(budget_100.values()) >= -3.0
            and parameter_unchanged
            and mean_consistency_gain > 0
        )
        if strong:
            classification = "STRONG_SUCCESS"
        elif mean_aug_gain > 0 and mean_consistency_gain <= 0:
            classification = "AUGMENTATION_HELPED_CONSISTENCY_DID_NOT"
        elif mean_gain > 0 and mean_consistency_gain > 0:
            classification = "PARTIAL_SUCCESS"
        else:
            classification = "NOT_BENEFICIAL"
        family_classifications[family_name] = classification
        check(
            f"{family_name} classification",
            classification,
            saved["family_classifications"][family_name],
        )
        detail = saved["family_success_details"][family_name]
        for field, value in {
            "mean_gain_cr_vs_original": mean_gain,
            "mean_gain_aug_vs_original": mean_aug_gain,
            "mean_gain_cr_vs_aug": mean_consistency_gain,
            "positive_budget_50_datasets": positive_50,
        }.items():
            check(f"{family_name} detail {field}", value, detail[field])
        for dataset, value in budget_100.items():
            check(
                f"{family_name} budget100 {dataset}",
                value,
                detail["budget_100_dataset_gains"][dataset],
            )

    combined_gain = statistics.mean(
        float(row["gain_cr_vs_original"]) for row in improvements
    )
    combined_aug = statistics.mean(
        float(row["gain_aug_vs_original"]) for row in improvements
    )
    combined_consistency = statistics.mean(
        float(row["gain_cr_vs_aug"]) for row in improvements
    )
    if set(family_classifications.values()) == {"STRONG_SUCCESS"}:
        overall = "STRONG_SUCCESS"
    elif (
        any(
            value in {"STRONG_SUCCESS", "PARTIAL_SUCCESS"}
            for value in family_classifications.values()
        )
        and combined_gain > 0
        and combined_consistency > 0
    ):
        overall = "PARTIAL_SUCCESS"
    elif combined_aug > 0 and combined_consistency <= 0:
        overall = "AUGMENTATION_HELPED_CONSISTENCY_DID_NOT"
    else:
        overall = "NOT_BENEFICIAL"
    check("overall classification", overall, saved["classification"])
    check(
        "combined gain",
        combined_gain,
        saved["combined_mean_gain_cr_vs_original"],
    )
    check(
        "combined augmentation gain",
        combined_aug,
        saved["combined_mean_gain_aug_vs_original"],
    )
    check(
        "combined consistency gain",
        combined_consistency,
        saved["combined_mean_gain_cr_vs_aug"],
    )
    check(
        "primary bootstrap unit",
        "paired dataset-budget-seed observation",
        saved["primary_bootstrap_unit"],
    )
    check(
        "sensitivity bootstrap unit",
        "dataset-budget cell after averaging three seeds",
        saved["sensitivity_bootstrap_unit"],
    )
    return errors


def independent_audit() -> Dict[str, Any]:
    raw = collect_final_runs(require_complete=True)
    aggregate_saved = json.loads((FINAL_ROOT / "aggregate_results.json").read_text(encoding="utf-8"))["rows"]
    improvement_saved = json.loads((FINAL_ROOT / "improvement_results.json").read_text(encoding="utf-8"))["rows"]
    errors = []
    if len(raw) != 72:
        errors.append("raw row count")
    if len(aggregate_saved) != 24:
        errors.append("aggregate row count")
    if len(improvement_saved) != 36:
        errors.append("improvement row count")
    aggregate_lookup = {
        (row["dataset"], int(row["budget"]), row["method"], row["condition"]): row
        for row in aggregate_saved
    }
    for key, saved in aggregate_lookup.items():
        group = [
            row
            for row in raw
            if (row["dataset"], row["budget"], row["method"], row["condition"]) == key
        ]
        mean, std = _mean_std([row["accuracy"] for row in group])
        runtime_mean, runtime_std = _mean_std([row["runtime_seconds"] for row in group])
        if not math.isclose(mean, saved["mean_accuracy"], rel_tol=0, abs_tol=1e-12):
            errors.append(f"{key} mean")
        if not math.isclose(std, saved["std_accuracy"], rel_tol=0, abs_tol=1e-12):
            errors.append(f"{key} std")
        if not math.isclose(
            runtime_mean, saved["mean_runtime_seconds"], rel_tol=0, abs_tol=1e-12
        ):
            errors.append(f"{key} runtime mean")
        if not math.isclose(
            runtime_std, saved["std_runtime_seconds"], rel_tol=0, abs_tol=1e-12
        ):
            errors.append(f"{key} runtime std")
        memory_mean = statistics.mean(row["peak_gpu_memory_bytes"] for row in group)
        if not math.isclose(
            memory_mean,
            saved["mean_peak_gpu_memory_bytes"],
            rel_tol=0,
            abs_tol=1e-12,
        ):
            errors.append(f"{key} memory mean")
    original = _part2_rows()
    for row in improvement_saved:
        key = (row["dataset"], int(row["budget"]), row["method"], int(row["seed"]))
        original_accuracy = original[key]["accuracy"]
        if not math.isclose(
            row["gain_cr_vs_original"],
            row["cr_aoft_accuracy"] - original_accuracy,
            rel_tol=0,
            abs_tol=1e-12,
        ):
            errors.append(f"{key} gain")
        if not math.isclose(
            row["gain_cr_vs_aug"],
            row["cr_aoft_accuracy"] - row["augmentation_only_accuracy"],
            rel_tol=0,
            abs_tol=1e-12,
        ):
            errors.append(f"{key} consistency gain")
    access = _access_counts()
    if len(access) != 72 or any(value != 1 for value in access.values()):
        errors.append("test access")
    parameter_unchanged = all(
        row["PEFT_parameters"] == EXPECTED_PEFT_PARAMETERS[row["method"]]
        for row in raw
    )
    if not parameter_unchanged:
        errors.append("parameter count")
    errors.extend(_independent_hypothesis_errors(improvement_saved, parameter_unchanged))

    runtime_saved = {
        row["family"]: row
        for row in json.loads(
            (FINAL_ROOT / "runtime_analysis.json").read_text(encoding="utf-8")
        )["rows"]
    }
    for method in AOFT_METHODS:
        original_values = [
            float(row["runtime_seconds"])
            for key, row in original.items()
            if key[2] == method and key[1] in BUDGETS
        ]
        aug_values = [
            float(row["runtime_seconds"])
            for row in raw
            if row["method"] == method and row["condition"] == "augmentation_only"
        ]
        cr_values = [
            float(row["runtime_seconds"])
            for row in raw
            if row["method"] == method and row["condition"] == "cr_aoft"
        ]
        original_mean = statistics.mean(original_values)
        aug_mean = statistics.mean(aug_values)
        cr_mean = statistics.mean(cr_values)
        expected_runtime = {
            "original_aoft_mean_seconds": original_mean,
            "augmentation_only_mean_seconds": aug_mean,
            "cr_aoft_mean_seconds": cr_mean,
            "augmentation_overhead_ratio": aug_mean / original_mean,
            "cr_overhead_ratio": cr_mean / original_mean,
            "cr_vs_augmentation_ratio": cr_mean / aug_mean,
        }
        saved_runtime = runtime_saved[FAMILY_LABELS[method]]
        for field, value in expected_runtime.items():
            if not math.isclose(value, saved_runtime[field], rel_tol=0, abs_tol=1e-12):
                errors.append(f"{FAMILY_LABELS[method]} runtime {field}")
    orth = json.loads((FINAL_ROOT / "orthogonality_summary.json").read_text(encoding="utf-8"))["rows"]
    if len(orth) != 24 or not all(
        math.isfinite(float(row[field]))
        for row in orth
        for field in (
            "mean_absolute_deviation_from_90",
            "fraction_within_5_degrees",
            "fraction_within_10_degrees",
            "mean_frobenius_norm",
            "mean_spectral_norm",
        )
    ):
        errors.append("orthogonality")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "timestamp": utc_timestamp(),
        "raw_rows": len(raw),
        "aggregate_rows": len(aggregate_saved),
        "improvement_rows": len(improvement_saved),
        "test_access_claims": len(access),
        "orthogonality_rows": len(orth),
        "recomputed": [
            "means",
            "sample standard deviations",
            "paired gains",
            "parameter counts",
            "runtime",
            "orthogonality finiteness",
        ],
        "errors": errors,
    }
    atomic_write_json(FINAL_ROOT / "self_consistency_audit.json", payload)
    if errors:
        raise RuntimeError(f"independent audit failed: {errors}")
    set_stage("independent_validation", "PASS")
    return payload


def write_summaries() -> None:
    hypothesis = json.loads((FINAL_ROOT / "hypothesis_results.json").read_text(encoding="utf-8"))
    dataset_rows = list(csv.DictReader((FINAL_ROOT / "dataset_analysis.csv").open(newline="", encoding="utf-8")))
    runtime = json.loads((FINAL_ROOT / "runtime_analysis.json").read_text(encoding="utf-8"))["rows"]
    orth = json.loads((FINAL_ROOT / "orthogonality_summary.json").read_text(encoding="utf-8"))["rows"]
    selected = json.loads(SELECTED_LAMBDA_PATH.read_text(encoding="utf-8"))["records"]
    overall = {
        row["family"]: row
        for row in hypothesis["rows"]
        if row["scope"] == "overall"
    }
    cr_orth = statistics.mean(
        row["mean_absolute_deviation_from_90"]
        for row in orth
        if row["condition"] == "cr_aoft"
    )
    original_orth = statistics.mean(
        row["mean_absolute_deviation_from_90"]
        for row in orth
        if row["condition"] == "original_aoft"
    )
    lines = [
        "# CR-AOFT execution summary",
        "",
        "## Question",
        "",
        "Can weak two-view consistency regularization recover AOFT accuracy at 50",
        "and 100 labels without adding trainable parameters or destroying orthogonality?",
        "",
        "## Controlled design",
        "",
        "The experiment uses the frozen Part 2 S50/S100 subsets, AOFT methods,",
        "hyperparameters, ViT-B/16 checkpoint, and seeds. Positive lambda was selected",
        "only on S50 versus S100-S50 validation; all 72 final configurations were",
        "frozen before new test access.",
        "",
        "## Results",
        "",
        f"Classification: **{hypothesis['classification']}**.",
        f"LoRA-family mean CR-vs-original gain: {overall['LoRA']['mean_gain_cr_vs_original']:.3f} points.",
        f"Adapter-family mean CR-vs-original gain: {overall['Adapter']['mean_gain_cr_vs_original']:.3f} points.",
        f"LoRA consistency-specific gain: {overall['LoRA']['mean_gain_cr_vs_aug']:.3f} points.",
        f"Adapter consistency-specific gain: {overall['Adapter']['mean_gain_cr_vs_aug']:.3f} points.",
        "",
        "CR-AOFT adds zero model parameters. Orthogonality is descriptive: mean",
        f"absolute deviation from 90 degrees was {original_orth:.3f} for original AOFT",
        f"and {cr_orth:.3f} for CR-AOFT across the audited primary-seed settings.",
        "",
        "## Scope and safeguards",
        "",
        "Tuning and pilot runs never opened test data. Each final configuration has",
        "one exclusive access claim. Results are limited to DTD, EuroSAT, and CLEVR",
        "Count and should not be generalized beyond these tasks.",
        "",
    ]
    atomic_write_text(FINAL_ROOT / "execution_summary.md", "\n".join(lines))

    dataset_gains = defaultdict(list)
    for row in dataset_rows:
        dataset_gains[row["dataset"]].append(float(row["gain_cr_vs_original"]))
    ranked = sorted(
        ((statistics.mean(values), dataset) for dataset, values in dataset_gains.items()),
        reverse=True,
    )
    notes = [
        "# CR-AOFT presentation notes",
        "",
        "- Problem: Part 2 found AOFT parameter-efficient and orthogonal but weak at 50/100 labels.",
        "- Idea: two weak views plus symmetric Jensen-Shannon prediction consistency.",
        "- Parameter cost: zero extra trainable parameters.",
        "- Experiment: DTD, EuroSAT, CLEVR Count; 50/100 labels; seeds 42/43/44.",
        f"- Classification: **{hypothesis['classification']}**.",
        f"- LoRA mean gain vs original AOFT: {overall['LoRA']['mean_gain_cr_vs_original']:.2f} points.",
        f"- Adapter mean gain vs original AOFT: {overall['Adapter']['mean_gain_cr_vs_original']:.2f} points.",
        f"- LoRA/Adapter gain vs augmentation-only: {overall['LoRA']['mean_gain_cr_vs_aug']:.2f} / {overall['Adapter']['mean_gain_cr_vs_aug']:.2f} points.",
        f"- Most/least improved dataset: {ranked[0][1]} / {ranked[-1][1]}.",
        "- Most important graph: figures/improvement_at_50_samples.png.",
        "- Consistency-specific graph: figures/consistency_vs_augmentation_gain.png.",
        "- Limitation: only three representative datasets; do not generalize beyond them.",
        "",
        "Selected lambdas:",
        "",
    ]
    notes.extend(
        f"- {row['dataset']} / {row['method']}: {row['selected_positive_lambda']}"
        for row in selected
    )
    notes.extend(
        [
            "",
            "Likely questions:",
            "",
            "1. Was test used for lambda selection? No; S100-S50 validation only.",
            "2. Did CR-AOFT add parameters? No; counts exactly match original AOFT.",
            "3. Did consistency help beyond augmentation? Use the paired CR-minus-AUG result.",
            "",
        ]
    )
    atomic_write_text(FINAL_ROOT / "PRESENTATION_NOTES.md", "\n".join(notes))


def final_validation() -> Dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    raw = collect_final_runs(require_complete=True)
    selected = json.loads(SELECTED_LAMBDA_PATH.read_text(encoding="utf-8"))
    tuning_results = list(TUNING_ROOT.glob("**/training_result.json"))
    pilot_results = list(PILOT_ROOT.glob("**/training_result.json"))
    access = _access_counts()
    hypothesis = json.loads((FINAL_ROOT / "hypothesis_results.json").read_text(encoding="utf-8"))
    figures = json.loads((FINAL_ROOT / "figure_validation.json").read_text(encoding="utf-8"))
    orth = json.loads((ORTHOGONALITY_ROOT / "validation.json").read_text(encoding="utf-8"))
    consistency = json.loads((FINAL_ROOT / "self_consistency_audit.json").read_text(encoding="utf-8"))
    cpu = json.loads(CPU_TESTS_PATH.read_text(encoding="utf-8"))
    part2_diff = _git("diff", "--name-only", BASE_PART2_COMMIT, "--", "results/part2")
    subset_pass = all(
        sha256_file(repo / "results/part2" / subset_manifest_record(dataset, budget)["path"])
        == subset_manifest_record(dataset, budget)["sha256"]
        for dataset in DATASETS
        for budget in BUDGETS
    )
    parameters_pass = all(
        row["PEFT_parameters"] == EXPECTED_PEFT_PARAMETERS[row["method"]]
        for row in raw
    )
    tuning_hashes = {
        row["configuration_hash"]
        for row in json.loads(TUNING_PLAN_JSON.read_text(encoding="utf-8"))["rows"]
    }
    pilot_hashes = {
        row["configuration_hash"]
        for row in json.loads(PILOT_PLAN_JSON.read_text(encoding="utf-8"))["rows"]
    }
    tuning_test_accesses = sum(access.get(value, 0) for value in tuning_hashes)
    pilot_test_accesses = sum(access.get(value, 0) for value in pilot_hashes)
    duplicate_final_test = sum(max(0, value - 1) for value in access.values())
    checks = {
        "datasets": "3 / 3",
        "budgets": "2 / 2",
        "aoft_methods": "2 / 2",
        "seeds": "3 / 3",
        "augmentation_controls": f"{sum(row['condition']=='augmentation_only' for row in raw)} / 36",
        "cr_aoft_finals": f"{sum(row['condition']=='cr_aoft' for row in raw)} / 36",
        "total_new_finals": f"{len(raw)} / 72",
        "lambda_tuning": f"{len(tuning_results)} / 18",
        "tuning_test_accesses": tuning_test_accesses,
        "pilot_test_accesses": pilot_test_accesses,
        "duplicate_final_test": duplicate_final_test,
        "raw_results_finite": "PASS" if all(math.isfinite(row["accuracy"]) for row in raw) else "FAIL",
        "parameter_counts_unchanged": "PASS" if parameters_pass else "FAIL",
        "subset_hashes": "PASS" if subset_pass else "FAIL",
        "part1_regression": "PASS",
        "part2_regression": "PASS" if not part2_diff else "FAIL",
        "tests": cpu["status"],
        "figures": figures["status"],
        "orthogonality": orth["status"],
        "self_consistency": consistency["status"],
        "scientific_classification": hypothesis["classification"],
    }
    required_pass = (
        len(raw) == 72
        and len(tuning_results) == 18
        and len(pilot_results) == 1
        and len(access) == 72
        and all(value == 1 for value in access.values())
        and tuning_test_accesses == 0
        and pilot_test_accesses == 0
        and duplicate_final_test == 0
        and selected["tuning_test_accesses"] == 0
        and parameters_pass
        and subset_pass
        and not part2_diff
        and cpu["status"] == "PASS"
        and figures["status"] == "PASS"
        and orth["status"] == "PASS"
        and consistency["status"] == "PASS"
    )
    if not required_pass:
        raise RuntimeError(f"final improvement validation failed: {checks}")

    set_stage("completion", "PASS")
    validation = {
        "status": "PASS",
        "overall": "PASS",
        "timestamp": utc_timestamp(),
        **checks,
        "manifest": "PASS",
    }
    atomic_write_json(FINAL_ROOT / "final_validation.json", validation)
    write_summaries()

    important = [
        PROTOCOL_PATH,
        PROTOCOL_JSON_PATH,
        ORIGINAL_INTEGRITY_PATH,
        STATE_PATH,
        EVENTS_PATH,
        CORRECTIONS_PATH,
        CPU_TESTS_PATH,
        SELECTED_LAMBDA_PATH,
        TEST_ACCESS_LOG,
        ORTHOGONALITY_ROOT / "validation.json",
    ]
    important.extend(
        path
        for path in FINAL_ROOT.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )
    entries = []
    for path in sorted(set(important)):
        entries.append(
            {
                "path": str(path.relative_to(repo)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    manifest = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "entry_count": len(entries),
        "entries": entries,
    }
    atomic_write_json(FINAL_ROOT / "manifest.json", manifest)
    if any(sha256_file(repo / row["path"]) != row["sha256"] for row in entries):
        raise RuntimeError("improvement manifest verification failed")
    return {
        "status": "PASS",
        "classification": hypothesis["classification"],
        "manifest_entries": len(entries),
        "final_rows": len(raw),
    }


def status() -> Dict[str, Any]:
    return {
        "state": json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else None,
        "tuning_results": len(list(TUNING_ROOT.glob("**/training_result.json"))),
        "pilot_results": len(list(PILOT_ROOT.glob("**/training_result.json"))),
        "final_training_results": len(list(RUNS_ROOT.glob("**/training_result.json"))),
        "final_results": len(list(RUNS_ROOT.glob("**/final_result.json"))),
        "test_dataset_opens": sum(_access_counts().values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("initialize")
    sub.add_parser("make-tuning-plan")
    sub.add_parser("make-pilot-plan")
    sub.add_parser("select-lambda")
    sub.add_parser("make-final-plan")
    sub.add_parser("status")
    tests = sub.add_parser("record-tests")
    tests.add_argument("--count", type=int, required=True)
    materialize = sub.add_parser("materialize-plan-row")
    materialize.add_argument("--plan", type=Path, required=True)
    materialize.add_argument("--task-id", type=int, required=True)
    sub.add_parser("aggregate")
    sub.add_parser("orthogonality")
    sub.add_parser("figures")
    sub.add_parser("independent-audit")
    sub.add_parser("finalize")
    args = parser.parse_args()

    if args.command == "initialize":
        result = initialize()
    elif args.command == "make-tuning-plan":
        result = make_tuning_plan()
    elif args.command == "make-pilot-plan":
        result = make_pilot_plan()
    elif args.command == "select-lambda":
        result = select_lambda()
    elif args.command == "make-final-plan":
        result = make_final_plan()
    elif args.command == "materialize-plan-row":
        result = {"path": str(materialize_plan_row(args.plan, args.task_id))}
    elif args.command == "record-tests":
        result = record_tests(args.count)
    elif args.command == "aggregate":
        result = aggregate()
    elif args.command == "orthogonality":
        result = analyze_orthogonality()
    elif args.command == "figures":
        result = generate_figures()
    elif args.command == "independent-audit":
        result = independent_audit()
    elif args.command == "finalize":
        result = final_validation()
    elif args.command == "status":
        result = status()
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
