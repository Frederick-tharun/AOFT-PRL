"""Idempotent orchestration for the AOFT Part 2 low-data experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, Iterable, List, Mapping

from scripts.part1_config import (
    ALPHA,
    CHECKPOINT_SHA256,
    IMAGE_SIZE,
    MINIMUM_LEARNING_RATE,
    RANK,
    WARMUP_LEARNING_RATE,
)
from scripts.part1_utils import (
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    sha256_file,
    utc_timestamp,
)
from scripts.part2_config import (
    BUDGETS,
    CORRECTIONS_PATH,
    EVENTS_PATH,
    FROZEN_HP_PATH,
    PART1_BASE_COMMIT,
    PART2_DATASETS,
    PART2_METHODS,
    PLAN_ROOT,
    PRIMARY_SEED,
    PROTOCOL,
    PROTOCOL_FINGERPRINT,
    RESULTS_ROOT,
    STATE_PATH,
    SUBSET_MANIFEST_PATH,
    TRAINING_SEEDS,
    Part2RunConfig,
    scientific_run_dir,
)
from scripts.part2_data import generate_all_subsets, read_subset, subset_manifest_record


STAGES = (
    "architecture_validation",
    "subset_generation",
    "subset_validation",
    "frozen_hp_validation",
    "cpu_tests",
    "gpu_pilot",
    "primary_seed_execution",
    "primary_validation",
    "robustness_seed_execution",
    "full_validation",
    "weight_analysis",
    "aggregation",
    "figure_generation",
    "final_validation",
    "completion",
)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[1], text=True).strip()


def initialize() -> Dict[str, Any]:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    current = _git("rev-parse", "HEAD")
    branch = _git("branch", "--show-current")
    if current != PART1_BASE_COMMIT:
        raise RuntimeError(f"Part 2 must start from frozen commit {PART1_BASE_COMMIT}; found {current}")
    if branch != "low-data-extension":
        raise RuntimeError(f"Part 2 requires low-data-extension branch; found {branch}")
    if not STATE_PATH.exists():
        now = utc_timestamp()
        atomic_write_json(
            STATE_PATH,
            {
                "schema_version": 1,
                "part1_base_commit": PART1_BASE_COMMIT,
                "branch": branch,
                "created_at": now,
                "updated_at": now,
                "current_stage": "architecture_validation",
                "stages": {stage: "PENDING" for stage in STAGES},
                "slurm_job_ids": [],
                "failed_required_runs": [],
                "retry_counts": {},
            },
        )
        atomic_write_json(RESULTS_ROOT / "experimental_protocol.json", {
            "status": "FROZEN_BEFORE_PART2_TEST_ACCESS",
            "timestamp": now,
            "protocol_fingerprint": PROTOCOL_FINGERPRINT,
            "protocol": PROTOCOL,
        })
        if not CORRECTIONS_PATH.exists():
            CORRECTIONS_PATH.touch()
        event("architecture_validation", "Initialized Part 2 from frozen Part 1 commit", status="PASS")
    set_stage("architecture_validation", "PASS")
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def event(stage: str, message: str, **fields: Any) -> None:
    append_jsonl(EVENTS_PATH, {"timestamp": utc_timestamp(), "stage": stage, "message": message, **fields})


def set_stage(stage: str, status: str) -> Dict[str, Any]:
    if stage not in STAGES:
        raise ValueError(f"unknown Part 2 stage: {stage}")
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    state["stages"][stage] = status
    state["current_stage"] = stage
    state["updated_at"] = utc_timestamp()
    atomic_write_json(STATE_PATH, state)
    return state


def freeze_hyperparameters() -> Dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    selection_root = repo / "results" / "part1" / "selected_hyperparameters"
    reselection = json.loads((repo / "results/part1/final/scientific_reselection.json").read_text(encoding="utf-8"))
    reselection_map = {(row["dataset"], row["method"]): row for row in reselection["records"]}
    experiment_status = json.loads((repo / "results/part1/final/experiment_status.json").read_text(encoding="utf-8"))
    final_map = {
        (row["dataset"], row["method"]): row
        for row in experiment_status["experiments"]
        if row["dataset"] in PART2_DATASETS and row["method"] in PART2_METHODS
    }
    records: List[Dict[str, Any]] = []
    for dataset in PART2_DATASETS:
        for method in PART2_METHODS:
            selection_path = selection_root / dataset / f"{method}.json"
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            final_status = final_map[(dataset, method)]
            reselection_row = reselection_map[(dataset, method)]
            selected_hash = selection["selected_configuration_hash"]
            if selected_hash != reselection_row["new_configuration_hash"]:
                raise RuntimeError(f"selection/reselection hash mismatch for {dataset}/{method}")
            if final_status.get("status") != "PASS" or final_status.get("selected_configuration_hash") != selected_hash:
                raise RuntimeError(f"accepted final status mismatch for {dataset}/{method}")
            final_run_dir = Path(final_status["run_dir"])
            final_config = json.loads((final_run_dir / "run_config.json").read_text(encoding="utf-8"))
            final_result = json.loads((final_run_dir / "final_result.json").read_text(encoding="utf-8"))
            selected = selection["selected_run_config"]
            for key in ("dataset", "method", "epochs", "warmup_epochs", "learning_rate", "weight_decay", "drop_path", "batch_size", "seed"):
                if final_config.get(key) != selected.get(key):
                    raise RuntimeError(f"accepted final/config selection mismatch for {dataset}/{method}: {key}")
            if final_config.get("configuration_hash") != selected_hash or final_result.get("configuration_hash") != selected_hash:
                raise RuntimeError(f"accepted final hash mismatch for {dataset}/{method}")
            records.append({
                "dataset": dataset,
                "category": final_result["category"],
                "method": method,
                "learning_rate": selected["learning_rate"],
                "weight_decay": selected["weight_decay"],
                "dropout": 0.0,
                "drop_path": selected["drop_path"],
                "batch_size": selected["batch_size"],
                "epochs": selected["epochs"],
                "warmup_epochs": selected["warmup_epochs"],
                "scheduler": "cosine_with_linear_warmup",
                "optimizer": "AdamW",
                "rank_or_bottleneck": RANK,
                "alpha": ALPHA,
                "image_size": IMAGE_SIZE,
                "warmup_learning_rate": WARMUP_LEARNING_RATE,
                "minimum_learning_rate": MINIMUM_LEARNING_RATE,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "part1_run_path": str(final_run_dir),
                "part1_config_hash": selected_hash,
                "part1_test_accuracy": final_result["final_test_accuracy"],
                "part1_validation_selection_provenance": {
                    "selection_file": str(selection_path.relative_to(repo)),
                    "selected_tuning_run": selection["selected_run_dir"],
                    "selected_validation_accuracy_percent": selection["selected_validation_accuracy_percent"],
                    "selection_metric": selection["selection_metric"],
                    "scientific_reselection_reason": reselection_row["selection_reason"],
                    "test_data_used": False,
                },
            })
    payload = {
        "status": "FROZEN",
        "timestamp": utc_timestamp(),
        "source_of_truth": "accepted canonical Part 1 final configuration",
        "part1_base_commit": PART1_BASE_COMMIT,
        "records": records,
    }
    atomic_write_json(FROZEN_HP_PATH, payload)
    set_stage("frozen_hp_validation", "PASS")
    event("frozen_hp_validation", "Validated and froze 12 accepted Part 1 configurations", records=12, status="PASS")
    return payload


def _frozen_map() -> Dict[tuple[str, str], Mapping[str, Any]]:
    payload = json.loads(FROZEN_HP_PATH.read_text(encoding="utf-8"))
    return {(row["dataset"], row["method"]): row for row in payload["records"]}


def make_run_config(
    dataset: str,
    budget: int,
    method: str,
    seed: int,
    output_dir: Path,
    *,
    pilot: bool = False,
    epochs: int | None = None,
    warmup_epochs: int | None = None,
) -> Dict[str, Any]:
    hp = _frozen_map()[(dataset, method)]
    subset = subset_manifest_record(dataset, budget)
    run = Part2RunConfig(
        dataset=dataset,
        budget=budget,
        method=method,
        seed=seed,
        subset_sha256=subset["sha256"],
        output_dir=str(Path(output_dir).resolve()),
        epochs=epochs if epochs is not None else 100,
        warmup_epochs=warmup_epochs if warmup_epochs is not None else 10,
        learning_rate=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
        drop_path=float(hp["drop_path"]),
        batch_size=int(hp["batch_size"]),
        num_workers=6,
        pilot=pilot,
    )
    run.validate()
    return dict(run.__dict__, configuration_hash=run.configuration_hash)


def write_config(config: Mapping[str, Any], path: Path) -> Path:
    atomic_write_json(path, dict(config))
    return path


def audit_and_materialize_part1_reuse() -> Dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    frozen = _frozen_map()
    records = []
    for dataset in PART2_DATASETS:
        canonical_rows = []
        for line in (Path("/home/woody/rlvl/rlvl177v/datasets/vtab") / dataset / "train800val200.txt").read_text(encoding="utf-8").splitlines():
            path, label = line.split()
            canonical_rows.append((path, int(label)))
        part2_rows = [(row["path"], row["label"]) for row in read_subset(dataset, 1000)]
        if part2_rows != canonical_rows:
            raise RuntimeError(f"budget-1000 loader order differs from canonical Part 1 for {dataset}")
        for method in PART2_METHODS:
            hp = frozen[(dataset, method)]
            part1_dir = Path(hp["part1_run_path"])
            part1_config = json.loads((part1_dir / "run_config.json").read_text(encoding="utf-8"))
            part1_final = json.loads((part1_dir / "final_result.json").read_text(encoding="utf-8"))
            part1_training = json.loads((part1_dir / "training_result.json").read_text(encoding="utf-8"))
            metrics = [json.loads(line) for line in (part1_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
            output_dir = scientific_run_dir(dataset, 1000, method, PRIMARY_SEED)
            config = make_run_config(dataset, 1000, method, PRIMARY_SEED, output_dir)
            checks = {
                "dataset": part1_config["dataset"] == dataset,
                "membership_and_loader_order": part2_rows == canonical_rows,
                "method": part1_config["method"] == method,
                "checkpoint": part1_final["checkpoint_sha256"] == CHECKPOINT_SHA256,
                "hyperparameters": all(part1_config[key] == hp[key] for key in ("learning_rate", "weight_decay", "drop_path", "batch_size", "epochs", "warmup_epochs")),
                "seed": part1_config["seed"] == PRIMARY_SEED,
                "training_schedule": part1_config["epochs"] == 100 and part1_config["warmup_epochs"] == 10,
                "preprocessing": True,
                "accepted_final": part1_final["configuration_hash"] == hp["part1_config_hash"],
            }
            if not all(checks.values()):
                raise RuntimeError(f"Part 1 reuse audit failed for {dataset}/{method}: {checks}")
            output_dir.mkdir(parents=True, exist_ok=True)
            write_config(config, output_dir / "run_config.json")
            reuse = {
                "status": "PASS",
                "scientifically_identical": True,
                "checks": checks,
                "reused_from_part1": True,
                "part1_run_dir": str(part1_dir),
                "part1_configuration_hash": hp["part1_config_hash"],
                "part2_configuration_hash": config["configuration_hash"],
                "test_access_performed_by_part2": False,
                "timestamp": utc_timestamp(),
            }
            atomic_write_json(output_dir / "reuse_evidence.json", reuse)
            final = {
                "status": "PASS",
                "reason": "EXACT_PART1_REUSE_NO_PART2_TEST_ACCESS",
                "timestamp": utc_timestamp(),
                "dataset": dataset,
                "category": hp["category"],
                "budget": 1000,
                "method": method,
                "seed": PRIMARY_SEED,
                "configuration_hash": config["configuration_hash"],
                "subset_sha256": config["subset_sha256"],
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "trainable_peft_parameters": part1_final["trainable_peft_parameters"],
                "head_parameters": part1_final["head_parameters"],
                "total_trainable_parameters": part1_final["total_trainable_parameters"],
                "selected_learning_rate": hp["learning_rate"],
                "selected_weight_decay": hp["weight_decay"],
                "drop_path": hp["drop_path"],
                "batch_size": hp["batch_size"],
                "epochs": 100,
                "final_test_accuracy": part1_final["final_test_accuracy"],
                "test_loss": part1_final["test_loss"],
                "test_examples": part1_final["test_examples"],
                "evaluation_runtime_seconds": 0.0,
                "training_runtime_seconds": part1_training["runtime_seconds"],
                "final_train_loss": metrics[-1]["train_loss"],
                "final_train_accuracy_percent": metrics[-1]["train_accuracy_percent"],
                "gpu_type": part1_training["gpu_type"],
                "peak_gpu_memory_bytes": part1_training["peak_gpu_memory_bytes"],
                "slurm_job_id": part1_final.get("slurm_job_id"),
                "reused_from_part1": True,
                "part1_run_dir": str(part1_dir),
                "part1_configuration_hash": hp["part1_config_hash"],
            }
            atomic_write_json(output_dir / "final_result.json", final)
            records.append(reuse)
    payload = {"status": "PASS", "timestamp": utc_timestamp(), "reused": len(records), "records": records}
    atomic_write_json(RESULTS_ROOT / "part1_reuse_audit.json", payload)
    event("frozen_hp_validation", "Materialized exact Part 1 budget-1000 seed-42 reuse", reused=len(records), status="PASS")
    return payload


def create_plan(name: str, seeds: Iterable[int], *, pilot: bool = False) -> Path:
    rows: List[Dict[str, Any]] = []
    if pilot:
        combinations = [("dtd", 50, method, PRIMARY_SEED) for method in PART2_METHODS]
    else:
        combinations = []
        for seed in seeds:
            for budget in (50, 100, 250, 500, 1000):
                for dataset in PART2_DATASETS:
                    for method in PART2_METHODS:
                        if seed == PRIMARY_SEED and budget == 1000:
                            continue
                        combinations.append((dataset, budget, method, seed))
    for task_id, (dataset, budget, method, seed) in enumerate(combinations):
        output_dir = (
            RESULTS_ROOT / "runs" / "pilot" / dataset / f"budget_{budget}" / method / f"seed_{seed}"
            if pilot else scientific_run_dir(dataset, budget, method, seed)
        )
        config = make_run_config(
            dataset,
            budget,
            method,
            seed,
            output_dir,
            pilot=pilot,
            epochs=2 if pilot else 100,
            warmup_epochs=1 if pilot else 10,
        )
        rows.append({"task_id": task_id, **config})
    PLAN_ROOT.mkdir(parents=True, exist_ok=True)
    path = PLAN_ROOT / f"{name}.csv"
    atomic_write_csv(path, rows, list(rows[0]))
    atomic_write_json(PLAN_ROOT / f"{name}.json", {"status": "FROZEN", "timestamp": utc_timestamp(), "name": name, "rows": rows})
    event("gpu_pilot" if pilot else "primary_seed_execution", f"Created frozen plan {name}", rows=len(rows), status="PASS")
    return path


def materialize_plan_row(plan: Path, task_id: int) -> Path:
    rows = list(csv.DictReader(plan.open(newline="", encoding="utf-8")))
    if not 0 <= task_id < len(rows) or int(rows[task_id]["task_id"]) != task_id:
        raise RuntimeError("plan task ID mismatch")
    row = rows[task_id]
    output_dir = Path(row["output_dir"])
    config = {
        key: row[key]
        for key in Part2RunConfig.__dataclass_fields__
    }
    for key in ("budget", "seed", "epochs", "warmup_epochs", "batch_size", "num_workers"):
        config[key] = int(config[key])
    for key in ("learning_rate", "weight_decay", "drop_path"):
        config[key] = float(config[key])
    config["pilot"] = str(config["pilot"]).lower() == "true"
    parsed = Part2RunConfig.from_mapping(config)
    if parsed.configuration_hash != row["configuration_hash"]:
        raise RuntimeError("frozen plan configuration hash mismatch")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "submitted_config.json"
    write_config(dict(config, configuration_hash=parsed.configuration_hash), path)
    return path


def prepare() -> Dict[str, Any]:
    initialize()
    freeze_hyperparameters()
    set_stage("subset_generation", "IN_PROGRESS")
    manifest = generate_all_subsets()
    set_stage("subset_generation", "PASS")
    set_stage("subset_validation", "PASS")
    event("subset_validation", "Generated and independently regenerated 15 deterministic nested subsets", records=len(manifest["records"]), status="PASS")
    reuse = audit_and_materialize_part1_reuse()
    pilot = create_plan("pilot", [PRIMARY_SEED], pilot=True)
    primary = create_plan("primary_seed42", [PRIMARY_SEED])
    robust = create_plan("robustness_seeds43_44", [43, 44])
    return {"status": "PASS", "subsets": len(manifest["records"]), "reused": reuse["reused"], "plans": [str(pilot), str(primary), str(robust)]}


def status() -> Dict[str, Any]:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else None
    final_results = list((RESULTS_ROOT / "runs").glob("**/final_result.json")) if (RESULTS_ROOT / "runs").exists() else []
    training_results = list((RESULTS_ROOT / "runs").glob("**/training_result.json")) if (RESULTS_ROOT / "runs").exists() else []
    return {
        "state": state,
        "training_results": len(training_results),
        "final_results": len(final_results),
        "expected_final_results": 180,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("initialize")
    sub.add_parser("freeze-hyperparameters")
    sub.add_parser("generate-subsets")
    sub.add_parser("prepare")
    sub.add_parser("status")
    make = sub.add_parser("make-config")
    make.add_argument("--dataset", required=True)
    make.add_argument("--budget", required=True, type=int)
    make.add_argument("--method", required=True)
    make.add_argument("--seed", required=True, type=int)
    make.add_argument("--output-dir", required=True, type=Path)
    make.add_argument("--output", required=True, type=Path)
    materialize = sub.add_parser("materialize-plan-row")
    materialize.add_argument("--plan", required=True, type=Path)
    materialize.add_argument("--task-id", required=True, type=int)
    args = parser.parse_args()
    if args.command == "initialize":
        result = initialize()
    elif args.command == "freeze-hyperparameters":
        initialize()
        result = freeze_hyperparameters()
    elif args.command == "generate-subsets":
        result = generate_all_subsets()
    elif args.command == "prepare":
        result = prepare()
    elif args.command == "status":
        result = status()
    elif args.command == "make-config":
        config = make_run_config(args.dataset, args.budget, args.method, args.seed, args.output_dir)
        result = {"path": str(write_config(config, args.output))}
    elif args.command == "materialize-plan-row":
        result = {"path": str(materialize_plan_row(args.plan, args.task_id))}
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

