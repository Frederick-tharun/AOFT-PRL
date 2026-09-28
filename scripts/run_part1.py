"""Canonical state-machine and orchestration CLI for the AOFT Part 1 run."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Sequence

from scripts.part1_config import (
    CALTECH_PROOF_ROOT,
    CHECKPOINT,
    CHECKPOINT_SHA256,
    DATASETS,
    DATA_ROOT,
    EXPECTED_PEFT_PARAMETERS,
    FINAL_TRAIN_MAX_ACCURACY_DROP_POINTS,
    FINAL_TRAIN_MAX_LOSS_INCREASE_FACTOR,
    FINAL_TRAIN_MIN_COLLAPSE_LOSS,
    LEGACY_ENV,
    LOG_ROOT,
    OVERNIGHT_ROOT,
    PREPARED_RELEASE_SOURCES,
    PRIMARY_METHODS,
    PROXY_URL,
    PYTHON_ALLOWLIST,
    PYTORCH_ENV,
    REPO_ROOT,
    RESULTS_ROOT,
    SOURCE_ROOT,
    START_COMMIT,
    TEST_ACCESS_LOG,
    VERIFIED_SOURCE_FALLBACKS,
    TrainingRunConfig,
    get_dataset,
    tuning_candidate,
)
from scripts.part1_utils import (
    append_jsonl,
    assess_training_curve_stability,
    atomic_write_json,
    atomic_write_text,
    directory_size,
    environment_snapshot,
    config_hash,
    filename_timestamp,
    finite_number,
    initial_state,
    log_action,
    sha256_file,
    update_state,
    utc_timestamp,
)


STATE_PATH = OVERNIGHT_ROOT / "state.json"
VALIDATION_LOG = OVERNIGHT_ROOT / "validation_log.jsonl"
CORRECTIONS_LOG = OVERNIGHT_ROOT / "corrections_log.jsonl"
JOBS_LOG = OVERNIGHT_ROOT / "jobs.jsonl"


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git"] + list(arguments), cwd=str(REPO_ROOT), universal_newlines=True
    ).strip()


def _assert_repository() -> None:
    branch = _git("branch", "--show-current")
    if branch != "reproduction":
        raise RuntimeError("Part 1 must run on reproduction, found {}".format(branch))
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", START_COMMIT, "HEAD"],
        cwd=str(REPO_ROOT),
    )
    if result.returncode != 0:
        raise RuntimeError("HEAD does not descend from {}".format(START_COMMIT))
    if sha256_file(CHECKPOINT) != CHECKPOINT_SHA256:
        raise RuntimeError("verified ViT-B/16 checkpoint checksum mismatch")


def _python_inventory() -> List[str]:
    # Tracked plus untracked-but-not-ignored files: new ad-hoc scripts are still
    # caught, while git-ignored virtual environments and local files are not.
    listed = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.py"],
        cwd=str(REPO_ROOT),
    ).decode("utf-8")
    return sorted(path for path in listed.split("\0") if path)


def initialize() -> Dict[str, Any]:
    _assert_repository()
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    OVERNIGHT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    canonical = [
        "scripts/part1_config.py", "scripts/part1_data.py",
        "scripts/part1_train.py", "scripts/part1_evaluate.py",
        "scripts/part1_utils.py", "scripts/run_part1.py",
    ]
    missing = [name for name in canonical if not (REPO_ROOT / name).is_file()]
    if missing:
        raise RuntimeError("canonical architecture incomplete: {}".format(missing))
    inventory = _python_inventory()
    if PYTHON_ALLOWLIST.exists():
        with PYTHON_ALLOWLIST.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing.get("python_files") != inventory:
            raise RuntimeError("Python inventory differs from frozen allowlist")
    else:
        atomic_write_json(
            PYTHON_ALLOWLIST,
            {
                "schema_version": 1,
                "frozen_at": utc_timestamp(),
                "start_commit": START_COMMIT,
                "rule": "No new .py files may be created after this freeze.",
                "python_files": inventory,
            },
        )
    if STATE_PATH.exists():
        with STATE_PATH.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        primary_log = Path(state["primary_log"])
    else:
        primary_log = OVERNIGHT_ROOT / (
            "part1_overnight_{}.log".format(filename_timestamp())
        )
        state = initial_state(START_COMMIT, primary_log)
        atomic_write_json(STATE_PATH, state)
    snapshot = environment_snapshot(REPO_ROOT)
    snapshot.update(
        {
            "checkpoint": str(CHECKPOINT),
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "legacy_environment": str(LEGACY_ENV),
            "pytorch_environment": str(PYTORCH_ENV),
            "data_root": str(DATA_ROOT),
            "source_root": str(SOURCE_ROOT),
        }
    )
    atomic_write_json(OVERNIGHT_ROOT / "environment_start.json", snapshot)
    log_action(primary_log, stage="architecture_freeze", message="Part 1 state initialized", validation_status="PASS")
    update_state(STATE_PATH, current_stage="configuration_load")
    append_jsonl(
        VALIDATION_LOG,
        {
            "timestamp": utc_timestamp(), "stage": "architecture_freeze",
            "expected": "six canonical modules and a complete frozen inventory",
            "observed": "{} allowlisted Python files".format(len(inventory)),
            "check": "PASS", "discrepancy": None,
            "corrective_action": None, "revalidation": "PASS",
        },
    )
    return state


def verify_allowlist() -> Dict[str, Any]:
    with PYTHON_ALLOWLIST.open("r", encoding="utf-8") as handle:
        frozen = json.load(handle)["python_files"]
    actual = _python_inventory()
    added = sorted(set(actual) - set(frozen))
    missing = sorted(set(frozen) - set(actual))
    if added or missing:
        raise RuntimeError("Python allowlist violation: added={} missing={}".format(added, missing))
    return {"status": "PASS", "python_files": len(actual), "added": [], "missing": []}


def materialize_caltech() -> Dict[str, Any]:
    destination = DATA_ROOT / "caltech101"
    if destination.exists():
        return {"status": "ALREADY_PRESENT", "path": str(destination)}
    if not (CALTECH_PROOF_ROOT / "preparation_manifest.json").is_file():
        raise FileNotFoundError("validated Caltech101 proof export is unavailable")
    temporary = DATA_ROOT / ".caltech101.materializing"
    if temporary.exists():
        raise RuntimeError("stale Caltech materialization directory requires review")
    shutil.copytree(str(CALTECH_PROOF_ROOT), str(temporary), copy_function=os.link)
    os.replace(str(temporary), str(destination))
    return {
        "status": "MATERIALIZED_HARDLINK_COPY",
        "source": str(CALTECH_PROOF_ROOT),
        "path": str(destination),
        "bytes": directory_size(destination),
    }


def audit_data() -> Dict[str, Any]:
    records = []
    for name, spec in DATASETS.items():
        root = DATA_ROOT / name
        required = [root / value for value in ("train800.txt", "val200.txt", "train800val200.txt", "test.txt", "preparation_manifest.json")]
        ready = all(path.is_file() for path in required)
        records.append(
            {
                "dataset": name, "category": spec.category,
                "manual": spec.manual, "ready_files": ready,
                "path": str(root), "bytes": directory_size(root) if root.exists() else 0,
            }
        )
    report = {
        "timestamp": utc_timestamp(), "datasets": records,
        "ready": sum(int(item["ready_files"]) for item in records),
        "total": len(records),
    }
    atomic_write_json(RESULTS_ROOT / "dataset_status.json", report)
    return report


def manual_source_audit() -> Dict[str, Any]:
    roots = [
        SOURCE_ROOT / "tfds" / "downloads" / "manual",
        SOURCE_ROOT / "manual",
    ]
    records = []
    for dataset in ("resisc45", "diabetic_retinopathy"):
        tokens = ("resisc", "nwpu") if dataset == "resisc45" else ("diabetic", "retinopathy", "train.zip")
        matches = []
        for root in roots:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                lowered = path.name.lower()
                if any(token in lowered for token in tokens):
                    matches.append(str(path))
        records.append(
            {
                "dataset": dataset,
                "status": "SOURCE_CANDIDATES_REQUIRE_VALIDATION" if matches else "BLOCKED_EXTERNAL_INPUT",
                "matches": sorted(set(matches)),
                "required_action": (
                    "Place the official TFDS-required manual archive/files in {} and rerun preflight."
                    .format(SOURCE_ROOT / "tfds" / "downloads" / "manual")
                ),
            }
        )
    report = {"timestamp": utc_timestamp(), "records": records}
    atomic_write_json(RESULTS_ROOT / "manual_source_audit.json", report)
    if STATE_PATH.exists():
        blocked = {item["dataset"]: item["required_action"] for item in records if item["status"] == "BLOCKED_EXTERNAL_INPUT"}
        update_state(STATE_PATH, blocked_external_items=blocked)
    return report


def _run_checked(command: Sequence[str]) -> subprocess.CompletedProcess:
    print("COMMAND " + " ".join(command), flush=True)
    result = subprocess.run(
        list(command), cwd=str(REPO_ROOT), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, universal_newlines=True,
    )
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n", flush=True)
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr, flush=True)
    if result.returncode:
        raise RuntimeError("command exited {}: {}".format(result.returncode, " ".join(command)))
    return result


def _legacy_environment() -> Dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("data preparation requires CUDA_VISIBLE_DEVICES='' ")
    import importlib_metadata
    import tensorflow as tf
    import tensorflow_datasets as tfds
    actual = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "tensorflow_datasets": tfds.__version__,
        "tfds_nightly_distribution": importlib_metadata.version("tfds-nightly"),
        "visible_gpus": [item.name for item in tf.config.list_physical_devices("GPU")],
    }
    expected = {
        "python": "3.7.12", "tensorflow": "2.7.4",
        "tensorflow_datasets": "4.4.0+nightly",
        "tfds_nightly_distribution": "4.4.0.dev202201080107",
        "visible_gpus": [],
    }
    if actual != expected:
        raise RuntimeError("legacy environment mismatch: {}".format(actual))
    return actual


def _archive_verification_matches(
    path: Path, record: Dict[str, Any], expected: Dict[str, Any]
) -> bool:
    if not path.is_file():
        return False
    stat = path.stat()
    return (
        record.get("status") == "VERIFIED"
        and record.get("archive_path") == str(path)
        and record.get("source_url") == expected["url"]
        and record.get("source_classification") == expected["classification"]
        and record.get("expected_sha256") == expected["sha256"]
        and record.get("observed_sha256") == expected["sha256"]
        and record.get("expected_size_bytes") == expected["size_bytes"]
        and record.get("observed_size_bytes") == stat.st_size
        and record.get("archive_mtime_ns") == stat.st_mtime_ns
    )


def _ensure_verified_archive(dataset: str) -> Dict[str, Any]:
    expected = VERIFIED_SOURCE_FALLBACKS.get(dataset)
    if expected is None:
        return {}
    archive_root = SOURCE_ROOT / "verified_archives"
    archive_root.mkdir(parents=True, exist_ok=True)
    archive = archive_root / expected["filename"]
    partial = archive.with_name(archive.name + ".partial")
    sidecar = archive.with_name(archive.name + ".verification.json")
    record = {}
    if sidecar.is_file():
        try:
            with sidecar.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            record = {}
    reused = _archive_verification_matches(archive, record, expected)
    if not reused:
        if expected.get("manual_placement_only") and not archive.is_file():
            raise RuntimeError(
                "{} requires the official archive to be placed manually at {} "
                "(expected size {} bytes, SHA-256 {}); no automatic download is "
                "attempted for this dataset.".format(
                    dataset, archive, expected["size_bytes"], expected["sha256"],
                )
            )
        candidate = archive if archive.is_file() else partial
        if not candidate.is_file() or candidate.stat().st_size != expected["size_bytes"]:
            if archive.is_file():
                raise RuntimeError(
                    "existing verified-source archive has unexpected size: {}"
                    .format(archive)
                )
            _run_checked(
                [
                    "curl", "--fail", "--location", "--silent", "--show-error",
                    "--retry", "3", "--retry-delay", "5", "--retry-all-errors",
                    "--connect-timeout", "60", "--continue-at", "-",
                    "--output", str(partial), expected["url"],
                ]
            )
            candidate = partial
        observed_size = candidate.stat().st_size
        if observed_size != expected["size_bytes"]:
            raise RuntimeError(
                "verified-source size mismatch for {}: expected {}, observed {}"
                .format(dataset, expected["size_bytes"], observed_size)
            )
        observed_sha256 = sha256_file(candidate)
        if observed_sha256 != expected["sha256"]:
            raise RuntimeError(
                "verified-source SHA-256 mismatch for {}: expected {}, observed {}"
                .format(dataset, expected["sha256"], observed_sha256)
            )
        if candidate != archive:
            os.replace(str(candidate), str(archive))
        stat = archive.stat()
        record = {
            "status": "VERIFIED",
            "dataset": dataset,
            "archive_path": str(archive),
            "source_url": expected["url"],
            "source_classification": expected["classification"],
            "original_source_failure": expected["original_failure"],
            "expected_sha256": expected["sha256"],
            "observed_sha256": observed_sha256,
            "expected_size_bytes": expected["size_bytes"],
            "observed_size_bytes": stat.st_size,
            "archive_mtime_ns": stat.st_mtime_ns,
            "verified_at": utc_timestamp(),
        }
        atomic_write_json(sidecar, record)
    evidence = dict(record)
    evidence["reuse_status"] = "VERIFIED_REUSED" if reused else "VERIFIED_NEW"
    evidence["timestamp"] = utc_timestamp()
    atomic_write_json(
        RESULTS_ROOT / "source_acquisition" / (dataset + ".json"), evidence
    )
    return evidence


def prepare_one(dataset: str) -> Dict[str, Any]:
    if get_dataset(dataset).manual:
        from scripts.prepare_vtab_data import manual_source_status
        ready, message = manual_source_status(dataset, SOURCE_ROOT)
        if not ready:
            raise RuntimeError(message)
    environment = _legacy_environment()
    release = PREPARED_RELEASE_SOURCES.get(dataset)
    historical = VERIFIED_SOURCE_FALLBACKS.get(dataset)
    use_prepared_release = release is not None and not (
        historical is not None
        and (SOURCE_ROOT / "verified_archives" / historical["filename"]).is_file()
    )
    source_acquisition = {} if use_prepared_release else _ensure_verified_archive(dataset)
    import tensorflow_datasets as tfds
    from scripts.validate_vtab_data import validate_dataset
    from scripts.vtab_tasks import get_task, source_positions, split_expressions
    spec = get_task(dataset)
    builder = tfds.builder(spec.tfds_builder, data_dir=str(SOURCE_ROOT / "tfds"))
    actual_version = str(builder.info.version)
    requested_version = spec.tfds_builder.rsplit(":", 1)[1]
    if actual_version != requested_version:
        raise RuntimeError("TFDS version mismatch for {}".format(dataset))
    split_counts = {name: int(value.num_examples) for name, value in builder.info.splits.items()}
    expressions = split_expressions(spec, split_counts)
    if dataset == "svhn" and "extra" in json.dumps(expressions):
        raise RuntimeError("SVHN extra split selected")
    prepare = [
        sys.executable, str(REPO_ROOT / "scripts" / "prepare_vtab_data.py"),
        "--dataset", dataset, "--data-root", str(DATA_ROOT),
        "--source-root", str(SOURCE_ROOT),
    ]
    if source_acquisition:
        prepare.extend(
            ["--verified-source-archive", source_acquisition["archive_path"]]
        )
    if use_prepared_release:
        prepare.extend(
            ["--prepared-release-archive", str(SOURCE_ROOT / release["relative_path"])]
        )
    first = _run_checked(prepare)
    if "PREPARED {}".format(dataset) not in first.stdout and "SKIPPED_VALID {}".format(dataset) not in first.stdout:
        raise RuntimeError("unrecognized first preparation result")
    validation = validate_dataset(DATA_ROOT, dataset)
    if validation["status"] != "PASS" or validation["warnings"]:
        raise RuntimeError("strict validation failed: {}".format(validation))
    loader_result = _run_checked(
        [
            str(PYTORCH_ENV / "bin" / "python"), "-m",
            "scripts.check_vtab_aoft_loader", "--dataset", dataset,
            "--data-root", str(DATA_ROOT),
        ]
    )
    loader = json.loads([line for line in loader_result.stdout.splitlines() if line.strip()][-1])
    if loader.get("status") != "PASS":
        raise RuntimeError("unmodified AOFT loader check failed")
    second = _run_checked(prepare)
    if "SKIPPED_VALID {}".format(dataset) not in second.stdout:
        raise RuntimeError("identical preparation did not return SKIPPED_VALID")
    with (DATA_ROOT / dataset / "preparation_manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("tfds_version") != requested_version or manifest.get("split_expressions") != expressions:
        raise RuntimeError("manifest version/split protocol mismatch")
    exclusion_log = manifest.get("exclusion_log", [])
    exclusions_by_split = {"train800": 0, "val200": 0, "test": 0}
    for record in exclusion_log:
        if record["split"] in exclusions_by_split:
            exclusions_by_split[record["split"]] += 1
    pinned_export_counts = {}
    for logical_name in ("train800", "val200", "test"):
        raw_count = sum(
            1 for _ in source_positions(expressions[logical_name], split_counts)
        )
        pinned_export_counts[logical_name] = (
            raw_count - exclusions_by_split[logical_name]
        )
    pinned_export_counts["train800val200"] = (
        pinned_export_counts["train800"] + pinned_export_counts["val200"]
    )
    if manifest.get("counts") != pinned_export_counts:
        raise RuntimeError(
            "export counts do not equal pinned builder split counts minus exact exclusions"
        )
    evidence = {
        "timestamp": utc_timestamp(), "status": "PASS", "dataset": dataset,
        "requested_tfds_builder": spec.tfds_builder,
        "actual_tfds_version": actual_version,
        "historical_builder_split_counts": split_counts,
        "split_expressions": expressions, "counts": manifest["counts"],
        "class_count": spec.num_classes,
        "protocol_fingerprint": manifest["protocol_fingerprint"],
        "excluded_sources": list(spec.excluded_sources),
        "exclusion_log": exclusion_log,
        "validation": validation, "aoft_loader": loader,
        "idempotent_second_run_status": "SKIPPED_VALID",
        "source_acquisition": manifest.get("source_acquisition"),
        "environment": environment,
        "storage_bytes": directory_size(DATA_ROOT / dataset),
    }
    output = RESULTS_ROOT / "data_validation" / (dataset + ".json")
    atomic_write_json(output, evidence)
    append_jsonl(VALIDATION_LOG, dict(evidence, stage="data_validation"))
    return evidence


def validate_training_run(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    required = {
        "config": run_dir / "run_config.json",
        "metrics_jsonl": run_dir / "metrics.jsonl",
        "metrics_csv": run_dir / "metrics.csv",
        "result": run_dir / "training_result.json",
        "exit": run_dir / "exit_status.json",
        "checkpoint": run_dir / "trainable_checkpoint.pt",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise RuntimeError("training run artifacts missing: {}".format(missing))
    with required["config"].open("r", encoding="utf-8") as handle:
        raw_config = json.load(handle)
    run = TrainingRunConfig.from_mapping(raw_config)
    if Path(run.output_dir).resolve() != run_dir:
        raise RuntimeError("training output directory does not match run config")
    expected_hash = config_hash(run.scientific_mapping())
    if raw_config.get("configuration_hash") != expected_hash:
        raise RuntimeError("run config scientific hash mismatch")
    with required["result"].open("r", encoding="utf-8") as handle:
        result = json.load(handle)
    with required["exit"].open("r", encoding="utf-8") as handle:
        exit_status = json.load(handle)
    if result.get("status") != "PASS" or exit_status != {
        "exit_code": 0,
        "status": "PASS",
        "timestamp": exit_status.get("timestamp"),
    }:
        raise RuntimeError("training result/exit status is not PASS")
    exact = {
        "dataset": run.dataset,
        "method": run.method,
        "stage": run.stage,
        "configuration_hash": expected_hash,
        "epochs": run.epochs,
        "trainable_peft_parameters": EXPECTED_PEFT_PARAMETERS[run.method],
    }
    mismatches = {
        key: {"expected": value, "observed": result.get(key)}
        for key, value in exact.items()
        if result.get(key) != value
    }
    if mismatches:
        raise RuntimeError("training result mismatch: {}".format(mismatches))
    if result.get("initial_frozen_digest") != result.get("final_frozen_digest"):
        raise RuntimeError("frozen backbone digest changed")
    if result.get("initial_trainable_digest") == result.get("final_trainable_digest"):
        raise RuntimeError("trainable digest did not change")
    diagnostic = result.get("step_diagnostic") or {}
    if not all(
        diagnostic.get(key) is True
        for key in ("finite_forward", "finite_gradients", "head_changed", "peft_changed")
    ):
        raise RuntimeError("optimizer-step diagnostic is incomplete")
    rows = []
    with required["metrics_jsonl"].open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) != run.epochs or [row.get("epoch") for row in rows] != list(
        range(1, run.epochs + 1)
    ):
        raise RuntimeError("metrics JSONL epoch sequence mismatch")
    with required["metrics_csv"].open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    if len(csv_rows) != len(rows):
        raise RuntimeError("metrics CSV/JSONL row count mismatch")
    tune_stage = run.stage in ("tune", "pilot_tune")
    for row in rows:
        numeric_keys = [key for key in row if key not in ("timestamp",)]
        if not all(finite_number(row[key]) for key in numeric_keys):
            raise RuntimeError("metrics contain a non-finite value")
        for key in ("train_accuracy_percent", "validation_accuracy_percent"):
            if key in row and not 0.0 <= float(row[key]) <= 100.0:
                raise RuntimeError("metric outside [0, 100]")
        if tune_stage != ("validation_accuracy_percent" in row):
            raise RuntimeError("validation metrics do not match the controlled stage")
    stability = assess_training_curve_stability(
        rows,
        stage=run.stage,
        max_accuracy_drop_points=FINAL_TRAIN_MAX_ACCURACY_DROP_POINTS,
        max_loss_increase_factor=FINAL_TRAIN_MAX_LOSS_INCREASE_FACTOR,
        minimum_collapse_loss=FINAL_TRAIN_MIN_COLLAPSE_LOSS,
    )
    checkpoint_sha256 = sha256_file(required["checkpoint"])
    report = {
        "status": stability["status"],
        "timestamp": utc_timestamp(),
        "run_dir": str(run_dir),
        "dataset": run.dataset,
        "method": run.method,
        "stage": run.stage,
        "configuration_hash": expected_hash,
        "epochs": run.epochs,
        "metric_rows": len(rows),
        "best_validation_accuracy": result.get("best_validation_accuracy"),
        "final_validation_accuracy": (
            float(rows[-1]["validation_accuracy_percent"])
            if tune_stage else None
        ),
        "final_validation_loss": (
            float(rows[-1]["validation_loss"])
            if tune_stage else None
        ),
        "runtime_seconds": result.get("runtime_seconds"),
        "peak_gpu_memory_bytes": result.get("peak_gpu_memory_bytes"),
        "checkpoint_sha256": checkpoint_sha256,
        "test_accessed": False,
        "training_curve_stability": stability,
    }
    atomic_write_json(run_dir / "validation.json", report)
    append_jsonl(VALIDATION_LOG, dict(report, stage="training_run_validation"))
    if stability["status"] != "PASS":
        raise RuntimeError("catastrophic final-training collapse detected")
    return report


def _validated_stability_rejection(
    dataset: str,
    method: str,
    candidate: Mapping[str, Any],
    evidence_path: Path,
) -> Dict[str, Any]:
    with Path(evidence_path).open("r", encoding="utf-8") as handle:
        evidence = json.load(handle)
    stability = evidence.get("training_curve_stability") or {}
    expected = {
        "dataset": dataset,
        "method": method,
        "stage": "final_train",
        "configuration_hash": candidate["configuration_hash"],
        "status": "FAIL",
    }
    mismatches = {
        key: {"expected": value, "observed": evidence.get(key)}
        for key, value in expected.items()
        if evidence.get(key) != value
    }
    if mismatches:
        raise RuntimeError("invalid training-stability rejection: {}".format(mismatches))
    if (
        stability.get("catastrophic_training_collapse") is not True
        or stability.get("uses_validation_or_test_metrics") is not False
    ):
        raise RuntimeError("rejection evidence is not training-only collapse evidence")
    return {
        "candidate_index": candidate["candidate_index"],
        "evidence_path": str(Path(evidence_path).resolve()),
        "validation_accuracy_percent": candidate["validation_accuracy_percent"],
        "rejection_reason": "CATASTROPHIC_FINAL_TRAINING_COLLAPSE",
    }


def select_tuning(
    dataset: str,
    method: str,
    *,
    reject_unstable_candidate: Optional[int] = None,
    rejection_evidence: Optional[Path] = None,
    persist: bool = True,
) -> Dict[str, Any]:
    get_dataset(dataset)
    if method not in PRIMARY_METHODS:
        raise ValueError("selection requires a primary method")
    candidates = []
    method_root = RESULTS_ROOT / "runs" / "tune" / dataset / method
    candidate_roots = []
    for root in method_root.glob("candidate-*"):
        suffix = root.name.removeprefix("candidate-")
        if root.is_dir() and suffix.isdigit():
            candidate_roots.append((int(suffix), root))
    candidate_roots.sort()
    observed_indices = {item[0] for item in candidate_roots}
    if not {0, 1}.issubset(observed_indices):
        raise RuntimeError(
            "baseline tuning candidates 0 and 1 are required for {}/{}"
            .format(dataset, method)
        )
    for candidate_index, root in candidate_roots:
        run_dirs = sorted(
            [path for path in root.glob("job-*") if path.is_dir()],
            key=lambda path: path.name,
        )
        valid = []
        for run_dir in run_dirs:
            try:
                validation = validate_training_run(run_dir)
            except (OSError, RuntimeError, ValueError, json.JSONDecodeError):
                continue
            with (run_dir / "run_config.json").open("r", encoding="utf-8") as handle:
                run_config = json.load(handle)
            valid.append({"validation": validation, "run_config": run_config})
        if not valid:
            raise RuntimeError(
                "no validated tuning run for {}/{}/candidate-{}"
                .format(dataset, method, candidate_index)
            )
        chosen_attempt = valid[-1]
        validation_accuracy = chosen_attempt["validation"].get(
            "final_validation_accuracy"
        )
        if not finite_number(validation_accuracy):
            raise RuntimeError(
                "tuning candidate has no finite epoch-100 validation accuracy"
            )
        candidates.append(
            {
                "candidate_index": candidate_index,
                "validation_accuracy_percent": float(validation_accuracy),
                "best_validation_accuracy_percent": chosen_attempt[
                    "validation"
                ].get("best_validation_accuracy"),
                "selection_epoch": chosen_attempt["validation"]["epochs"],
                "run_dir": chosen_attempt["validation"]["run_dir"],
                "configuration_hash": chosen_attempt["validation"]["configuration_hash"],
                "run_config": chosen_attempt["run_config"],
                "validated_attempts": len(valid),
            }
        )
    rejections = []
    eligible = list(candidates)
    if (reject_unstable_candidate is None) != (rejection_evidence is None):
        raise ValueError("candidate rejection requires both index and evidence")
    if reject_unstable_candidate is not None:
        target = next(
            item for item in candidates
            if item["candidate_index"] == reject_unstable_candidate
        )
        rejection = _validated_stability_rejection(
            dataset,
            method,
            target,
            Path(rejection_evidence),
        )
        rejections.append(rejection)
        eligible = [item for item in candidates if item is not target]
    if not eligible:
        raise RuntimeError("training-stability rejection left no tuning candidate")
    selected = sorted(
        eligible,
        key=lambda item: (
            -item["validation_accuracy_percent"], item["candidate_index"]
        ),
    )[0]
    validation_only_ranking = [
        item["candidate_index"]
        for item in sorted(
            candidates,
            key=lambda item: (
                -item["validation_accuracy_percent"],
                item["candidate_index"],
            ),
        )
    ]
    report = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "dataset": dataset,
        "method": method,
        "selection_metric": (
            "validation accuracy at the paper-fixed final epoch among "
            "training-stable candidates"
        ),
        "tie_break": "lower candidate index (author start)",
        "test_data_used": False,
        "candidate_count": len(candidates),
        "expanded_validation_search": len(candidates) > 2,
        "candidates": candidates,
        "validation_only_ranking": validation_only_ranking,
        "training_stability_rejections": rejections,
        "selected_candidate_index": selected["candidate_index"],
        "selected_validation_accuracy_percent": selected[
            "validation_accuracy_percent"
        ],
        "selected_configuration_hash": selected["configuration_hash"],
        "selected_run_dir": selected["run_dir"],
        "selected_run_config": selected["run_config"],
    }
    if persist:
        _persist_tuning_selection(report)
    return report


def _persist_tuning_selection(report: Mapping[str, Any]) -> Path:
    dataset = str(report["dataset"])
    method = str(report["method"])
    output = (
        RESULTS_ROOT / "selected_hyperparameters" / dataset / (method + ".json")
    )
    atomic_write_json(output, report)
    append_jsonl(
        VALIDATION_LOG, dict(report, stage="hyperparameter_selection")
    )
    if STATE_PATH.exists():
        with STATE_PATH.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        selected_state = dict(state.get("selected_hyperparameters", {}))
        selected_state[dataset + "/" + method] = {
            "candidate_index": report["selected_candidate_index"],
            "validation_accuracy_percent": report[
                "selected_validation_accuracy_percent"
            ],
            "configuration_hash": report["selected_configuration_hash"],
            "record": str(output),
        }
        update_state(STATE_PATH, selected_hyperparameters=selected_state)
    return output


def make_final_config(
    dataset: str, method: str, output: Path, output_dir: Path
) -> Dict[str, Any]:
    selection_path = (
        RESULTS_ROOT / "selected_hyperparameters" / dataset / (method + ".json")
    )
    if not selection_path.is_file():
        raise FileNotFoundError("validated tuning selection is missing")
    with selection_path.open("r", encoding="utf-8") as handle:
        selection = json.load(handle)
    if (
        selection.get("status") != "PASS"
        or selection.get("dataset") != dataset
        or selection.get("method") != method
        or selection.get("test_data_used") is not False
    ):
        raise RuntimeError("invalid tuning selection record")
    tuned = TrainingRunConfig.from_mapping(selection["selected_run_config"])
    final = TrainingRunConfig(
        dataset=dataset,
        method=method,
        stage="final_train",
        output_dir=str(Path(output_dir).resolve()),
        epochs=tuned.epochs,
        warmup_epochs=tuned.warmup_epochs,
        learning_rate=tuned.learning_rate,
        weight_decay=tuned.weight_decay,
        drop_path=tuned.drop_path,
        batch_size=tuned.batch_size,
        seed=tuned.seed,
        num_workers=tuned.num_workers,
    )
    final.validate()
    final_hash = config_hash(final.scientific_mapping())
    if final_hash != selection["selected_configuration_hash"]:
        raise RuntimeError("final configuration differs from validation-selected science")
    value = asdict(final)
    value.update(
        {
            "best_validation_accuracy": selection[
                "selected_validation_accuracy_percent"
            ],
            "selection_record": str(selection_path),
            "selected_candidate_index": selection["selected_candidate_index"],
        }
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(Path(output), value)
    return value


def validate_final_run(run_dir: Path) -> Dict[str, Any]:
    training = validate_training_run(run_dir)
    run_dir = Path(run_dir).resolve()
    with (run_dir / "run_config.json").open("r", encoding="utf-8") as handle:
        raw_config = json.load(handle)
    run = TrainingRunConfig.from_mapping(raw_config)
    if run.stage != "final_train":
        raise RuntimeError("final validation requires stage=final_train")
    required = {
        "result": run_dir / "final_result.json",
        "claim": run_dir / "test_evaluation.json",
        "exit": run_dir / "evaluation_exit_status.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise RuntimeError("final evaluation artifacts missing: {}".format(missing))
    records = {}
    for name, path in required.items():
        with path.open("r", encoding="utf-8") as handle:
            records[name] = json.load(handle)
    if records["result"] != records["claim"]:
        raise RuntimeError("final result and exclusive test claim disagree")
    result = records["result"]
    if result.get("status") != "PASS" or records["exit"].get("exit_code") != 0:
        raise RuntimeError("final evaluation status is not PASS/0")
    exact = {
        "reason": "FINAL_EVALUATION",
        "dataset": run.dataset,
        "method": run.method,
        "stage": run.stage,
        "configuration_hash": training["configuration_hash"],
        "epochs": run.epochs,
        "selected_learning_rate": run.learning_rate,
        "selected_weight_decay": run.weight_decay,
        "drop_path": run.drop_path,
        "batch_size": run.batch_size,
    }
    mismatches = {
        key: {"expected": value, "observed": result.get(key)}
        for key, value in exact.items()
        if result.get(key) != value
    }
    if mismatches:
        raise RuntimeError("final result mismatch: {}".format(mismatches))
    if not finite_number(result.get("final_test_accuracy")) or not (
        0.0 <= float(result["final_test_accuracy"]) <= 100.0
    ):
        raise RuntimeError("final test accuracy is invalid")
    manifest_path = DATA_ROOT / run.dataset / "preparation_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        preparation_manifest = json.load(handle)
    expected_test_examples = int(preparation_manifest["counts"]["test"])
    if result.get("test_examples") != expected_test_examples:
        raise RuntimeError("final evaluation test count mismatch")
    matching_accesses = []
    if TEST_ACCESS_LOG.is_file():
        with TEST_ACCESS_LOG.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (
                    record.get("dataset") == run.dataset
                    and record.get("method") == run.method
                    and record.get("final_configuration_hash")
                    == training["configuration_hash"]
                ):
                    matching_accesses.append(record)
    if len(matching_accesses) != 1 or matching_accesses[0].get("reason") != "FINAL_EVALUATION":
        raise RuntimeError(
            "expected exactly one matching final test access, found {}"
            .format(len(matching_accesses))
        )
    report = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "run_dir": str(run_dir),
        "dataset": run.dataset,
        "method": run.method,
        "configuration_hash": training["configuration_hash"],
        "test_examples": expected_test_examples,
        "final_test_accuracy": result["final_test_accuracy"],
        "matching_test_accesses": 1,
        "training_validation": training,
    }
    atomic_write_json(run_dir / "final_validation.json", report)
    append_jsonl(VALIDATION_LOG, dict(report, stage="final_run_validation"))
    return report


def make_config(args: argparse.Namespace) -> Dict[str, Any]:
    spec = get_dataset(args.dataset)
    candidate = (
        tuning_candidate(args.dataset, args.candidate_index)
        if args.candidate_index is not None else None
    )
    if candidate is not None and args.stage != "tune":
        raise ValueError("tuning candidates are only valid for stage=tune")
    output_dir = args.output_dir.resolve()
    run = TrainingRunConfig(
        dataset=args.dataset, method=args.method, stage=args.stage,
        output_dir=str(output_dir), epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        learning_rate=(
            args.learning_rate if args.learning_rate is not None
            else candidate["learning_rate"] if candidate is not None
            else spec.learning_rate
        ),
        weight_decay=(
            args.weight_decay if args.weight_decay is not None
            else candidate["weight_decay"] if candidate is not None
            else spec.weight_decay
        ),
        drop_path=(
            args.drop_path if args.drop_path is not None
            else candidate["drop_path"] if candidate is not None
            else spec.drop_path
        ),
        batch_size=(
            args.batch_size if args.batch_size is not None
            else candidate["batch_size"] if candidate is not None
            else spec.batch_size
        ),
        seed=args.seed, num_workers=args.num_workers,
    )
    run.validate()
    value = asdict(run)
    if candidate is not None:
        value["tuning_candidate"] = candidate
    if args.best_validation_accuracy is not None:
        value["best_validation_accuracy"] = args.best_validation_accuracy
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, value)
    return value


def record_job(job_id: str, purpose: str, script: str) -> Dict[str, Any]:
    record = {
        "timestamp": utc_timestamp(), "job_id": str(job_id),
        "purpose": purpose, "script": script, "status": "SUBMITTED",
    }
    append_jsonl(JOBS_LOG, record)
    if STATE_PATH.exists():
        with STATE_PATH.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        jobs = list(state.get("slurm_job_ids", []))
        if str(job_id) not in jobs:
            jobs.append(str(job_id))
        update_state(STATE_PATH, slurm_job_ids=jobs)
    return record


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("verify-allowlist")
    commands.add_parser("audit-data")
    commands.add_parser("materialize-caltech")
    commands.add_parser("audit-manual-sources")
    prepare = commands.add_parser("prepare-one")
    prepare.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    validate_run = commands.add_parser("validate-run")
    validate_run.add_argument("--run-dir", required=True, type=Path)
    select = commands.add_parser("select-tuning")
    select.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    select.add_argument("--reject-unstable-candidate", type=int, choices=(0, 1))
    select.add_argument("--rejection-evidence", type=Path)
    select.add_argument("--method", required=True, choices=PRIMARY_METHODS)
    final_config = commands.add_parser("make-final-config")
    final_config.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    final_config.add_argument("--method", required=True, choices=PRIMARY_METHODS)
    final_config.add_argument("--output", required=True, type=Path)
    final_config.add_argument("--output-dir", required=True, type=Path)
    validate_final = commands.add_parser("validate-final-run")
    validate_final.add_argument("--run-dir", required=True, type=Path)
    config = commands.add_parser("make-config")
    config.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    config.add_argument("--method", required=True, choices=PRIMARY_METHODS)
    config.add_argument("--stage", required=True, choices=("tune", "final_train", "pilot_tune", "pilot_final_train"))
    config.add_argument("--output", required=True, type=Path)
    config.add_argument("--output-dir", required=True, type=Path)
    config.add_argument("--epochs", type=int, default=100)
    config.add_argument("--warmup-epochs", type=int, default=10)
    config.add_argument("--learning-rate", type=float)
    config.add_argument("--weight-decay", type=float)
    config.add_argument("--drop-path", type=float)
    config.add_argument("--batch-size", type=int)
    config.add_argument("--seed", type=int, default=42)
    config.add_argument("--num-workers", type=int, default=6)
    config.add_argument("--candidate-index", type=int, choices=(0, 1))
    config.add_argument("--best-validation-accuracy", type=float)
    job = commands.add_parser("record-job")
    job.add_argument("--job-id", required=True)
    job.add_argument("--purpose", required=True)
    job.add_argument("--script", required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "init":
        result = initialize()
    elif args.command == "verify-allowlist":
        result = verify_allowlist()
    elif args.command == "audit-data":
        result = audit_data()
    elif args.command == "materialize-caltech":
        result = materialize_caltech()
    elif args.command == "audit-manual-sources":
        result = manual_source_audit()
    elif args.command == "prepare-one":
        result = prepare_one(args.dataset)
    elif args.command == "validate-run":
        result = validate_training_run(args.run_dir)
    elif args.command == "select-tuning":
        result = select_tuning(
            args.dataset,
            args.method,
            reject_unstable_candidate=args.reject_unstable_candidate,
            rejection_evidence=args.rejection_evidence,
        )
    elif args.command == "make-final-config":
        result = make_final_config(
            args.dataset, args.method, args.output, args.output_dir
        )
    elif args.command == "validate-final-run":
        result = validate_final_run(args.run_dir)
    elif args.command == "make-config":
        result = make_config(args)
    elif args.command == "record-job":
        result = record_job(args.job_id, args.purpose, args.script)
    else:
        raise AssertionError("unreachable")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
