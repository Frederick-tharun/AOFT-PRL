#!/usr/bin/env python3
"""Fail-fast orchestration for the four-dataset VTAB B3 Batch 1 run."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib_metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Mapping

import tensorflow as tf
import tensorflow_datasets as tfds

from scripts.validate_vtab_data import validate_dataset
from scripts.vtab_tasks import get_task, split_expressions


TASK_ORDER = (
    "dtd",
    "oxford_flowers102",
    "oxford_iiit_pet",
    "svhn",
)

# Historical counts for the exact TFDS versions pinned by VPT. These are checked
# against the generated builder metadata and are never used to manufacture data.
EXPECTED_SPLIT_COUNTS = {
    "dtd": {"train": 1880, "validation": 1880, "test": 1880},
    "oxford_flowers102": {"train": 1020, "validation": 1020, "test": 6149},
    "oxford_iiit_pet": {"train": 3680, "test": 3669},
    "svhn": {"train": 73257, "test": 26032, "extra": 531131},
}

EXPECTED_ENVIRONMENT = {
    "python": "3.7.12",
    "scipy": "1.7.3",
    "tensorflow": "2.7.4",
    "tensorflow_datasets": "4.4.0+nightly",
    "tfds_nightly_distribution": "4.4.0.dev202201080107",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_checked(command: List[str], cwd: Path) -> subprocess.CompletedProcess:
    print("COMMAND " + " ".join(command), flush=True)
    result = subprocess.run(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)
    if result.returncode != 0:
        raise RuntimeError(
            "command exited {}: {}".format(result.returncode, " ".join(command))
        )
    return result


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _directories, filenames in os.walk(str(path)):
        for filename in filenames:
            file_path = Path(root) / filename
            try:
                total += file_path.stat().st_size
            except FileNotFoundError:
                # Temporary downloader files may move atomically during a walk.
                continue
    return total


def human_bytes(value: int) -> str:
    amount = float(value)
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    for unit in units:
        if amount < 1024.0 or unit == units[-1]:
            return "{:.2f} {}".format(amount, unit)
        amount /= 1024.0
    raise AssertionError("unreachable")


def assert_environment() -> Dict[str, Any]:
    try:
        import scipy
        import scipy.io
    except ImportError as error:
        raise RuntimeError(
            "scipy.io is required by oxford_flowers102:2.1.1"
        ) from error
    actual = {
        "python": platform.python_version(),
        "scipy": scipy.__version__,
        "tensorflow": tf.__version__,
        "tensorflow_datasets": tfds.__version__,
        "tfds_nightly_distribution": importlib_metadata.version("tfds-nightly"),
        "visible_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "hostname": platform.node(),
    }
    for key, expected in EXPECTED_ENVIRONMENT.items():
        if actual[key] != expected:
            raise RuntimeError(
                "environment mismatch for {}: expected {!r}, found {!r}".format(
                    key, expected, actual[key]
                )
            )
    if actual["visible_gpus"] != []:
        raise RuntimeError("TensorFlow GPU devices must be empty: {}".format(actual["visible_gpus"]))
    if actual["cuda_visible_devices"] != "":
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be the empty string, found {!r}".format(
                actual["cuda_visible_devices"]
            )
        )
    print("LEGACY ENVIRONMENT " + json.dumps(actual, sort_keys=True), flush=True)
    return actual


def assert_builder_version(task: str, tfds_root: Path) -> str:
    spec = get_task(task)
    requested_version = spec.tfds_builder.rsplit(":", 1)[1]
    builder = tfds.builder(spec.tfds_builder, data_dir=str(tfds_root))
    actual_version = str(builder.info.version)
    if actual_version != requested_version:
        raise RuntimeError(
            "{} resolved to {}, expected {}".format(
                spec.tfds_builder, actual_version, requested_version
            )
        )
    print(
        "VERSION ASSERT {} requested={} actual={}".format(
            task, spec.tfds_builder, actual_version
        ),
        flush=True,
    )
    return actual_version


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError("expected JSON object in {}".format(path))
    return value


def preparation_status(result: subprocess.CompletedProcess, task: str) -> str:
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    expected = {"PREPARED {}".format(task), "SKIPPED_VALID {}".format(task)}
    matches = [line for line in lines if line in expected]
    if len(matches) != 1:
        raise RuntimeError(
            "could not identify preparation status for {} in {!r}".format(
                task, result.stdout
            )
        )
    return matches[0].split()[0]


def provenance_summary(path: Path) -> Dict[str, Any]:
    provenance = load_json(path)
    splits = provenance.get("splits")
    if not isinstance(splits, dict):
        raise RuntimeError("invalid provenance splits in {}".format(path))
    independent_records = []
    for split in ("train800", "val200", "test"):
        records = splits.get(split)
        if not isinstance(records, list):
            raise RuntimeError("missing provenance split {}".format(split))
        independent_records.extend(records)
    source_ids = [record.get("source_id") for record in independent_records]
    if any(not isinstance(value, str) or not value for value in source_ids):
        raise RuntimeError("invalid source ID in {}".format(path))
    if len(source_ids) != len(set(source_ids)):
        raise RuntimeError("duplicate source IDs across independent splits")
    native = [
        (record.get("native_key"), record.get("native_value"))
        for record in independent_records
        if record.get("native_key") is not None
    ]
    native_counter = Counter(native)
    native_unique = all(count == 1 for count in native_counter.values())
    if native and not native_unique:
        raise RuntimeError(
            "non-unique native identifiers detected; a task-specific absolute-index policy is required"
        )
    if not native:
        identity_method = "base_split:absolute_index"
    elif len(native) == len(independent_records):
        identity_method = "native_identifier:" + ",".join(
            sorted({str(key) for key, _value in native})
        )
    else:
        identity_method = "mixed_native_and_base_split:absolute_index"
    return {
        "identity_method": identity_method,
        "native_identifier_records": len(native),
        "native_identifiers_unique": native_unique if native else None,
        "independent_source_ids": len(source_ids),
        "independent_source_ids_unique": True,
    }


def parse_loader_result(result: subprocess.CompletedProcess) -> Dict[str, Any]:
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("AOFT loader check produced no output")
    value = json.loads(lines[-1])
    if value.get("status") != "PASS":
        raise RuntimeError("AOFT loader did not report PASS")
    return value


def storage_record(
    *,
    before_downloads: int,
    after_downloads: int,
    before_roots: int,
    after_roots: int,
    tfds_path: Path,
    export_path: Path,
) -> Dict[str, Any]:
    image_count = sum(1 for path in (export_path / "images").rglob("*.png"))
    values = {
        "download_cache_before_bytes": before_downloads,
        "download_cache_after_bytes": after_downloads,
        "download_cache_added_bytes": max(0, after_downloads - before_downloads),
        "prepared_tfds_record_bytes": directory_size(tfds_path),
        "exported_dataset_bytes": directory_size(export_path),
        "exported_images": image_count,
        "total_additional_bytes": max(0, after_roots - before_roots),
        "measurement": "apparent file bytes; per-task additions are before/after deltas",
    }
    values["human_readable"] = {
        key: human_bytes(value)
        for key, value in values.items()
        if key.endswith("_bytes") and isinstance(value, int)
    }
    return values


def update_documentation(document: Path, evidence: Mapping[str, Any]) -> None:
    start = "<!-- B3_BATCH1_START -->"
    end = "<!-- B3_BATCH1_END -->"
    rows = []
    for record in evidence["datasets"]:
        counts = record["split_counts"]
        rows.append(
            "| `{}` | `{}` | {} | {} | {} | {} | {} | {} |".format(
                record["dataset"],
                record["actual_tfds_version"],
                counts["train800"],
                counts["val200"],
                counts["train800val200"],
                counts["test"],
                record["provenance"]["identity_method"],
                record["storage"]["human_readable"]["total_additional_bytes"],
            )
        )
    body = "\n".join(
        [
            start,
            "## B3 Batch 1",
            "",
            "Completed on `{}` on Slurm compute node `{}` using the verified ".format(
                evidence["completed_utc"], evidence["environment"]["hostname"]
            )
            + "legacy environment with TensorFlow GPU visibility disabled.",
            "",
            "| Task | TFDS version | train800 | val200 | train800val200 | test | Provenance identity | Added storage |",
            "|---|---:|---:|---:|---:|---:|---|---:|",
        ]
        + rows
        + [
            "",
            "Every task passed strict validation, the unmodified AOFT `ImageFilelist`",
            "check, CPU `[4, 3, 224, 224]` DataLoader checks for all four lists, and",
            "an identical second preparation invocation returned `SKIPPED_VALID`.",
            "SVHN used only `train` and `test`; `extra` was not selected.",
            end,
            "",
        ]
    )
    original = document.read_text(encoding="utf-8")
    if start in original or end in original:
        if original.count(start) != 1 or original.count(end) != 1:
            raise RuntimeError("malformed existing B3 documentation markers")
        prefix, remainder = original.split(start, 1)
        _old, suffix = remainder.split(end, 1)
        updated = prefix.rstrip() + "\n\n" + body + suffix.lstrip("\n")
    else:
        updated = original.rstrip() + "\n\n" + body
    temporary = document.with_suffix(document.suffix + ".partial")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(document)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--pytorch-python", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    data_root = args.data_root.resolve()
    source_root = args.source_root.resolve()
    tfds_root = source_root / "tfds"
    downloads_root = tfds_root / "downloads"
    environment = assert_environment()
    batch_started = utc_now()
    dataset_records = []

    for task in TASK_ORDER:
        print("\n===== B3 DATASET {} =====".format(task), flush=True)
        spec = get_task(task)
        expected_counts = EXPECTED_SPLIT_COUNTS[task]
        expected_expressions = split_expressions(spec, expected_counts)
        if task == "svhn" and any(
            "extra" in expression for expression in expected_expressions.values()
        ):
            raise RuntimeError("SVHN split expressions must never use extra")
        print(
            "RESOLVED VPT SPLITS {}".format(
                json.dumps(expected_expressions, sort_keys=True)
            ),
            flush=True,
        )
        preflight_version = assert_builder_version(task, tfds_root)
        before_downloads = directory_size(downloads_root)
        before_roots = directory_size(data_root) + directory_size(source_root)

        prepare_command = [
            sys.executable,
            str(repo_root / "scripts" / "prepare_vtab_data.py"),
            "--dataset",
            task,
            "--data-root",
            str(data_root),
            "--source-root",
            str(source_root),
        ]
        first_prepare = run_checked(prepare_command, repo_root)
        first_status = preparation_status(first_prepare, task)

        validation_command = [
            sys.executable,
            str(repo_root / "scripts" / "validate_vtab_data.py"),
            "--dataset",
            task,
            "--data-root",
            str(data_root),
        ]
        run_checked(validation_command, repo_root)
        validation = validate_dataset(data_root, task)
        if validation["status"] != "PASS":
            raise RuntimeError("strict validation failed for {}".format(task))
        if validation["warnings"]:
            raise RuntimeError(
                "strict validation warnings for {}: {}".format(
                    task, validation["warnings"]
                )
            )

        task_root = data_root / task
        manifest = load_json(task_root / "preparation_manifest.json")
        actual_split_counts = manifest.get("tfds_split_counts")
        if actual_split_counts != expected_counts:
            raise RuntimeError(
                "{} TFDS split counts mismatch: expected {}, found {}".format(
                    task, expected_counts, actual_split_counts
                )
            )
        if manifest.get("split_expressions") != expected_expressions:
            raise RuntimeError(
                "{} split expressions mismatch: expected {}, found {}".format(
                    task, expected_expressions, manifest.get("split_expressions")
                )
            )
        requested_version = spec.tfds_builder.rsplit(":", 1)[1]
        if manifest.get("tfds_version") != requested_version:
            raise RuntimeError("{} manifest version mismatch".format(task))
        expected_export_counts = {
            "train800": 800,
            "val200": 200,
            "train800val200": 1000,
            "test": expected_counts[spec.test_source],
        }
        if manifest.get("counts") != expected_export_counts:
            raise RuntimeError(
                "{} export counts mismatch: expected {}, found {}".format(
                    task, expected_export_counts, manifest.get("counts")
                )
            )
        if task == "svhn":
            selected_text = json.dumps(expected_expressions, sort_keys=True)
            if "extra" in selected_text:
                raise RuntimeError("SVHN extra split was selected")
            print("SVHN EXTRA SPLIT NOT USED", flush=True)

        provenance = provenance_summary(task_root / "source_provenance.json")
        loader_command = [
            str(args.pytorch_python),
            "-m",
            "scripts.check_vtab_aoft_loader",
            "--dataset",
            task,
            "--data-root",
            str(data_root),
        ]
        loader_result = parse_loader_result(run_checked(loader_command, repo_root))

        second_prepare = run_checked(prepare_command, repo_root)
        second_status = preparation_status(second_prepare, task)
        if second_status != "SKIPPED_VALID":
            raise RuntimeError(
                "{} second preparation returned {}, expected SKIPPED_VALID".format(
                    task, second_status
                )
            )

        builder = tfds.builder(spec.tfds_builder, data_dir=str(tfds_root))
        after_downloads = directory_size(downloads_root)
        after_roots = directory_size(data_root) + directory_size(source_root)
        storage = storage_record(
            before_downloads=before_downloads,
            after_downloads=after_downloads,
            before_roots=before_roots,
            after_roots=after_roots,
            tfds_path=Path(str(builder.data_path)),
            export_path=task_root,
        )
        dataset_records.append(
            {
                "dataset": task,
                "requested_tfds_builder": spec.tfds_builder,
                "requested_tfds_version": requested_version,
                "actual_tfds_version": manifest["tfds_version"],
                "preflight_resolved_version": preflight_version,
                "split_expressions": expected_expressions,
                "historical_builder_split_counts": actual_split_counts,
                "split_counts": expected_export_counts,
                "class_count": spec.num_classes,
                "provenance": provenance,
                "validation_status": validation["status"],
                "validation_warnings": validation["warnings"],
                "validation_errors": validation["errors"],
                "aoft_loader": loader_result,
                "dataloader_status": "PASS",
                "first_preparation_status": first_status,
                "idempotent_second_run_status": second_status,
                "storage": storage,
                "completed_utc": utc_now(),
            }
        )
        print(
            "DATASET PASS {} storage={}".format(
                task, json.dumps(storage, sort_keys=True)
            ),
            flush=True,
        )

    evidence = {
        "schema_version": 1,
        "batch": "B3 Batch 1",
        "status": "PASS",
        "started_utc": batch_started,
        "completed_utc": utc_now(),
        "environment": environment,
        "task_order": list(TASK_ORDER),
        "datasets": dataset_records,
    }
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    temporary_evidence = args.evidence.with_suffix(args.evidence.suffix + ".partial")
    temporary_evidence.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_evidence.replace(args.evidence)
    update_documentation(repo_root / "VTAB_DATA_PREPARATION.md", evidence)

    focused_tests = [
        str(args.pytorch_python),
        "-m",
        "unittest",
        "-v",
        "tests.test_vtab_data_pipeline",
    ]
    full_tests = [
        str(args.pytorch_python),
        "-m",
        "unittest",
        "discover",
        "-s",
        "tests",
        "-v",
    ]
    run_checked(focused_tests, repo_root)
    run_checked(full_tests, repo_root)
    run_checked(["git", "diff", "--check"], repo_root)
    print("B3 BATCH 1 COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("B3 BATCH 1 FAIL: {}".format(error), file=sys.stderr, flush=True)
        raise
