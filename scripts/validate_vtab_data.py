#!/usr/bin/env python3
"""Strict validator for the repository-facing VTAB-1k export layout."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError

try:
    from .part1_config import PREPARED_RELEASE_MODE, PREPARED_RELEASE_SOURCES
    from .vtab_tasks import (
        SPLIT_FILES,
        TASKS,
        get_task,
        protocol_fingerprint,
        protocol_record,
        source_positions,
    )
except ImportError:  # Direct script execution.
    from part1_config import PREPARED_RELEASE_MODE, PREPARED_RELEASE_SOURCES
    from vtab_tasks import (
        SPLIT_FILES,
        TASKS,
        get_task,
        protocol_fingerprint,
        protocol_record,
        source_positions,
    )


MANIFEST_NAME = "preparation_manifest.json"
PROVENANCE_NAME = "source_provenance.json"
EXPECTED_COUNTS = {
    "train800.txt": 800,
    "val200.txt": 200,
    "train800val200.txt": 1000,
}
LOGICAL_EXCLUSION_SPLITS = ("train800", "val200", "test")
BUILDER_EXCLUSION_SPLITS = (
    "builder_train",
    "builder_validation",
    "builder_test",
)
VALID_EXCLUSION_SPLITS = LOGICAL_EXCLUSION_SPLITS + BUILDER_EXCLUSION_SPLITS
PREPARED_RELEASE_PIN_KEYS = ("source", "filename", "sha256", "size_bytes")


def expected_protocol(
    spec: Any, split_counts: Any, source_acquisition: Any = None
) -> dict[str, Any]:
    """Return the protocol an export must record for its declared source."""

    protocol = protocol_record(spec, split_counts)
    if not (
        isinstance(source_acquisition, dict)
        and source_acquisition.get("mode") == PREPARED_RELEASE_MODE
    ):
        return protocol
    release = PREPARED_RELEASE_SOURCES.get(spec.name)
    if release is None:
        raise ValueError(f"{spec.name} has no registered prepared release")
    for key in PREPARED_RELEASE_PIN_KEYS:
        if source_acquisition.get(key) != release[key]:
            raise ValueError(f"prepared release {key} does not match the registered pin")
    protocol.update(
        source_identity="prepared_release_member_path_v1",
        image_preprocessing="verbatim_prepared_release_image_v1",
        source_release={key: release[key] for key in PREPARED_RELEASE_PIN_KEYS},
    )
    return protocol


def _parse_list(
    data_root: Path,
    task_dir: Path,
    filename: str,
    num_classes: int,
    image_cache: dict[Path, str | None],
) -> tuple[list[tuple[str, int]], list[str], list[str]]:
    entries: list[tuple[str, int]] = []
    errors: list[str] = []
    warnings: list[str] = []
    list_path = task_dir / filename
    if not list_path.is_file():
        return entries, [f"missing list file: {list_path}"], warnings

    seen: set[str] = set()
    for line_number, raw_line in enumerate(
        list_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        parts = raw_line.split()
        if len(parts) != 2:
            errors.append(
                f"{filename}:{line_number}: expected exactly 'relative/path integer_label'"
            )
            continue
        relative, label_text = parts
        pure_path = PurePosixPath(relative)
        if pure_path.is_absolute():
            errors.append(f"{filename}:{line_number}: path must be relative: {relative}")
            continue
        try:
            label = int(label_text)
        except ValueError:
            errors.append(f"{filename}:{line_number}: label is not an integer: {label_text}")
            continue
        if not 0 <= label < num_classes:
            errors.append(
                f"{filename}:{line_number}: label {label} outside [0, {num_classes - 1}]"
            )
        if relative in seen:
            warnings.append(f"{filename}:{line_number}: duplicate image path: {relative}")
            errors.append(f"{filename}: duplicate image path: {relative}")
        seen.add(relative)

        image_path = (task_dir / relative).resolve()
        try:
            image_path.relative_to(data_root.resolve())
        except ValueError:
            errors.append(
                f"{filename}:{line_number}: image escapes data root: {relative}"
            )
            entries.append((relative, label))
            continue

        cached_error = image_cache.get(image_path)
        if image_path not in image_cache:
            cached_error = None
            if not image_path.is_file():
                cached_error = f"missing image: {relative}"
            else:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except (OSError, UnidentifiedImageError) as error:
                    cached_error = f"unreadable image {relative}: {error}"
            image_cache[image_path] = cached_error
        if cached_error:
            errors.append(f"{filename}:{line_number}: {cached_error}")
        entries.append((relative, label))
    return entries, errors, warnings


def _read_json(path: Path, description: str) -> tuple[dict[str, Any], list[str]]:
    if not path.is_file():
        return {}, [f"missing {description}: {path}"]
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {}, [f"invalid {description} {path}: {error}"]
    if not isinstance(value, dict):
        return {}, [f"{description} must contain a JSON object: {path}"]
    return value, []


def _validate_provenance(
    parsed: dict[str, list[tuple[str, int]]],
    provenance: dict[str, Any],
) -> tuple[list[str], dict[str, set[str]]]:
    errors: list[str] = []
    source_ids: dict[str, set[str]] = {}
    records: dict[str, Counter[tuple[str, int]]] = {}
    if provenance.get("schema_version") != 1:
        errors.append("source provenance schema_version must be 1")
    splits = provenance.get("splits")
    if not isinstance(splits, dict):
        return errors + ["source provenance splits must be an object"], source_ids

    for filename in SPLIT_FILES:
        logical_name = filename[:-4]
        entries = parsed.get(filename, [])
        source_entries = splits.get(logical_name)
        if not isinstance(source_entries, list):
            errors.append(f"missing source provenance split: {logical_name}")
            continue
        if len(source_entries) != len(entries):
            errors.append(
                f"{filename}: provenance has {len(source_entries)} entries, "
                f"list has {len(entries)}"
            )
        identities: list[str] = []
        identity_labels: list[tuple[str, int]] = []
        for index, (list_entry, source_entry) in enumerate(
            zip(entries, source_entries), start=1
        ):
            if not isinstance(source_entry, dict):
                errors.append(f"{logical_name}:{index}: provenance entry is not an object")
                continue
            path, label = list_entry
            if (
                source_entry.get("path") != path
                or source_entry.get("label") != label
            ):
                errors.append(
                    f"{logical_name}:{index}: provenance path/label mismatch"
                )
            source_id = source_entry.get("source_id")
            source_position = source_entry.get("source_position")
            if not isinstance(source_id, str) or not source_id:
                errors.append(f"{logical_name}:{index}: invalid source_id")
                continue
            if not isinstance(source_position, str) or not source_position:
                errors.append(f"{logical_name}:{index}: invalid source_position")
            identities.append(source_id)
            identity_labels.append((source_id, label))
        if len(identities) != len(set(identities)):
            errors.append(f"{logical_name}: duplicate source identities")
        source_ids[logical_name] = set(identities)
        records[logical_name] = Counter(identity_labels)

    train_ids = source_ids.get("train800", set())
    val_ids = source_ids.get("val200", set())
    test_ids = source_ids.get("test", set())
    if train_ids & val_ids:
        errors.append("train800/val200 source-identity overlap")
    if test_ids & train_ids:
        errors.append("test/train800 source-identity overlap")
    if test_ids & val_ids:
        errors.append("test/val200 source-identity overlap")
    expected_trainval = records.get("train800", Counter()) + records.get(
        "val200", Counter()
    )
    if records.get("train800val200", Counter()) != expected_trainval:
        errors.append(
            "train800val200 provenance is not exactly the source-ID/label union"
        )
    return errors, source_ids


def validate_dataset(data_root: Path, dataset: str) -> dict[str, Any]:
    """Validate one task without mutating it and return a JSON-safe report."""

    spec = get_task(dataset)
    data_root = data_root.resolve()
    task_dir = data_root / dataset
    errors: list[str] = []
    warnings: list[str] = []
    parsed: dict[str, list[tuple[str, int]]] = {}
    image_cache: dict[Path, str | None] = {}
    manifest: dict[str, Any] = {}
    provenance: dict[str, Any] = {}

    if not task_dir.is_dir():
        errors.append(f"missing dataset directory: {task_dir}")
    else:
        for filename in SPLIT_FILES:
            entries, split_errors, split_warnings = _parse_list(
                data_root,
                task_dir,
                filename,
                spec.num_classes,
                image_cache,
            )
            parsed[filename] = entries
            errors.extend(split_errors)
            warnings.extend(split_warnings)
        manifest, manifest_errors = _read_json(
            task_dir / MANIFEST_NAME, "preparation manifest"
        )
        errors.extend(manifest_errors)
        provenance_name = manifest.get("provenance_file", PROVENANCE_NAME)
        if not isinstance(provenance_name, str):
            errors.append("manifest provenance_file must be a string")
        else:
            provenance, provenance_errors = _read_json(
                task_dir / provenance_name, "source provenance"
            )
            errors.extend(provenance_errors)

    if manifest:
        split_counts = manifest.get("tfds_split_counts")
        if not isinstance(split_counts, dict):
            errors.append("manifest tfds_split_counts must be an object")
        else:
            try:
                required_protocol = expected_protocol(
                    spec, split_counts, manifest.get("source_acquisition")
                )
            except (KeyError, TypeError, ValueError) as error:
                errors.append(f"cannot resolve current protocol: {error}")
            else:
                expected_fingerprint = protocol_fingerprint(required_protocol)
                if manifest.get("protocol") != required_protocol:
                    errors.append("stale or incompatible protocol record")
                if manifest.get("protocol_fingerprint") != expected_fingerprint:
                    errors.append("stale or invalid protocol fingerprint")
                if (
                    manifest.get("split_expressions")
                    != required_protocol["split_expressions"]
                ):
                    errors.append("manifest split expressions do not match protocol")
                exclusion_log = manifest.get("exclusion_log", [])
                if not isinstance(exclusion_log, list):
                    errors.append("manifest exclusion_log must be a list")
                    exclusion_log = []
                configured = []
                exclusions_by_split = Counter()
                for record in exclusion_log:
                    if not isinstance(record, dict):
                        errors.append("manifest exclusion_log entries must be objects")
                        continue
                    source = record.get("configured_source")
                    split = record.get("split")
                    native = record.get("native_value")
                    if record.get("action") != "EXCLUDED_EXACT_SOURCE":
                        errors.append("manifest exclusion_log has invalid action")
                    if not isinstance(source, str) or not isinstance(native, str):
                        errors.append("manifest exclusion_log source values must be strings")
                        continue
                    normalized_native = native.replace("\\", "/").lstrip("/")
                    normalized_source = source.replace("\\", "/").lstrip("/")
                    if normalized_native != normalized_source:
                        errors.append("manifest exclusion_log native/configured source mismatch")
                    if split not in VALID_EXCLUSION_SPLITS:
                        errors.append("manifest exclusion_log has invalid split")
                    elif split in LOGICAL_EXCLUSION_SPLITS:
                        exclusions_by_split[split] += 1
                    configured.append(source)
                if sorted(configured) != sorted(spec.excluded_sources):
                    errors.append("manifest exclusion_log does not exactly match task protocol")
                if spec.excluded_sources and isinstance(manifest.get("counts"), dict):
                    for logical_name in ("train800", "val200", "test"):
                        expression = required_protocol["split_expressions"][logical_name]
                        raw_count = sum(
                            1 for _ in source_positions(expression, split_counts)
                        )
                        expected_count = raw_count - exclusions_by_split[logical_name]
                        if manifest["counts"].get(logical_name) != expected_count:
                            errors.append(
                                f"manifest {logical_name} count does not equal "
                                "pinned split minus exact exclusions"
                            )
        manifest_counts = manifest.get("counts")
        if not isinstance(manifest_counts, dict):
            errors.append("manifest counts must be an object")
        else:
            for filename, logical_name in (
                ("train800.txt", "train800"),
                ("val200.txt", "val200"),
                ("train800val200.txt", "train800val200"),
                ("test.txt", "test"),
            ):
                expected = manifest_counts.get(logical_name)
                actual = len(parsed.get(filename, ()))
                if not isinstance(expected, int) or actual != expected:
                    errors.append(
                        f"{filename}: manifest expected {expected}, found {actual}"
                    )

    for filename, expected in EXPECTED_COUNTS.items():
        actual = len(parsed.get(filename, ()))
        if actual != expected:
            errors.append(f"{filename}: expected {expected} entries, found {actual}")

    provenance_errors, source_ids = _validate_provenance(parsed, provenance)
    errors.extend(provenance_errors)

    train = parsed.get("train800.txt", [])
    val = parsed.get("val200.txt", [])
    trainval = parsed.get("train800val200.txt", [])
    test = parsed.get("test.txt", [])
    train_paths = {path for path, _label in train}
    val_paths = {path for path, _label in val}
    test_paths = {path for path, _label in test}
    overlap = train_paths & val_paths
    if overlap:
        errors.append(f"train800/val200 overlap: {len(overlap)} image paths")
    expected_union = set(train) | set(val)
    if set(trainval) != expected_union or len(trainval) != len(expected_union):
        errors.append("train800val200 is not exactly the train800/val200 union")
    test_overlap = test_paths & (train_paths | val_paths)
    if test_overlap:
        errors.append(f"test/train-val overlap: {len(test_overlap)} image paths")

    labels = [label for entries in parsed.values() for _path, label in entries]
    unique_paths = {path for entries in parsed.values() for path, _label in entries}
    unique_source_ids = (
        set().union(*source_ids.values()) if source_ids else set()
    )
    return {
        "dataset": dataset,
        "status": "PASS" if not errors else "FAIL",
        "class_range": [0, spec.num_classes - 1],
        "counts": {filename: len(parsed.get(filename, ())) for filename in SPLIT_FILES},
        "label_min": min(labels) if labels else None,
        "label_max": max(labels) if labels else None,
        "unique_labels": len(set(labels)),
        "unique_images": len(unique_paths),
        "unique_source_ids": len(unique_source_ids),
        "errors": errors,
        "warnings": warnings,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dataset", choices=tuple(TASKS))
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--json-report", type=Path)
    return parser


def main() -> int:
    args = _parser().parse_args()
    datasets = tuple(TASKS) if args.all else (args.dataset,)
    reports = [validate_dataset(args.data_root, dataset) for dataset in datasets]
    for report in reports:
        counts = report["counts"]
        count_text = ", ".join(f"{key[:-4]}={value}" for key, value in counts.items())
        print(f"{report['status']} {report['dataset']}: {count_text}")
        for error in report["errors"]:
            print(f"  ERROR: {error}")
        for warning in report["warnings"]:
            print(f"  WARNING: {warning}")
    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(
            json.dumps({"datasets": reports}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if all(report["status"] == "PASS" for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
