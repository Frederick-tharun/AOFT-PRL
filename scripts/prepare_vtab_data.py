#!/usr/bin/env python3
"""Export pinned TFDS VTAB tasks into AOFT image-list format."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from .validate_vtab_data import validate_dataset
    from .vtab_tasks import (
        TASKS,
        TASK_ADAPTATION_COMMIT,
        VPT_COMMIT,
        TaskSpec,
        get_task,
        image_store,
        protocol_fingerprint,
        protocol_record,
        source_positions,
        split_expressions,
    )
except ImportError:  # Direct script execution.
    from validate_vtab_data import validate_dataset
    from vtab_tasks import (
        TASKS,
        TASK_ADAPTATION_COMMIT,
        VPT_COMMIT,
        TaskSpec,
        get_task,
        image_store,
        protocol_fingerprint,
        protocol_record,
        source_positions,
        split_expressions,
    )


MANIFEST_NAME = "preparation_manifest.json"
PROVENANCE_NAME = "source_provenance.json"
NATIVE_ID_KEYS = (
    "filename", "file_name", "id", "image/file_name", "image/filename", "name")


def _label(example: dict[str, Any], kind: str) -> int:
    if kind == "label":
        return int(example["label"])
    if kind == "clevr_count":
        return int(np.asarray(example["objects"]["size"]).size - 3)
    if kind == "clevr_dist":
        distance = float(np.min(example["objects"]["pixel_coords"][:, 2]))
        thresholds = np.asarray([0.0, 8.0, 8.5, 9.0, 9.5, 10.0, 100.0])
        return int(np.flatnonzero((thresholds - distance) < 0).max())
    if kind == "kitti_closest_vehicle_distance":
        object_types = np.asarray(example["objects"]["type"])
        locations = np.asarray(example["objects"]["location"])
        vehicle_distances = locations[object_types < 3, 2]
        distance = float(np.min(np.append(vehicle_distances, 1000.0)))
        thresholds = np.asarray([-100.0, 8.0, 20.0, 999.0])
        return int(np.flatnonzero((thresholds - distance) < 0).max())
    if kind == "dsprites_location":
        return int(np.floor(float(example["label_x_position"]) / 2.0))
    if kind == "dsprites_orientation":
        return int(np.floor(float(example["label_orientation"]) / 2.5))
    if kind == "smallnorb_azimuth":
        return int(example["label_azimuth"])
    if kind == "smallnorb_elevation":
        return int(example["label_elevation"])
    raise ValueError(f"unsupported label transform: {kind}")


def _rgb_uint8(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype == np.bool_:
        array = array.astype(np.uint8) * 255
    elif np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if array.size and float(np.nanmax(array)) <= 1.0 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=2)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected an RGB-convertible image, got {array.shape}")
    return array


def _preprocess_image(image: Any, identifier: str) -> np.ndarray:
    """Apply the task-specific VPT image preprocessing contract."""

    if identifier == "rgb_uint8_v1":
        return _rgb_uint8(image)
    if identifier == "vpt_dsprites_binary_rgb_255_v1":
        array = np.asarray(image)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[:, :, 0]
        if array.ndim != 2:
            raise ValueError(f"expected a one-channel dSprites image, got {array.shape}")
        if array.dtype == np.bool_:
            array = array.astype(np.uint8)
        if array.dtype != np.uint8:
            raise ValueError(f"expected uint8/bool dSprites pixels, got {array.dtype}")
        if not np.all((array == 0) | (array == 1)):
            raise ValueError("expected binary dSprites pixels with values {0, 1}")
        return np.repeat(array[:, :, None], 3, axis=2) * np.uint8(255)
    raise ValueError(f"unsupported image preprocessing identifier: {identifier}")


def _atomic_image(
    path: Path,
    image: Any,
    *,
    overwrite: bool,
    preprocessing: str,
) -> None:
    if path.is_file() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    Image.fromarray(_preprocess_image(image, preprocessing), mode="RGB").save(
        temporary, format="PNG"
    )
    temporary.replace(path)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _native_identity(example: dict[str, Any]) -> tuple[str, str] | None:
    for key in NATIVE_ID_KEYS:
        if key not in example:
            continue
        value = np.asarray(example[key])
        if value.ndim != 0:
            continue
        scalar = value.item()
        if isinstance(scalar, bytes):
            scalar = scalar.decode("utf-8")
        text = str(scalar)
        if text:
            return key, text
    return None


def _is_complete(data_root: Path, spec: TaskSpec) -> bool:
    task_dir = data_root / spec.name
    manifest_path = task_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    split_counts = manifest.get("tfds_split_counts")
    if not isinstance(split_counts, dict):
        return False
    try:
        expected_protocol = protocol_record(spec, split_counts)
    except (KeyError, TypeError, ValueError):
        return False
    expected_fingerprint = protocol_fingerprint(expected_protocol)
    if (
        manifest.get("protocol") != expected_protocol
        or manifest.get("protocol_fingerprint") != expected_fingerprint
        or manifest.get("split_expressions")
        != expected_protocol["split_expressions"]
    ):
        return False
    return validate_dataset(data_root, spec.name)["status"] == "PASS"


def prepare_dataset(
    data_root: Path,
    source_root: Path,
    spec: TaskSpec,
    *,
    force: bool,
) -> dict[str, Any]:
    """Download/prepare one pinned task and export its four lists."""

    data_root = data_root.resolve()
    source_root = source_root.resolve()
    task_dir = data_root / spec.name
    if spec.manual:
        raise RuntimeError(f"{spec.name} requires manual acquisition: {spec.notes}")
    if _is_complete(data_root, spec) and not force:
        return {"dataset": spec.name, "status": "SKIPPED_VALID"}
    if task_dir.exists() and any(task_dir.iterdir()) and not force:
        report = validate_dataset(data_root, spec.name)
        raise RuntimeError(
            f"partial or incompatible export detected at {task_dir}; "
            f"validation={report['status']}. Re-run with --force to overwrite "
            "known outputs; nothing is recursively deleted."
        )

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import tensorflow_datasets as tfds

    tfds_root = source_root / "tfds"
    tfds_root.mkdir(parents=True, exist_ok=True)
    builder = tfds.builder(spec.tfds_builder, data_dir=str(tfds_root))
    builder.download_and_prepare()
    actual_version = str(builder.info.version)
    expected_version = spec.tfds_builder.rsplit(":", 1)[1]
    if actual_version != expected_version:
        raise RuntimeError(
            f"TFDS version mismatch for {spec.name}: expected {expected_version}, "
            f"loaded {actual_version}"
        )
    split_counts = {
        name: int(info.num_examples) for name, info in builder.info.splits.items()
    }
    expressions = split_expressions(spec, split_counts)
    protocol = protocol_record(spec, split_counts)
    physical_images, relative_prefix = image_store(data_root, spec)

    exported: dict[str, list[tuple[str, int]]] = {}
    provenance: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train800", "val200", "test"):
        expression = expressions[split_name]
        dataset = builder.as_dataset(split=expression, shuffle_files=False)
        entries: list[tuple[str, int]] = []
        source_entries: list[dict[str, Any]] = []
        positions = iter(source_positions(expression, split_counts))
        for index, example in enumerate(tfds.as_numpy(dataset)):
            relative = f"{relative_prefix}/{split_name}_{index:06d}.png"
            base_split, source_index = next(positions)
            target = physical_images / f"{split_name}_{index:06d}.png"
            _atomic_image(
                target,
                example["image"],
                overwrite=force,
                preprocessing=spec.image_preprocessing,
            )
            label = _label(example, spec.label_kind)
            if not 0 <= label < spec.num_classes:
                raise RuntimeError(
                    f"derived label {label} outside [0, {spec.num_classes - 1}]"
                )
            entries.append((relative, label))
            native = _native_identity(example)
            if native is None:
                source_id = (
                    f"{spec.shared_source_key}:{base_split}:{source_index}"
                )
                native_key = native_value = None
            else:
                native_key, native_value = native
                if native_key == "image/file_name":
                    source_id = (
                        f"{spec.shared_source_key}:{native_key}:"
                        f"label:{label}:{native_value}"
                    )
                else:
                    source_id = (
                        f"{spec.shared_source_key}:{native_key}:{native_value}"
                    )
            source_entries.append(
                {
                    "path": relative,
                    "label": label,
                    "source_id": source_id,
                    "source_position": f"{base_split}:{source_index}",
                    "native_key": native_key,
                    "native_value": native_value,
                }
            )
        if next(positions, None) is not None:
            raise RuntimeError(
                f"{split_name} yielded fewer examples than {expression}"
            )
        exported[split_name] = entries
        provenance[split_name] = source_entries

    exported["train800val200"] = exported["train800"] + exported["val200"]
    provenance["train800val200"] = (
        provenance["train800"] + provenance["val200"]
    )
    for split_name, entries in exported.items():
        body = "".join(f"{path} {label}\n" for path, label in entries)
        _atomic_text(task_dir / f"{split_name}.txt", body)
    _atomic_text(
        task_dir / PROVENANCE_NAME,
        json.dumps({"schema_version": 1, "splits": provenance}, indent=2) + "\n",
    )

    manifest = {
        "status": "complete",
        "dataset": spec.name,
        "tfds_builder": spec.tfds_builder,
        "tfds_version": actual_version,
        "tfds_split_counts": split_counts,
        "vpt_commit": VPT_COMMIT,
        "task_adaptation_commit": TASK_ADAPTATION_COMMIT,
        "split_expressions": expressions,
        "counts": {key: len(value) for key, value in exported.items()},
        "provenance_file": PROVENANCE_NAME,
        "protocol": protocol,
        "protocol_fingerprint": protocol_fingerprint(protocol),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_text(task_dir / MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
    report = validate_dataset(data_root, spec.name)
    if report["status"] != "PASS":
        raise RuntimeError(
            f"post-export validation failed: {json.dumps(report['errors'], indent=2)}"
        )
    return {"dataset": spec.name, "status": "PREPARED", "validation": report}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(TASKS))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    spec = get_task(args.dataset)
    if args.dry_run:
        physical, relative = image_store(args.data_root, spec)
        print(f"DRY RUN dataset={spec.name}")
        print(f"  builder={spec.tfds_builder}")
        print(f"  manual={spec.manual}")
        print(f"  task_dir={args.data_root / spec.name}")
        print(f"  image_store={physical} (list prefix {relative})")
        print(f"  source_root={args.source_root}")
        return 0
    try:
        result = prepare_dataset(
            args.data_root,
            args.source_root,
            spec,
            force=args.force,
        )
    except (RuntimeError, ValueError) as error:
        print(f"FAIL {spec.name}: {error}")
        return 1
    print(f"{result['status']} {spec.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
