#!/usr/bin/env python3
"""Export pinned TFDS VTAB tasks into AOFT image-list format."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
import tarfile
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

try:
    from .part1_config import (
        PREPARED_RELEASE_MODE,
        PREPARED_RELEASE_SOURCES,
        VERIFIED_SOURCE_FALLBACKS,
    )
    from .validate_vtab_data import expected_protocol, validate_dataset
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
    from part1_config import (
        PREPARED_RELEASE_MODE,
        PREPARED_RELEASE_SOURCES,
        VERIFIED_SOURCE_FALLBACKS,
    )
    from validate_vtab_data import expected_protocol, validate_dataset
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


def _historical_vpt_label(example: dict[str, Any], kind: str) -> int:
    """Independently evaluate the pinned VPT target transformation."""
    if kind == "clevr_count":
        return int(np.size(np.asarray(example["objects"]["size"])) - 3)
    if kind == "clevr_dist":
        distance = float(np.min(np.asarray(example["objects"]["pixel_coords"])[:, 2]))
        thresholds = np.asarray([0.0, 8.0, 8.5, 9.0, 9.5, 10.0, 100.0])
        return int(np.max(np.where((thresholds - distance) < 0)[0]))
    if kind == "dsprites_location":
        return int(np.floor(float(example["label_x_position"]) / (32.0 / 16.0)))
    if kind == "dsprites_orientation":
        return int(np.floor(float(example["label_orientation"]) / (40.0 / 16.0)))
    if kind == "smallnorb_elevation":
        return int(example["label_elevation"])
    raise ValueError(f"unsupported structured VPT audit target: {kind}")


def _raw_target(example: dict[str, Any], kind: str) -> dict[str, Any]:
    """Return the source fields from which the VPT class is derived."""
    if kind == "clevr_count":
        return {"object_count": int(np.size(np.asarray(example["objects"]["size"])))}
    if kind == "clevr_dist":
        coordinates = np.asarray(example["objects"]["pixel_coords"])
        return {"minimum_pixel_coord_z": float(np.min(coordinates[:, 2]))}
    if kind == "dsprites_location":
        return {"label_x_position": int(example["label_x_position"]),
                "original_classes": 32, "requested_classes": 16,
                "division_factor": 2.0}
    if kind == "dsprites_orientation":
        return {"label_orientation": int(example["label_orientation"]),
                "original_classes": 40, "requested_classes": 16,
                "division_factor": 2.5}
    if kind == "smallnorb_elevation":
        return {"label_elevation": int(example["label_elevation"])}
    raise ValueError(f"unsupported structured raw target: {kind}")


def audit_structured_semantics(
    data_root: Path, source_root: Path, spec: TaskSpec, output: Path, *, examples: int,
) -> dict[str, Any]:
    """Audit raw TFDS targets against VPT formulas and exported class IDs."""
    supported = {"clevr_count", "clevr_dist", "dsprites_location",
                 "dsprites_orientation", "smallnorb_elevation"}
    if spec.label_kind not in supported:
        raise ValueError(f"{spec.name} is not an affected structured audit task")
    if examples < 50:
        raise ValueError("structured audit requires at least 50 examples")

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import tensorflow_datasets as tfds

    task_dir = data_root.resolve() / spec.name
    with (task_dir / MANIFEST_NAME).open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    with (task_dir / PROVENANCE_NAME).open("r", encoding="utf-8") as handle:
        provenance = json.load(handle)["splits"]

    builder = tfds.builder(spec.tfds_builder,
                           data_dir=str(source_root.resolve() / "tfds"))
    actual_version = str(builder.info.version)
    expected_version = spec.tfds_builder.rsplit(":", 1)[1]
    if actual_version != expected_version:
        raise RuntimeError(f"TFDS version mismatch for {spec.name}: "
                           f"expected {expected_version}, loaded {actual_version}")

    source_records = provenance["train800"][:examples]
    desired_native = {
        (item["native_key"], item["native_value"]): (index, item)
        for index, item in enumerate(source_records)
        if item.get("native_key") is not None
    }
    use_native_join = len(desired_native) == examples
    split = "train" if use_native_join else f"train[:{examples}]"
    raw_dataset = builder.as_dataset(split=split, shuffle_files=False)
    records_by_index = {}
    errors = []
    raw_records_scanned = 0

    def _record(index: int, example: dict[str, Any], exported: dict[str, Any]) -> None:
        vpt_target = _historical_vpt_label(example, spec.label_kind)
        our_target = _label(example, spec.label_kind)
        final_class_id = int(exported["label"])
        exact = vpt_target == our_target == final_class_id
        native = _native_identity(example)
        record = {
            "index": index,
            "source_example": {"source_id": exported["source_id"],
                               "source_position": exported["source_position"],
                               "exported_path": exported["path"],
                               "raw_native_key": native[0] if native else None,
                               "raw_native_value": native[1] if native else None},
            "raw_target": _raw_target(example, spec.label_kind),
            "vpt_transformed_target": vpt_target,
            "our_transformed_target": our_target,
            "class_id": final_class_id,
            "exact_match": exact,
        }
        records_by_index[index] = record
        if not exact:
            errors.append(record)

    for raw_index, example in enumerate(tfds.as_numpy(raw_dataset)):
        raw_records_scanned += 1
        if use_native_join:
            native = _native_identity(example)
            desired = desired_native.get(native)
            if desired is None:
                continue
            index, exported = desired
            _record(index, example, exported)
            if len(records_by_index) == examples:
                break
        else:
            _record(raw_index, example, source_records[raw_index])

    records = [records_by_index[index] for index in sorted(records_by_index)]
    if len(records) != examples:
        missing = sorted(set(range(examples)) - set(records_by_index))
        raise RuntimeError(f"{spec.name} matched {len(records)} audit examples, "
                           f"expected {examples}; missing exported indices {missing}")

    distributions = {}
    for split_name in ("train800", "val200", "train800val200", "test"):
        counts = Counter(int(item["label"]) for item in provenance[split_name])
        distributions[split_name] = {
            "total": len(provenance[split_name]),
            "class_counts": {str(class_id): counts.get(class_id, 0)
                             for class_id in range(spec.num_classes)},
        }

    result = {
        "status": "PASS" if not errors else "FAIL",
        "dataset": spec.name,
        "tfds_builder": spec.tfds_builder,
        "tfds_version": actual_version,
        "vpt_commit": VPT_COMMIT,
        "task_adaptation_commit": TASK_ADAPTATION_COMMIT,
        "raw_join_strategy": "native_identity" if use_native_join else "source_position",
        "raw_records_scanned": raw_records_scanned,
        "label_kind": spec.label_kind,
        "examples_required": examples,
        "examples_checked": len(records),
        "exact_matches": sum(int(item["exact_match"]) for item in records),
        "split_expressions": manifest["split_expressions"],
        "class_distributions": distributions,
        "representative_examples": records,
        "errors": errors,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_text(output, json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result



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


def _configured_exclusion(example: dict[str, Any], spec: TaskSpec) -> str | None:
    """Return the exact configured source path matched by this example, if any."""

    native = _native_identity(example)
    filename_keys = ("filename", "file_name", "image/file_name", "image/filename")
    if native is None or native[0] not in filename_keys:
        return None
    normalized = native[1].replace("\\", "/").lstrip("/")
    matches = [
        value for value in spec.excluded_sources
        if normalized == value.replace("\\", "/").lstrip("/")
    ]
    if len(matches) > 1:
        raise RuntimeError(f"ambiguous configured exclusions for {normalized!r}")
    return matches[0] if matches else None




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
        required_protocol = expected_protocol(
            spec, split_counts, manifest.get("source_acquisition")
        )
    except (KeyError, TypeError, ValueError):
        return False
    expected_fingerprint = protocol_fingerprint(required_protocol)
    if (
        manifest.get("protocol") != required_protocol
        or manifest.get("protocol_fingerprint") != expected_fingerprint
        or manifest.get("split_expressions")
        != required_protocol["split_expressions"]
    ):
        return False
    return validate_dataset(data_root, spec.name)["status"] == "PASS"


def _validated_source_record(
    spec: TaskSpec, archive: Optional[Path]
) -> Optional[dict[str, Any]]:
    expected = VERIFIED_SOURCE_FALLBACKS.get(spec.name)
    if archive is None:
        return None
    if expected is None:
        raise RuntimeError(
            f"{spec.name} has no registered verified-source archive"
        )
    archive = archive.resolve()
    sidecar = archive.with_name(archive.name + ".verification.json")
    if archive.name != expected["filename"] or not sidecar.is_file():
        raise RuntimeError("verified-source archive or verification sidecar is invalid")
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read verified-source sidecar: {error}")
    stat = archive.stat()
    required = {
        "status": "VERIFIED",
        "dataset": spec.name,
        "archive_path": str(archive),
        "source_url": expected["url"],
        "source_classification": expected["classification"],
        "expected_sha256": expected["sha256"],
        "observed_sha256": expected["sha256"],
        "expected_size_bytes": expected["size_bytes"],
        "observed_size_bytes": stat.st_size,
        "archive_mtime_ns": stat.st_mtime_ns,
    }
    mismatches = {
        key: {"expected": value, "observed": record.get(key)}
        for key, value in required.items()
        if record.get(key) != value
    }
    if stat.st_size != expected["size_bytes"]:
        mismatches["filesystem_size_bytes"] = {
            "expected": expected["size_bytes"], "observed": stat.st_size,
        }
    if mismatches:
        raise RuntimeError(
            "verified-source sidecar mismatch: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return dict(record, mode="VERIFIED_LOCAL_ARCHIVE")


def _sun_archive_source_name(filepath: str) -> str:
    normalized = filepath.replace("\\", "/").lstrip("/")
    prefix = "SUN397/"
    return normalized[len(prefix):] if normalized.startswith(prefix) else normalized


def _sun_archive_without_configured_sources(
    archive: Any, excluded_sources: tuple[str, ...]
) -> Any:
    """Filter only configured SUN members before the historical decoder runs."""
    excluded = {
        value.replace("\\", "/").lstrip("/") for value in excluded_sources
    }
    for filepath, file_object in archive:
        if _sun_archive_source_name(filepath) in excluded:
            # TAR_GZ_STREAM members are streaming objects.  Drain the one
            # excluded member so advancing the archive remains deterministic.
            file_object.read()
            continue
        yield filepath, file_object


def manual_source_status(dataset: str, source_root: Path) -> tuple[bool, str]:
    """Check whether the official manually-acquired files for a manual task exist."""

    manual_dir = source_root.resolve() / "tfds" / "downloads" / "manual"
    if dataset == "resisc45":
        required = manual_dir / "NWPU-RESISC45"
        ready = required.is_dir() and any(required.iterdir())
        message = (
            "resisc45 requires the official NWPU-RESISC45 archive, extracted so "
            f"that {required} is a directory of 45 class subfolders of .jpg "
            "images. Download it manually from "
            "https://1drv.ms/u/s!AmgKYzARBl5ca3HNaHIlzp_IXjs and extract it "
            f"there."
        )
        return ready, message
    if dataset == "diabetic_retinopathy":
        train_dir = manual_dir / "train"
        test_dir = manual_dir / "test"
        labels_csv = manual_dir / "trainLabels.csv"
        ready = (
            train_dir.is_dir() and any(train_dir.iterdir())
            and test_dir.is_dir() and any(test_dir.iterdir())
            and labels_csv.is_file()
        )
        message = (
            "diabetic_retinopathy requires the official Kaggle "
            "diabetic-retinopathy-detection competition data, unpacked so that "
            f"{train_dir} and {test_dir} contain the .jpeg train/test images "
            f"and {labels_csv} exists. Download it manually from "
            "https://www.kaggle.com/c/diabetic-retinopathy-detection/data."
        )
        return ready, message
    raise ValueError(f"no manual-source requirement defined for {dataset}")


def _install_local_source(builder: Any, spec: TaskSpec, archive: Path, tfds: Any) -> None:
    if spec.name == "dmlab":
        def _dmlab_local_split_generators(
            self: Any, dl_manager: Any
        ) -> list[Any]:
            resource = tfds.download.Resource(
                path=str(archive),
                extract_method=tfds.download.ExtractMethod.TAR_GZ,
            )
            path = dl_manager.extract(resource)
            return [
                tfds.core.SplitGenerator(
                    name=tfds.Split.TRAIN,
                    gen_kwargs={"images_dir_path": path, "split_name": "train"},
                ),
                tfds.core.SplitGenerator(
                    name=tfds.Split.VALIDATION,
                    gen_kwargs={
                        "images_dir_path": path, "split_name": "validation",
                    },
                ),
                tfds.core.SplitGenerator(
                    name=tfds.Split.TEST,
                    gen_kwargs={"images_dir_path": path, "split_name": "test"},
                ),
            ]

        builder._split_generators = types.MethodType(
            _dmlab_local_split_generators, builder
        )
        return
    if spec.name == "eurosat":
        def _eurosat_local_split_generators(
            self: Any, dl_manager: Any
        ) -> list[Any]:
            resource = tfds.download.Resource(
                path=str(archive),
                extract_method=tfds.download.ExtractMethod.ZIP,
            )
            extracted = dl_manager.extract(resource)
            path = os.path.join(str(extracted), self.builder_config.subdir)
            return [
                tfds.core.SplitGenerator(
                    name=tfds.Split.TRAIN,
                    gen_kwargs={
                        "path": path,
                        "selection": self.builder_config.selection,
                    },
                )
            ]

        builder._split_generators = types.MethodType(
            _eurosat_local_split_generators, builder
        )
        return
    if spec.name != "sun397" or builder.builder_config.name != "tfds":
        raise RuntimeError(
            f"no exact local-source hook for {spec.tfds_builder}"
        )

    def _sun_local_split_generators(self: Any, dl_manager: Any) -> list[Any]:
        images = tfds.download.Resource(
            path=str(archive),
            extract_method=tfds.download.ExtractMethod.TAR_GZ_STREAM,
        )
        subset_images = self._get_tfds_subsets_images()
        builder_split_for_source = {}
        for configured_source in spec.excluded_sources:
            native = "/" + configured_source.replace("\\", "/").lstrip("/")
            matches = [
                name
                for name, values in subset_images.items()
                if native in values
            ]
            if matches != ["tr"]:
                raise RuntimeError(
                    "SUN configured exclusion must resolve exactly to the "
                    "historical train subset: {} -> {}".format(
                        configured_source, matches
                    )
                )
            builder_split_for_source[configured_source] = "train"
        self._aoft_upstream_exclusions = [
            {
                "configured_source": configured_source,
                "native_value": configured_source,
                "split": "builder_train",
                "builder_split": builder_split_for_source[configured_source],
                "source_position": "train:UPSTREAM_EXCLUDED_BEFORE_DECODE",
                "action": "EXCLUDED_EXACT_SOURCE",
            }
            for configured_source in spec.excluded_sources
        ]
        return [
            tfds.core.SplitGenerator(
                name=tfds.Split.TRAIN,
                gen_kwargs={
                    "archive": _sun_archive_without_configured_sources(
                        dl_manager.iter_archive(images), spec.excluded_sources
                    ),
                    "subset_images": subset_images["tr"],
                },
            ),
            tfds.core.SplitGenerator(
                name=tfds.Split.TEST,
                gen_kwargs={
                    "archive": _sun_archive_without_configured_sources(
                        dl_manager.iter_archive(images), spec.excluded_sources
                    ),
                    "subset_images": subset_images["te"],
                },
            ),
            tfds.core.SplitGenerator(
                name=tfds.Split.VALIDATION,
                gen_kwargs={
                    "archive": _sun_archive_without_configured_sources(
                        dl_manager.iter_archive(images), spec.excluded_sources
                    ),
                    "subset_images": subset_images["va"],
                },
            ),
        ]

    builder._split_generators = types.MethodType(
        _sun_local_split_generators, builder
    )


def prepare_dataset(
    data_root: Path,
    source_root: Path,
    spec: TaskSpec,
    *,
    force: bool,
    verified_source_archive: Optional[Path] = None,
    prepared_release_archive: Optional[Path] = None,
) -> dict[str, Any]:
    """Download/prepare one pinned task and export its four lists."""

    data_root = data_root.resolve()
    source_root = source_root.resolve()
    task_dir = data_root / spec.name
    source_acquisition = _validated_source_record(
        spec, verified_source_archive
    )
    release = None
    if prepared_release_archive is not None:
        if verified_source_archive is not None:
            raise RuntimeError("use either a verified archive or a prepared release")
        release = PREPARED_RELEASE_SOURCES.get(spec.name)
        if release is None:
            raise RuntimeError(f"{spec.name} has no registered prepared release")
    if spec.manual:
        ready, message = manual_source_status(spec.name, source_root)
        if not ready:
            raise RuntimeError(message)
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
    if release is not None:
        metadata_version = str(builder.info.version)
        if metadata_version != spec.tfds_builder.rsplit(":", 1)[1]:
            raise RuntimeError(f"TFDS version mismatch for {spec.name}: {metadata_version}")
        return prepare_from_prepared_release(
            data_root,
            spec,
            Path(prepared_release_archive),
            release,
            {name: int(info.num_examples) for name, info in builder.info.splits.items()},
            metadata_version,
            force=force,
        )
    if source_acquisition is not None:
        _install_local_source(
            builder, spec, Path(source_acquisition["archive_path"]), tfds
        )
    builder.download_and_prepare()
    actual_version = str(builder.info.version)
    expected_version = spec.tfds_builder.rsplit(":", 1)[1]
    if actual_version != expected_version:
        raise RuntimeError(
            f"TFDS version mismatch for {spec.name}: expected {expected_version}, "
            f"loaded {actual_version}"
        )
    prepared_split_counts = {
        name: int(info.num_examples) for name, info in builder.info.splits.items()
    }
    upstream_exclusions = list(
        getattr(builder, "_aoft_upstream_exclusions", ())
    )
    split_counts = dict(prepared_split_counts)
    for exclusion in upstream_exclusions:
        builder_split = exclusion["builder_split"]
        split_counts[builder_split] += 1
    expressions = split_expressions(spec, split_counts)
    protocol = protocol_record(spec, split_counts)
    physical_images, relative_prefix = image_store(data_root, spec)

    exported: dict[str, list[tuple[str, int]]] = {}
    provenance: dict[str, list[dict[str, Any]]] = {}
    exclusion_log: list[dict[str, Any]] = [
        {
            key: value
            for key, value in exclusion.items()
            if key != "builder_split"
        }
        for exclusion in upstream_exclusions
    ]
    for split_name in ("train800", "val200", "test"):
        expression = expressions[split_name]
        dataset = builder.as_dataset(split=expression, shuffle_files=False)
        entries: list[tuple[str, int]] = []
        source_entries: list[dict[str, Any]] = []
        positions = iter(source_positions(expression, prepared_split_counts))
        for example in tfds.as_numpy(dataset):
            base_split, source_index = next(positions)
            excluded = _configured_exclusion(example, spec)
            if excluded is not None:
                exclusion_log.append(
                    {
                        "configured_source": excluded,
                        "native_value": _native_identity(example)[1],
                        "split": split_name,
                        "source_position": f"{base_split}:{source_index}",
                        "action": "EXCLUDED_EXACT_SOURCE",
                    }
                )
                continue
            export_index = len(entries)
            relative = f"{relative_prefix}/{split_name}_{export_index:06d}.png"
            target = physical_images / f"{split_name}_{export_index:06d}.png"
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
    observed_exclusions = [item["configured_source"] for item in exclusion_log]
    if sorted(observed_exclusions) != sorted(spec.excluded_sources):
        raise RuntimeError(
            "configured source exclusion mismatch: expected {}, observed {}".format(
                list(spec.excluded_sources), observed_exclusions
            )
        )


    manifest = {
        "status": "complete",
        "dataset": spec.name,
        "tfds_builder": spec.tfds_builder,
        "tfds_version": actual_version,
        "tfds_split_counts": split_counts,
        "prepared_tfds_split_counts": prepared_split_counts,
        "vpt_commit": VPT_COMMIT,
        "task_adaptation_commit": TASK_ADAPTATION_COMMIT,
        "split_expressions": expressions,
        "provenance_file": PROVENANCE_NAME,
        "protocol": protocol,
        "protocol_fingerprint": protocol_fingerprint(protocol),
        "exclusion_log": exclusion_log,
        "source_acquisition": source_acquisition or {
            "mode": "TFDS_PINNED_BUILDER_SOURCE"
        },
    }
    return _write_export(data_root, spec, exported, provenance, manifest)


def _write_export(
    data_root: Path,
    spec: TaskSpec,
    exported: dict[str, list[tuple[str, int]]],
    provenance: dict[str, list[dict[str, Any]]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Write lists, provenance and manifest, then require strict validation."""

    task_dir = data_root / spec.name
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
    manifest = dict(
        manifest,
        status="complete",
        counts={key: len(value) for key, value in exported.items()},
        created_utc=datetime.now(timezone.utc).isoformat(),
    )
    _atomic_text(task_dir / MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
    report = validate_dataset(data_root, spec.name)
    if report["status"] != "PASS":
        raise RuntimeError(
            f"post-export validation failed: {json.dumps(report['errors'], indent=2)}"
        )
    return {"dataset": spec.name, "status": "PREPARED", "validation": report}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _release_pixel_sha256(data: bytes, member: str, size: tuple[int, int]) -> str:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.mode != "RGB" or image.size != size:
            raise RuntimeError(
                f"{member}: expected RGB {size}, got {image.mode} {image.size}"
            )
        return hashlib.sha256(image.tobytes()).hexdigest()


def prepare_from_prepared_release(
    data_root: Path,
    spec: TaskSpec,
    archive: Path,
    release: dict[str, Any],
    split_counts: dict[str, int],
    tfds_version: str,
    *,
    force: bool,
) -> dict[str, Any]:
    """Import a registered, audited prepared VTAB release into the export layout.

    Images are copied byte-for-byte; identities are release members, never
    reconstructed TFDS-native filenames.
    """

    archive = archive.resolve()
    if archive.name != release["filename"] or not archive.is_file():
        raise RuntimeError(
            f"prepared release archive must be {release['filename']}: {archive}"
        )
    size = archive.stat().st_size
    if size != release["size_bytes"]:
        raise RuntimeError(
            f"prepared release size mismatch: expected {release['size_bytes']}, "
            f"observed {size}"
        )
    observed_sha256 = _sha256_file(archive)
    if observed_sha256 != release["sha256"]:
        raise RuntimeError(
            f"prepared release SHA-256 mismatch: expected {release['sha256']}, "
            f"observed {observed_sha256}"
        )
    if split_counts.get("test") != release["counts"]["test"]:
        raise RuntimeError(
            "prepared release test count pin disagrees with TFDS metadata: "
            f"{release['counts']['test']} vs {split_counts.get('test')}"
        )

    exported_splits = ("train800", "val200", "test")
    prefix = release["member_prefix"]
    image_size = tuple(release["image_size"])
    physical_images, relative_prefix = image_store(data_root, spec)
    lists: dict[str, str] = {}
    pixel_sha256: dict[str, str] = {}
    member_sha256: dict[str, str] = {}
    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            relative = member.name[len(prefix):]
            data = stream.extractfile(member).read()
            if relative.endswith(".txt") and "/" not in relative:
                lists[relative[:-4]] = data.decode("utf-8")
                continue
            parts = relative.split("/")
            if len(parts) != 3 or parts[0] != "images":
                raise RuntimeError(f"unexpected prepared release member: {member.name}")
            pixel_sha256[relative] = _release_pixel_sha256(data, member.name, image_size)
            member_sha256[relative] = hashlib.sha256(data).hexdigest()
            if parts[1] in exported_splits:
                target = physical_images / parts[1] / parts[2]
                if force or not target.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(target.name + ".partial")
                    temporary.write_bytes(data)
                    temporary.replace(target)

    rows: dict[str, list[tuple[str, int]]] = {}
    for split_name, expected_count in release["counts"].items():
        if split_name not in lists:
            raise RuntimeError(f"prepared release is missing {split_name}.txt")
        parsed = []
        for line_number, line in enumerate(lists[split_name].splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2:
                raise RuntimeError(f"{split_name}.txt:{line_number}: malformed row")
            path, label = fields[0], int(fields[1])
            if not 0 <= label < spec.num_classes:
                raise RuntimeError(
                    f"{split_name}.txt:{line_number}: label {label} outside "
                    f"[0, {spec.num_classes - 1}]"
                )
            if path not in pixel_sha256:
                raise RuntimeError(f"{split_name}.txt:{line_number}: missing image {path}")
            if split_name in exported_splits and not path.startswith(f"images/{split_name}/"):
                raise RuntimeError(f"{split_name}.txt:{line_number}: foreign split path {path}")
            parsed.append((path, label))
        if len(parsed) != expected_count:
            raise RuntimeError(
                f"{split_name}.txt: expected {expected_count} rows, found {len(parsed)}"
            )
        if len({path for path, _label in parsed}) != len(parsed):
            raise RuntimeError(f"{split_name}.txt: duplicate image paths")
        rows[split_name] = parsed

    labels = {label for entries in rows.values() for _path, label in entries}
    if labels != set(range(spec.num_classes)):
        raise RuntimeError(
            f"expected labels exactly 0..{spec.num_classes - 1}, observed {sorted(labels)}"
        )
    content = {
        split_name: [pixel_sha256[path] for path, _label in rows[split_name]]
        for split_name in exported_splits
    }
    for split_name, hashes in content.items():
        if len(set(hashes)) != len(hashes):
            raise RuntimeError(f"{split_name}: duplicate image content")
    if set(content["train800"]) & set(content["val200"]):
        raise RuntimeError("train800/val200 image-content overlap")
    if set(content["test"]) & (set(content["train800"]) | set(content["val200"])):
        raise RuntimeError("test/train-val image-content overlap")
    union = Counter(
        (pixel_sha256[path], label)
        for split_name in ("train800", "val200")
        for path, label in rows[split_name]
    )
    if Counter((pixel_sha256[path], label) for path, label in rows["train800val200"]) != union:
        raise RuntimeError(
            "release train800val200 is not exactly the train800/val200 content+label union"
        )

    exported: dict[str, list[tuple[str, int]]] = {}
    provenance: dict[str, list[dict[str, Any]]] = {}
    for split_name in exported_splits:
        entries = []
        source_entries = []
        for index, (path, label) in enumerate(rows[split_name]):
            relative = relative_prefix + path[len("images"):]
            entries.append((relative, label))
            source_entries.append(
                {
                    "path": relative,
                    "label": label,
                    "source_id": f"{release['source']}:{prefix}{path}",
                    "source_position": f"prepared_release:{split_name}:{index}",
                    "identity_kind": "prepared_release_member",
                    "native_key": None,
                    "native_value": None,
                    "release_member_sha256": member_sha256[path],
                }
            )
        exported[split_name] = entries
        provenance[split_name] = source_entries

    source_acquisition = {
        "mode": PREPARED_RELEASE_MODE,
        "equivalence_audit": release["equivalence_audit"],
        "target_tfds_builder": release["target_tfds_builder"],
        "source": release["source"],
        "url": release["url"],
        "filename": release["filename"],
        "sha256": observed_sha256,
        "size_bytes": size,
        "archive_path": str(archive),
        "member_prefix": prefix,
        "byte_identical_to_historical_archive": False,
        "native_filenames_available": False,
        "provenance_limitations": list(release["provenance_limitations"]),
        "import_notes": [
            "train800, val200 and test lists and image bytes are taken verbatim "
            "from the release",
            "the release train800val200 list uses a different order; it was "
            "verified to be exactly the train800/val200 content+label multiset "
            "and is exported as train800 followed by val200",
        ],
    }
    protocol = expected_protocol(spec, split_counts, source_acquisition)
    manifest = {
        "dataset": spec.name,
        "tfds_builder": spec.tfds_builder,
        "tfds_version": tfds_version,
        "tfds_split_counts": split_counts,
        "tfds_split_counts_source": (
            "TFDS builder metadata only; no TFDS examples were read"
        ),
        "vpt_commit": VPT_COMMIT,
        "task_adaptation_commit": TASK_ADAPTATION_COMMIT,
        "split_expressions": protocol["split_expressions"],
        "provenance_file": PROVENANCE_NAME,
        "protocol": protocol,
        "protocol_fingerprint": protocol_fingerprint(protocol),
        "exclusion_log": [],
        "source_acquisition": source_acquisition,
    }
    return _write_export(data_root, spec, exported, provenance, manifest)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(TASKS))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--verified-source-archive", type=Path)
    parser.add_argument("--prepared-release-archive", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--audit-structured-output", type=Path)
    parser.add_argument("--audit-examples", type=int, default=50)
    return parser


def main() -> int:
    args = _parser().parse_args()
    spec = get_task(args.dataset)
    if args.audit_structured_output is not None:
        result = audit_structured_semantics(
            args.data_root, args.source_root, spec,
            args.audit_structured_output, examples=args.audit_examples,
        )
        print(f"{result['status']} {spec.name}: {result['exact_matches']}/{result['examples_checked']}")
        return 0 if result["status"] == "PASS" else 1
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
            verified_source_archive=args.verified_source_archive,
            prepared_release_archive=args.prepared_release_archive,
        )
    except (RuntimeError, ValueError) as error:
        print(f"FAIL {spec.name}: {error}")
        return 1
    print(f"{result['status']} {spec.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
