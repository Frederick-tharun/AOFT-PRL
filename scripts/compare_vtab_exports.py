#!/usr/bin/env python3
"""Compare an existing modern CIFAR export with a provenance-aware legacy export."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tensorflow_datasets as tfds
from PIL import Image

try:
    from .prepare_vtab_data import _native_identity
    from .vtab_tasks import get_task
except ImportError:
    from prepare_vtab_data import _native_identity
    from vtab_tasks import get_task


SPLITS = ("train800", "val200", "train800val200", "test")


def _read_list(task_dir: Path, split: str) -> list[tuple[str, int]]:
    entries = []
    for line in (task_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines():
        path, label = line.split()
        entries.append((path, int(label)))
    return entries


def _pixel_hash(path: Path) -> str:
    with Image.open(path) as image:
        pixels = image.convert("RGB").tobytes()
    return hashlib.sha256(pixels).hexdigest()


def _modern_source_ids(source_root: Path, manifest: dict) -> dict[str, list[str]]:
    spec = get_task("cifar")
    builder = tfds.builder(spec.tfds_builder, data_dir=str(source_root / "tfds"))
    expressions = manifest["split_expressions"]
    output = {}
    for split in ("train800", "val200", "test"):
        identities = []
        dataset = builder.as_dataset(split=expressions[split], shuffle_files=False)
        for example in tfds.as_numpy(dataset):
            native = _native_identity(example)
            if native is None:
                raise RuntimeError("modern CIFAR record lacks its required native id")
            key, value = native
            identities.append(f"{spec.shared_source_key}:{key}:{value}")
        output[split] = identities
    output["train800val200"] = output["train800"] + output["val200"]
    return output


def _first_mismatch(left: list, right: list):
    for index, (left_value, right_value) in enumerate(zip(left, right)):
        if left_value != right_value:
            return {
                "index": index,
                "modern": left_value,
                "legacy": right_value,
            }
    if len(left) != len(right):
        return {"index": min(len(left), len(right)), "modern": None, "legacy": None}
    return None


def compare(
    modern_root: Path,
    legacy_root: Path,
    modern_source_root: Path,
) -> dict:
    modern_dir = modern_root / "cifar"
    legacy_dir = legacy_root / "cifar"
    modern_manifest = json.loads(
        (modern_dir / "preparation_manifest.json").read_text(encoding="utf-8")
    )
    legacy_manifest = json.loads(
        (legacy_dir / "preparation_manifest.json").read_text(encoding="utf-8")
    )
    legacy_provenance = json.loads(
        (legacy_dir / "source_provenance.json").read_text(encoding="utf-8")
    )["splits"]
    modern_source_ids = _modern_source_ids(modern_source_root, modern_manifest)

    split_reports = {}
    for split in SPLITS:
        modern_entries = _read_list(modern_dir, split)
        legacy_entries = _read_list(legacy_dir, split)
        modern_labels = [label for _path, label in modern_entries]
        legacy_labels = [label for _path, label in legacy_entries]
        legacy_source_ids = [
            record["source_id"] for record in legacy_provenance[split]
        ]
        modern_hashes = [
            _pixel_hash(modern_dir / relative) for relative, _label in modern_entries
        ]
        legacy_hashes = [
            _pixel_hash(legacy_dir / relative) for relative, _label in legacy_entries
        ]
        report = {
            "modern_count": len(modern_entries),
            "legacy_count": len(legacy_entries),
            "counts_identical": len(modern_entries) == len(legacy_entries),
            "labels_identical": modern_labels == legacy_labels,
            "source_ids_identical": modern_source_ids[split] == legacy_source_ids,
            "pixel_hashes_identical": modern_hashes == legacy_hashes,
            "first_label_mismatch": _first_mismatch(modern_labels, legacy_labels),
            "first_source_id_mismatch": _first_mismatch(
                modern_source_ids[split], legacy_source_ids
            ),
            "first_pixel_hash_mismatch": _first_mismatch(
                modern_hashes, legacy_hashes
            ),
        }
        split_reports[split] = report

    split_expressions_identical = (
        modern_manifest["split_expressions"] == legacy_manifest["split_expressions"]
    )
    all_fields_identical = split_expressions_identical and all(
        row["counts_identical"]
        and row["labels_identical"]
        and row["source_ids_identical"]
        and row["pixel_hashes_identical"]
        for row in split_reports.values()
    )
    return {
        "task": "cifar",
        "modern_root": str(modern_root),
        "legacy_root": str(legacy_root),
        "modern_builder": modern_manifest["tfds_builder"],
        "legacy_builder": legacy_manifest["tfds_builder"],
        "modern_split_expressions": modern_manifest["split_expressions"],
        "legacy_split_expressions": legacy_manifest["split_expressions"],
        "split_expressions_identical": split_expressions_identical,
        "splits": split_reports,
        "identical": all_fields_identical,
        "scope_note": (
            "A CIFAR result does not establish invariance for any other VTAB task."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modern-root", required=True, type=Path)
    parser.add_argument("--legacy-root", required=True, type=Path)
    parser.add_argument("--modern-source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.modern_root, args.legacy_root, args.modern_source_root)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
