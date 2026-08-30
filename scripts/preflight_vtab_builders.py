#!/usr/bin/env python3
"""Construct exact VPT-era TFDS builders without downloading dataset data."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
from pathlib import Path

import tensorflow as tf
import tensorflow_datasets as tfds


BUILDERS = (
    ("caltech101:3.0.1", ("image", "label")),
    ("cifar100:3.0.2", ("image", "label")),
    ("dtd:3.0.1", ("image", "label")),
    ("oxford_flowers102:2.1.1", ("image", "label")),
    ("oxford_iiit_pet:3.2.0", ("image", "label")),
    ("svhn_cropped:3.0.0", ("image", "label")),
    ("sun397/tfds:4.0.0", ("image", "label")),
    ("patch_camelyon:2.0.0", ("image", "label")),
    ("eurosat/rgb:2.0.0", ("image", "label")),
    ("clevr:3.1.0", ("image", "objects.size", "objects.pixel_coords")),
    ("dmlab:2.0.1", ("image", "label")),
    ("kitti:3.2.0", ("image", "objects.type", "objects.location")),
    ("dsprites:2.0.0", ("image", "label_x_position", "label_orientation")),
    ("smallnorb:2.0.0", ("image", "label_azimuth", "label_elevation")),
)

BUILDER_DEPENDENCIES = {
    "oxford_flowers102:2.1.1": ("scipy.io",),
    "sun397/tfds:4.0.0": ("cv2",),
}


def _feature_exists(features, dotted_path: str) -> bool:
    current = features
    for component in dotted_path.split("."):
        try:
            current = current[component]
        except (KeyError, TypeError):
            return False
    return True


def preflight(data_dir: Path) -> dict:
    rows = []
    for requested, required_features in BUILDERS:
        required_dependencies = BUILDER_DEPENDENCIES.get(requested, ())
        row = {
            "requested": requested,
            "instantiated": False,
            "resolved_version": None,
            "required_features": list(required_features),
            "feature_availability": {},
            "required_dependencies": list(required_dependencies),
            "dependency_availability": {},
            "status": "BLOCKED",
            "reason": None,
        }
        try:
            for dependency in required_dependencies:
                try:
                    importlib.import_module(dependency)
                except ImportError:
                    row["dependency_availability"][dependency] = False
                else:
                    row["dependency_availability"][dependency] = True
            builder = tfds.builder(requested, data_dir=str(data_dir))
            row["instantiated"] = True
            row["resolved_version"] = str(builder.info.version)
            row["feature_availability"] = {
                feature: _feature_exists(builder.info.features, feature)
                for feature in required_features
            }
            requested_version = requested.rsplit(":", 1)[1]
            if row["resolved_version"] != requested_version:
                row["reason"] = (
                    "exact-version mismatch: requested {} but resolved {}".format(
                        requested_version, row["resolved_version"]
                    )
                )
            elif not all(row["feature_availability"].values()):
                missing = [
                    name
                    for name, available in row["feature_availability"].items()
                    if not available
                ]
                row["reason"] = "missing required features: {}".format(", ".join(missing))
            elif not all(row["dependency_availability"].values()):
                missing = [
                    name
                    for name, available in row["dependency_availability"].items()
                    if not available
                ]
                row["reason"] = "missing required dependencies: {}".format(
                    ", ".join(missing)
                )
            else:
                row["status"] = "PASS"
        except Exception as error:
            row["reason"] = "{}: {}".format(type(error).__name__, error)
        rows.append(row)
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "tensorflow_datasets": tfds.__version__,
        "data_dir": str(data_dir),
        "download_and_prepare_called": False,
        "overall_status": (
            "PASS" if all(row["status"] == "PASS" for row in rows) else "BLOCKED"
        ),
        "builders": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    tfds.disable_progress_bar()
    result = preflight(args.source_root)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if result["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
