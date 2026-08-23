"""Pinned VTAB-1k task metadata shared by preparation and validation tools.

Dataset versions and task definitions follow KMnP/vpt at commit
4410440ec1b489f24f66b9fad3d9b10ff3443567. The implementation it vendors is
derived from google-research/task_adaptation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterator, Mapping


VPT_COMMIT = "4410440ec1b489f24f66b9fad3d9b10ff3443567"
PREPARATION_SCHEMA_VERSION = 2
TASK_ADAPTATION_COMMIT = "d7630d3c43ba052b5a35546b312d9454a9f2c96b"
SPLIT_FILES = (
    "train800.txt",
    "val200.txt",
    "train800val200.txt",
    "test.txt",
)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    tfds_builder: str
    num_classes: int
    split_scheme: str
    label_kind: str = "label"
    source_key: str | None = None
    train_percent: int | None = None
    validation_percent: int | None = None
    test_source: str = "test"
    image_preprocessing: str = "rgb_uint8_v1"
    excluded_sources: tuple[str, ...] = ()
    manual: bool = False
    notes: str = ""

    @property
    def shared_source_key(self) -> str:
        return self.source_key or self.name


TASKS = {
    spec.name: spec
    for spec in (
        TaskSpec("caltech101", "caltech101:3.0.1", 102, "train_percent", train_percent=90),
        TaskSpec("cifar", "cifar100:3.0.2", 100, "train_percent", train_percent=90),
        TaskSpec("dtd", "dtd:3.0.1", 47, "standard"),
        TaskSpec("oxford_flowers102", "oxford_flowers102:2.1.1", 102, "standard"),
        TaskSpec("oxford_iiit_pet", "oxford_iiit_pet:3.2.0", 37, "train_percent", train_percent=80),
        TaskSpec("svhn", "svhn_cropped:3.0.0", 10, "train_percent", train_percent=90),
        TaskSpec("sun397", "sun397/tfds:4.0.0", 397, "standard",
                 excluded_sources=("t/track/outdoor/sun_aophkoiosslinihb.jpg",),
                 notes="VPT documents OpenCV handling for an undecodable upstream SUN image."),
        TaskSpec("patch_camelyon", "patch_camelyon:2.0.0", 2, "standard"),
        TaskSpec("eurosat", "eurosat/rgb:2.0.0", 10, "single_split",
                 train_percent=60, validation_percent=20),
        TaskSpec("resisc45", "resisc45:3.0.0", 45, "single_split",
                 train_percent=60, validation_percent=20, manual=True,
                 notes="TFDS requires manually acquired NWPU-RESISC45 source files."),
        TaskSpec("diabetic_retinopathy",
                 "diabetic_retinopathy_detection/btgraham-300:3.0.0", 5,
                 "standard", manual=True,
                 notes="TFDS requires manually acquired Kaggle source files."),
        TaskSpec("clevr_count", "clevr:3.1.0", 8, "train_percent",
                 "clevr_count", source_key="clevr", train_percent=90,
                 test_source="validation"),
        TaskSpec("clevr_dist", "clevr:3.1.0", 6, "train_percent",
                 "clevr_dist", source_key="clevr", train_percent=90,
                 test_source="validation"),
        TaskSpec("dmlab", "dmlab:2.0.1", 6, "standard"),
        TaskSpec("kitti", "kitti:3.2.0", 4, "standard",
                 "kitti_closest_vehicle_distance",
                 notes="Uses VPT's corrected KITTI 3.2.0 pin and four distance bins."),
        TaskSpec("dsprites_loc", "dsprites:2.0.0", 16, "single_split",
                 "dsprites_location", source_key="dsprites", train_percent=80,
                 validation_percent=10,
                 image_preprocessing="vpt_dsprites_binary_rgb_255_v1"),
        TaskSpec("dsprites_ori", "dsprites:2.0.0", 16, "single_split",
                 "dsprites_orientation", source_key="dsprites", train_percent=80,
                 validation_percent=10,
                 image_preprocessing="vpt_dsprites_binary_rgb_255_v1"),
        TaskSpec("smallnorb_azi", "smallnorb:2.0.0", 18, "smallnorb",
                 "smallnorb_azimuth", source_key="smallnorb"),
        TaskSpec("smallnorb_ele", "smallnorb:2.0.0", 9, "smallnorb",
                 "smallnorb_elevation", source_key="smallnorb"),
    )
}


def get_task(name: str) -> TaskSpec:
    try:
        return TASKS[name]
    except KeyError as error:
        raise ValueError(
            f"unknown VTAB task {name!r}; choose one of: {', '.join(TASKS)}"
        ) from error


def split_expressions(spec: TaskSpec, split_counts: Mapping[str, int]) -> dict[str, str]:
    """Return the exact VPT TFDS expressions for four exported splits."""

    if spec.split_scheme == "standard":
        return {
            "train800": "train[:800]",
            "val200": "validation[:200]",
            "train800val200": "train[:800]+validation[:200]",
            "test": spec.test_source,
        }
    if spec.split_scheme == "train_percent":
        boundary = spec.train_percent * split_counts["train"] // 100
        validation = f"train[{boundary}:{boundary + 200}]"
        return {
            "train800": "train[:800]",
            "val200": validation,
            "train800val200": f"train[:800]+{validation}",
            "test": spec.test_source,
        }
    if spec.split_scheme == "single_split":
        total = split_counts["train"]
        train_boundary = spec.train_percent * total // 100
        val_count = spec.validation_percent * total // 100
        validation = f"train[{train_boundary}:{train_boundary + 200}]"
        return {
            "train800": "train[:800]",
            "val200": validation,
            "train800val200": f"train[:800]+{validation}",
            "test": f"train[{train_boundary + val_count}:]",
        }
    if spec.split_scheme == "smallnorb":
        return {
            "train800": "train[:800]",
            "val200": "test[:200]",
            "train800val200": "train[:800]+test[:200]",
            "test": "test[50%:]",
        }
    raise ValueError(f"unsupported split scheme: {spec.split_scheme}")


def image_store(data_root: Path, spec: TaskSpec) -> tuple[Path, str]:
    """Return physical image directory and task-relative path prefix."""

    shared_count = sum(
        item.shared_source_key == spec.shared_source_key for item in TASKS.values()
    )
    if shared_count > 1:
        physical = data_root / "_shared" / spec.shared_source_key / "images"
        relative = f"../_shared/{spec.shared_source_key}/images"
    else:
        physical = data_root / spec.name / "images"
        relative = "images"
    return physical, relative


def protocol_record(
    spec: TaskSpec, split_counts: Mapping[str, int]
) -> dict[str, object]:
    """Return the complete, stable protocol description for an export."""

    return {
        "preparation_schema_version": PREPARATION_SCHEMA_VERSION,
        "task": spec.name,
        "tfds_builder": spec.tfds_builder,
        "vpt_commit": VPT_COMMIT,
        "task_adaptation_commit": TASK_ADAPTATION_COMMIT,
        "split_scheme": spec.split_scheme,
        "split_expressions": split_expressions(spec, split_counts),
        "label_transformation": spec.label_kind,
        "image_preprocessing": spec.image_preprocessing,
        "source_identity": (
            "native_unique_id_or_label_scoped_filename_else_base_position_v2"
        ),
        "excluded_sources": list(spec.excluded_sources),
        "num_classes": spec.num_classes,
    }


def protocol_fingerprint(protocol: Mapping[str, object]) -> str:
    """Hash a canonical JSON encoding of the preparation protocol."""

    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_SPLIT_TERM = re.compile(
    r"^(?P<base>[A-Za-z0-9_]+)(?:\[(?P<start>[^:]*):(?P<stop>[^\]]*)\])?$"
)


def _resolve_bound(value: str, total: int, *, default: int) -> int:
    if not value:
        return default
    if value.endswith("%"):
        return int(value[:-1]) * total // 100
    return int(value)


def source_positions(
    expression: str, split_counts: Mapping[str, int]
) -> Iterator[tuple[str, int]]:
    """Yield stable ``(base split, absolute index)`` identities for TFDS syntax."""

    for raw_term in expression.split("+"):
        match = _SPLIT_TERM.fullmatch(raw_term)
        if match is None:
            raise ValueError(f"unsupported TFDS split expression term: {raw_term!r}")
        base = match.group("base")
        if base not in split_counts:
            raise ValueError(f"unknown base split {base!r} in {expression!r}")
        total = split_counts[base]
        start = _resolve_bound(match.group("start") or "", total, default=0)
        stop = _resolve_bound(match.group("stop") or "", total, default=total)
        if not 0 <= start <= stop <= total:
            raise ValueError(
                f"invalid bounds [{start}:{stop}] for {base!r} of size {total}"
            )
        for index in range(start, stop):
            yield base, index
