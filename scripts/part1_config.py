"""Central configuration for the AOFT Part 1 VTAB reproduction.

This module contains metadata only.  It deliberately has no TensorFlow or
PyTorch imports so the same registry can be used by both validated runtimes.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
START_COMMIT = "9535247"
CHECKPOINT = REPO_ROOT / "checkpoints" / "imagenet21k" / "ViT-B_16.npz"
CHECKPOINT_SHA256 = "ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d"


def _env_path(name: str, default: str) -> Path:
    """Return a storage path, overridable through an environment variable.

    Defaults are the NHR@FAU locations used for the recorded runs.
    """
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default)


WORK_ROOT = _env_path("AOFT_WORK_ROOT", "/home/woody/rlvl/rlvl177v")
DATA_ROOT = _env_path("AOFT_DATA_ROOT", str(WORK_ROOT / "datasets" / "vtab"))
SOURCE_ROOT = _env_path("AOFT_SOURCE_ROOT", str(WORK_ROOT / "datasets" / "vtab_sources"))
CALTECH_PROOF_ROOT = _env_path(
    "AOFT_CALTECH_PROOF_ROOT", str(WORK_ROOT / "datasets" / "vtab_legacy_proof" / "caltech101")
)
LEGACY_ENV = _env_path("AOFT_LEGACY_ENV", str(WORK_ROOT / "envs" / "vtab-legacy"))
PYTORCH_ENV = REPO_ROOT / ".venv"
RESULTS_ROOT = REPO_ROOT / "results" / "part1"
OVERNIGHT_ROOT = RESULTS_ROOT / "overnight"
RUNS_ROOT = RESULTS_ROOT / "runs"
FIGURES_ROOT = RESULTS_ROOT / "figures"
FINAL_ROOT = RESULTS_ROOT / "final"
LOG_ROOT = REPO_ROOT / "logs" / "part1"
TEST_ACCESS_LOG = RESULTS_ROOT / "test_access_log.jsonl"
PYTHON_ALLOWLIST = RESULTS_ROOT / "python_file_allowlist.json"

PROXY_URL = "http://proxy.nhr.fau.de:80"
VERIFIED_SOURCE_FALLBACKS = {
    "eurosat": {
        "filename": "EuroSAT.zip",
        "url": (
            "https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
            "c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip?download=true"
        ),
        "sha256": "8ebea626349354c5328b142b96d0430e647051f26efc2dc974c843f25ecf70bd",
        "size_bytes": 94_280_567,
        "classification": "CHECKSUM_VERIFIED_IMMUTABLE_MIRROR",
        "original_failure": (
            "Pinned DFKI HTTP URL returned proxy HTTP 503; DFKI HTTPS timed out. "
            "The author-documented Zenodo v2 archive is not byte-identical."
        ),
    },
    "sun397": {
        "filename": "SUN397.tar.gz",
        "url": (
            "https://huggingface.co/datasets/Veiiaj3dad/"
            "CLIP-Prompt-learning-sun397/resolve/"
            "d459eb43d8525c240a1142d83938eee51a86e215/"
            "SUN397.tar.gz?download=true"
        ),
        "sha256": "f404130965a7ad77bed5ececc71e720ab50f3cc1e1bb257257610d38f3b928ec",
        "size_bytes": 39_077_296_924,
        "classification": "CHECKSUM_VERIFIED_IMMUTABLE_MIRROR",
        "original_failure": (
            "Official Princeton SUN397.tar.gz and Partitions.zip now redirect "
            "to official paths returning HTTP 404."
        ),
    },
    "dmlab": {
        "filename": "dmlab.tar.gz",
        "url": "https://storage.googleapis.com/dmlab-vtab/dmlab.tar.gz",
        "sha256": "638b18fa69a5d61bbc310cd0b87ac603a39f41de0fdb07b6e77de274a24480a4",
        "size_bytes": 3_017_022_789,
        "classification": "MANUAL_LOCAL_ARCHIVE_REQUIRED",
        "original_failure": (
            "The official storage.googleapis.com/dmlab-vtab/dmlab.tar.gz source "
            "is not reachable from this cluster. No substitute mirror is used; "
            "the exact archive must be placed manually."
        ),
        "manual_placement_only": True,
    },
}

PREPARED_RELEASE_MODE = "PREPARED_VTAB_RELEASE_WITH_PROVENANCE_LIMITATION"
# Used only when the historical archive above is absent; never byte-identical to it.
PREPARED_RELEASE_SOURCES = {
    "dmlab": {
        "classification": PREPARED_RELEASE_MODE,
        "equivalence_audit": "EQUIVALENT_WITH_PROVENANCE_LIMITATION",
        "target_tfds_builder": "dmlab:2.0.1",
        "source": "huggingface.co/datasets/anhth/vtab",
        "url": (
            "https://huggingface.co/datasets/anhth/vtab/resolve/main/"
            "vtab-1k-combined.tar.gz"
        ),
        "filename": "vtab-1k-combined.tar.gz",
        "relative_path": "dmlab_candidates/anhth/vtab-1k-combined.tar.gz",
        "sha256": "dca579dac0ac3d285ec8d898033795f2eb55fe83cbd8d0c10b074455a9d2aa1c",
        "size_bytes": 4_399_950_016,
        "member_prefix": "vtab-1k/dmlab/",
        "counts": {"train800": 800, "val200": 200, "train800val200": 1000, "test": 22_735},
        "image_size": [480, 360],
        "provenance_limitations": [
            "outer packaging differs from the historical dmlab.tar.gz; not byte-identical",
            "images are JPEG re-encodings exported by the release author",
            "native TFDS filenames are unavailable; images are renumbered by the release",
            "train800 and test were independently cross-checked against "
            "clip-benchmark/wds_vtab-dmlab (labels exact, pixel MAD < 1/255)",
            "val200 equivalence is supported indirectly (release generator matches "
            "7 independently prepared tasks) rather than independently established",
        ],
    },
}

PAPER_TABLE2_SOURCE = "https://arxiv.org/pdf/2507.13260"
PAPER_TABLE2_DATASET_ORDER = (
    "cifar", "caltech101", "dtd", "oxford_flowers102",
    "oxford_iiit_pet", "svhn", "sun397", "patch_camelyon",
    "eurosat", "resisc45", "diabetic_retinopathy", "clevr_count",
    "clevr_dist", "dmlab", "kitti", "dsprites_loc", "dsprites_ori",
    "smallnorb_azi", "smallnorb_ele",
)
PAPER_TABLE2_VALUES = {
    "adapter": dict(zip(PAPER_TABLE2_DATASET_ORDER, (
        69.2, 90.1, 68.0, 98.8, 89.9, 82.8, 54.3,
        84.0, 94.9, 81.9, 75.5,
        80.9, 65.3, 48.6, 78.3, 74.8, 48.5, 29.9, 41.6,
    ))),
    "adapter_aoft_star": dict(zip(PAPER_TABLE2_DATASET_ORDER, (
        74.6, 93.9, 71.4, 99.4, 90.1, 78.0, 57.1,
        82.0, 94.0, 84.1, 75.6,
        78.8, 62.5, 48.5, 79.6, 84.6, 54.3, 24.1, 42.7,
    ))),
    "lora": dict(zip(PAPER_TABLE2_DATASET_ORDER, (
        67.1, 91.4, 69.4, 98.8, 90.4, 85.3, 54.0,
        84.9, 95.3, 84.4, 73.6,
        82.9, 69.2, 49.8, 78.5, 75.7, 47.1, 31.0, 44.0,
    ))),
    "lora_aoft": dict(zip(PAPER_TABLE2_DATASET_ORDER, (
        73.6, 92.6, 71.1, 99.3, 91.3, 85.3, 56.9,
        84.7, 94.8, 83.7, 75.6,
        76.7, 63.2, 48.7, 81.0, 82.2, 53.1, 26.9, 45.1,
    ))),
}
PAPER_TABLE2_PRINTED_MEAN_TOTAL = {
    "adapter": 71.4,
    "adapter_aoft_star": 72.7,
    "lora": 72.3,
    "lora_aoft": 72.9,
}
PAPER_TABLE2_RECALCULATED_MEAN_TOTAL = {
    method: round(sum(values.values()) / len(values), 1)
    for method, values in PAPER_TABLE2_VALUES.items()
}
PAPER_TABLE2_NOTE = (
    "The paper prints 72.7 for Adapter+AOFT*, while the 19 printed "
    "per-dataset cells independently average to 72.4. Per-dataset comparison "
    "uses the printed cells and reports this paper-internal discrepancy."
)

PRIMARY_METHODS = ("lora", "lora_aoft", "adapter", "adapter_aoft_star")
EXPECTED_PEFT_PARAMETERS = {
    "lora": 294_912,
    "lora_aoft": 36_864,
    "adapter": 156_768,
    "adapter_aoft_star": 18_528,
}

IMAGE_SIZE = 224
RANK = 8
ALPHA = 8.0
DEFAULT_EPOCHS = 100
DEFAULT_WARMUP_EPOCHS = 10
WARMUP_LEARNING_RATE = 1e-7
MINIMUM_LEARNING_RATE = 1e-8
EVALUATION_BATCH_SIZE = 64
DEFAULT_SEEDS = (42,)
FINAL_TRAIN_MAX_ACCURACY_DROP_POINTS = 30.0
FINAL_TRAIN_MAX_LOSS_INCREASE_FACTOR = 3.0
FINAL_TRAIN_MIN_COLLAPSE_LOSS = 1.0
HISTORICAL_LEARNING_RATES = (0.2, 0.1, 0.05, 0.01, 0.005, 0.001, 0.0001)
HISTORICAL_WEIGHT_DECAYS = (0.05, 0.01, 0.005, 0.001, 0.0)
HISTORICAL_DROP_PATHS = (0.0, 0.1, 0.3, 0.5, 0.7)
HISTORICAL_BATCH_SIZES = (256, 128, 32)
AUTHOR_DROP_PATHS = (0.1, 0.2, 0.3, 0.5)
AUTHOR_BATCH_SIZES = (16, 32)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    category: str
    num_classes: int
    tfds_builder: str
    batch: str
    manual: bool
    simple_aug: bool
    batch_size: int
    learning_rate: float
    weight_decay: float
    drop_path: float

@dataclass(frozen=True)
class TrainingRunConfig:
    dataset: str
    method: str
    stage: str
    output_dir: str
    epochs: int = DEFAULT_EPOCHS
    warmup_epochs: int = DEFAULT_WARMUP_EPOCHS
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    drop_path: float = 0.0
    batch_size: int = 32
    seed: int = 42
    num_workers: int = 6

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TrainingRunConfig":
        run = cls(**{
            field: value[field]
            for field in cls.__dataclass_fields__
            if field in value
        })
        run.validate()
        return run

    def validate(self) -> None:
        get_dataset(self.dataset)
        if self.method not in PRIMARY_METHODS:
            raise ValueError("non-primary Part 1 method {!r}".format(self.method))
        valid_stages = ("tune", "final_train", "pilot_tune", "pilot_final_train")
        if self.stage not in valid_stages:
            raise ValueError("invalid training stage {!r}".format(self.stage))
        if self.epochs <= 0 or not 0 <= self.warmup_epochs <= self.epochs:
            raise ValueError("invalid epoch/warmup configuration")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer configuration")
        if not 0.0 <= self.drop_path < 1.0:
            raise ValueError("drop_path must be in [0, 1)")
        allowed_batches = set(HISTORICAL_BATCH_SIZES + AUTHOR_BATCH_SIZES)
        if self.batch_size not in allowed_batches and not self.stage.startswith("pilot"):
            raise ValueError("batch size is neither historical-grid nor author-default")
        if self.batch_size <= 0 or self.num_workers < 0:
            raise ValueError("invalid loader configuration")

    def scientific_mapping(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset, "method": self.method,
            "epochs": self.epochs, "warmup_epochs": self.warmup_epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay, "drop_path": self.drop_path,
            "batch_size": self.batch_size, "seed": self.seed,
            "rank": RANK, "alpha": ALPHA, "image_size": IMAGE_SIZE,
            "warmup_learning_rate": WARMUP_LEARNING_RATE,
            "minimum_learning_rate": MINIMUM_LEARNING_RATE,
            "optimizer": "AdamW",
            "scheduler": "cosine_with_linear_warmup",
            "regularization_field": "drop_path (original AOFT VTABConfig naming)",
            "checkpoint_sha256": CHECKPOINT_SHA256,
        }



def _dataset(
    name: str,
    category: str,
    num_classes: int,
    tfds_builder: str,
    batch: str,
    manual: bool,
    simple_aug: bool,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    drop_path: float,
) -> DatasetConfig:
    return DatasetConfig(
        name, category, num_classes, tfds_builder, batch, manual,
        simple_aug, batch_size, learning_rate, weight_decay, drop_path,
    )


# Defaults reproduce the project author's per-dataset VTABConfig starting
# points.  They are not claimed to be validation-selected reproduction values.
DATASETS: Dict[str, DatasetConfig] = {
    item.name: item for item in (
        _dataset("caltech101", "natural", 102, "caltech101:3.0.1", "complete", False, False, 32, 0.003, 0.00005, 0.3),
        _dataset("cifar", "natural", 100, "cifar100:3.0.2", "complete", False, False, 32, 0.01, 0.5, 0.5),
        _dataset("dtd", "natural", 47, "dtd:3.0.1", "complete", False, True, 32, 0.003, 0.0005, 0.2),
        _dataset("oxford_flowers102", "natural", 102, "oxford_flowers102:2.1.1", "complete", False, False, 32, 0.005, 0.05, 0.3),
        _dataset("oxford_iiit_pet", "natural", 37, "oxford_iiit_pet:3.2.0", "complete", False, True, 32, 0.001, 0.00005, 0.3),
        _dataset("svhn", "natural", 10, "svhn_cropped:3.0.0", "complete", False, False, 32, 0.005, 0.00005, 0.3),
        _dataset("sun397", "natural", 397, "sun397/tfds:4.0.0", "batch4", False, False, 32, 0.005, 0.00005, 0.3),
        _dataset("patch_camelyon", "specialized", 2, "patch_camelyon:2.0.0", "batch2", False, True, 32, 0.0001, 0.0005, 0.3),
        _dataset("eurosat", "specialized", 10, "eurosat/rgb:2.0.0", "batch2", False, True, 32, 0.0003, 0.005, 0.1),
        _dataset("resisc45", "specialized", 45, "resisc45:3.0.0", "manual", True, False, 32, 0.002, 0.005, 0.2),
        _dataset("diabetic_retinopathy", "specialized", 5, "diabetic_retinopathy_detection/btgraham-300:3.0.0", "manual", True, True, 16, 0.0003, 0.0005, 0.1),
        _dataset("clevr_count", "structured", 8, "clevr:3.1.0", "batch3", False, True, 16, 0.001, 0.0005, 0.5),
        _dataset("clevr_dist", "structured", 6, "clevr:3.1.0", "batch3", False, True, 32, 0.005, 0.0005, 0.2),
        _dataset("dmlab", "structured", 6, "dmlab:2.0.1", "batch2", False, True, 32, 0.003, 0.00005, 0.2),
        _dataset("kitti", "structured", 4, "kitti:3.2.0", "batch3", False, True, 32, 0.01, 0.0005, 0.2),
        _dataset("dsprites_loc", "structured", 16, "dsprites:2.0.0", "batch3", False, False, 16, 0.005, 0.0005, 0.1),
        _dataset("dsprites_ori", "structured", 16, "dsprites:2.0.0", "batch3", False, False, 16, 0.003, 0.0005, 0.1),
        _dataset("smallnorb_azi", "structured", 18, "smallnorb:2.0.0", "batch3", False, False, 32, 0.0003, 0.5, 0.5),
        _dataset("smallnorb_ele", "structured", 9, "smallnorb:2.0.0", "batch3", False, True, 32, 0.005, 0.0005, 0.2),
    )
}

DATA_BATCHES: Dict[str, Tuple[str, ...]] = {
    "batch2": ("eurosat", "patch_camelyon", "dmlab"),
    "batch3": (
        "clevr_count", "clevr_dist", "dsprites_loc", "dsprites_ori",
        "smallnorb_azi", "smallnorb_ele", "kitti",
    ),
    "batch4": ("sun397",),
    "manual": ("resisc45", "diabetic_retinopathy"),
}
PILOT_DATASETS = ("dtd", "eurosat", "clevr_count")
AUTOMATIC_DATASETS = tuple(
    name for name, spec in DATASETS.items() if not spec.manual
)


def _neighboring_historical(value: float, choices: Tuple[float, ...]) -> float:
    ordered = sorted(choices)
    if value in ordered:
        index = ordered.index(value)
        return ordered[index - 1] if index else ordered[1]
    return min(ordered, key=lambda item: (abs(item - value), item))


def tuning_candidate(dataset: str, candidate_index: int) -> Dict[str, Any]:
    spec = get_dataset(dataset)
    if candidate_index == 0:
        return {
            "index": 0,
            "label": "author_start",
            "learning_rate": spec.learning_rate,
            "weight_decay": spec.weight_decay,
            "drop_path": spec.drop_path,
            "batch_size": spec.batch_size,
            "rationale": "Exact original AOFT per-dataset VTABConfig starting point.",
        }
    if candidate_index == 1:
        return {
            "index": 1,
            "label": "neighboring_historical_grid",
            "learning_rate": _neighboring_historical(
                spec.learning_rate, HISTORICAL_LEARNING_RATES
            ),
            "weight_decay": _neighboring_historical(
                spec.weight_decay, HISTORICAL_WEIGHT_DECAYS
            ),
            "drop_path": spec.drop_path,
            "batch_size": spec.batch_size,
            "rationale": (
                "Resource-bounded validation-only comparison using neighboring "
                "paper-grid LR/WD; drop_path and author batch remain fixed."
            ),
        }
    raise ValueError("tuning candidate index must be 0 or 1")


def get_dataset(name: str) -> DatasetConfig:
    try:
        return DATASETS[name]
    except KeyError as error:
        raise ValueError("unknown Part 1 dataset {!r}".format(name)) from error


def validate_registry() -> None:
    if len(DATASETS) != 19:
        raise AssertionError("Part 1 registry must contain exactly 19 VTAB tasks")
    if set(PRIMARY_METHODS) != set(EXPECTED_PEFT_PARAMETERS):
        raise AssertionError("primary method parameter registry mismatch")
    categories = {item.category for item in DATASETS.values()}
    if categories != {"natural", "specialized", "structured"}:
        raise AssertionError("unexpected VTAB category registry")


validate_registry()
