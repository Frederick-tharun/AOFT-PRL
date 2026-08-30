"""Controlled VTAB split access and AOFT-compatible data loaders for Part 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from AOFTDatasets.VTABDataLoader import ImageFilelist
from scripts.part1_config import (
    DATA_ROOT,
    EVALUATION_BATCH_SIZE,
    IMAGE_SIZE,
    TEST_ACCESS_LOG,
    get_dataset,
)
from scripts.part1_utils import append_jsonl, utc_timestamp


SPLIT_FOR_STAGE = {
    "tune_train": "train800.txt",
    "tune_validation": "val200.txt",
    "final_train": "train800val200.txt",
    "final_evaluation": "test.txt",
}
EXPECTED_FIXED_COUNTS = {
    "train800.txt": 800,
    "val200.txt": 200,
    "train800val200.txt": 1000,
}


class TestAccessViolation(RuntimeError):
    """Raised when code attempts to open test data outside final evaluation."""


def _transform(training: bool, simple_aug: bool):
    operations = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=3)]
    if training and simple_aug:
        operations.append(transforms.RandomHorizontalFlip())
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    return transforms.Compose(operations)


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def split_path(dataset: str, stage: str, data_root: Path = DATA_ROOT) -> Path:
    if stage not in SPLIT_FOR_STAGE:
        raise ValueError("unknown controlled split stage {!r}".format(stage))
    return Path(data_root) / dataset / SPLIT_FOR_STAGE[stage]


def build_dataset(
    dataset: str,
    stage: str,
    *,
    data_root: Path = DATA_ROOT,
    final_config_hash: Optional[str] = None,
    final_method: Optional[str] = None,
    test_access_log: Path = TEST_ACCESS_LOG,
) -> ImageFilelist:
    spec = get_dataset(dataset)
    root = (Path(data_root) / dataset).resolve()
    file_list = split_path(dataset, stage, data_root).resolve()
    if not root.is_dir() or not file_list.is_file():
        raise FileNotFoundError("prepared VTAB split missing: {}".format(file_list))
    if stage == "final_evaluation":
        if not final_config_hash or not final_method:
            raise TestAccessViolation(
                "test data requires a method and frozen final configuration hash"
            )
        append_jsonl(
            test_access_log,
            {
                "dataset": dataset,
                "method": final_method,
                "final_configuration_hash": final_config_hash,
                "timestamp": utc_timestamp(),
                "reason": "FINAL_EVALUATION",
                "event": "dataset_open",
            },
        )
    elif file_list.name == "test.txt":
        raise TestAccessViolation("test data may only be opened for FINAL_EVALUATION")
    training = stage in ("tune_train", "final_train")
    image_list = ImageFilelist(
        root=str(root),
        flist=str(file_list),
        transform=_transform(training=training, simple_aug=spec.simple_aug),
    )
    expected = EXPECTED_FIXED_COUNTS.get(file_list.name)
    if expected is not None and len(image_list) != expected:
        raise RuntimeError(
            "{} has {} examples; expected {}".format(file_list, len(image_list), expected)
        )
    return image_list


def build_loader(
    dataset: str,
    stage: str,
    *,
    batch_size: Optional[int] = None,
    num_workers: int = 6,
    seed: int = 42,
    data_root: Path = DATA_ROOT,
    final_config_hash: Optional[str] = None,
    final_method: Optional[str] = None,
    test_access_log: Path = TEST_ACCESS_LOG,
) -> DataLoader:
    spec = get_dataset(dataset)
    image_list = build_dataset(
        dataset,
        stage,
        data_root=data_root,
        final_config_hash=final_config_hash,
        final_method=final_method,
        test_access_log=test_access_log,
    )
    training = stage in ("tune_train", "final_train")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        image_list,
        batch_size=batch_size or (spec.batch_size if training else EVALUATION_BATCH_SIZE),
        shuffle=training,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def build_tuning_loaders(
    dataset: str,
    *,
    batch_size: Optional[int] = None,
    num_workers: int = 6,
    seed: int = 42,
    data_root: Path = DATA_ROOT,
) -> Tuple[DataLoader, DataLoader]:
    return (
        build_loader(dataset, "tune_train", batch_size=batch_size, num_workers=num_workers, seed=seed, data_root=data_root),
        build_loader(dataset, "tune_validation", batch_size=EVALUATION_BATCH_SIZE, num_workers=num_workers, seed=seed, data_root=data_root),
    )


def loader_diagnostic(dataset: str, data_root: Path = DATA_ROOT) -> Dict[str, Any]:
    loader = build_loader(
        dataset, "tune_train", batch_size=4, num_workers=0, seed=42,
        data_root=data_root,
    )
    images, labels = next(iter(loader))
    expected = (4, 3, IMAGE_SIZE, IMAGE_SIZE)
    if tuple(images.shape) != expected:
        raise RuntimeError("unexpected AOFT batch shape {}".format(tuple(images.shape)))
    spec = get_dataset(dataset)
    if int(labels.min()) < 0 or int(labels.max()) >= spec.num_classes:
        raise RuntimeError("loader labels outside registered class domain")
    return {
        "dataset": dataset,
        "batch_shape": list(images.shape),
        "label_shape": list(labels.shape),
        "num_workers": 0,
        "status": "PASS",
    }
