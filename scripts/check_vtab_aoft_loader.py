#!/usr/bin/env python3
"""Check AOFT's unmodified ImageFilelist against one prepared VTAB task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from AOFTDatasets.VTABDataLoader import ImageFilelist
from scripts.vtab_tasks import SPLIT_FILES, get_task


def check_loader(data_root: Path, dataset: str) -> dict:
    spec = get_task(dataset)
    task_root = (data_root / dataset).resolve()
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
            ),
        ]
    )
    expected_counts = {
        "train800.txt": 800,
        "val200.txt": 200,
        "train800val200.txt": 1000,
    }
    splits = {}
    for filename in SPLIT_FILES:
        image_list = ImageFilelist(
            root=str(task_root),
            flist=str(task_root / filename),
            transform=transform,
        )
        if filename in expected_counts and len(image_list) != expected_counts[filename]:
            raise RuntimeError(
                "{}: expected {} entries, found {}".format(
                    filename, expected_counts[filename], len(image_list)
                )
            )
        image, label = image_list[0]
        if tuple(image.shape) != (3, 224, 224):
            raise RuntimeError(
                "{}: representative shape is {}".format(filename, tuple(image.shape))
            )
        if type(label) is not int:
            raise RuntimeError(
                "{}: label is {}, not a Python int".format(filename, type(label))
            )
        if not 0 <= label < spec.num_classes:
            raise RuntimeError(
                "{}: label {} outside [0, {}]".format(
                    filename, label, spec.num_classes - 1
                )
            )
        loader = DataLoader(
            image_list,
            batch_size=4,
            shuffle=False,
            num_workers=0,
        )
        images, labels = next(iter(loader))
        if tuple(images.shape) != (4, 3, 224, 224):
            raise RuntimeError(
                "{}: batch shape is {}".format(filename, tuple(images.shape))
            )
        if tuple(labels.shape) != (4,):
            raise RuntimeError(
                "{}: label batch shape is {}".format(filename, tuple(labels.shape))
            )
        if labels.dtype != torch.int64:
            raise RuntimeError(
                "{}: label dtype is {}".format(filename, labels.dtype)
            )
        if int(labels.min()) < 0 or int(labels.max()) >= spec.num_classes:
            raise RuntimeError("{}: batch labels outside class range".format(filename))
        splits[filename[:-4]] = {
            "count": len(image_list),
            "representative_shape": list(image.shape),
            "representative_label_type": type(label).__name__,
            "batch_shape": list(images.shape),
            "label_batch_shape": list(labels.shape),
            "device": images.device.type,
        }
    return {
        "status": "PASS",
        "dataset": dataset,
        "loader_class": "AOFTDatasets.VTABDataLoader.ImageFilelist",
        "transform": "AOFT resize-224/to-tensor/normalize-0.5",
        "batch_size": 4,
        "num_workers": 0,
        "splits": splits,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    print(json.dumps(check_loader(args.data_root, args.dataset), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
