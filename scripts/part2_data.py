"""Deterministic nested subsets and guarded loaders for AOFT Part 2."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from AOFTDatasets.VTABDataLoader import ImageFilelist
from scripts.part1_config import DATA_ROOT, EVALUATION_BATCH_SIZE, get_dataset
from scripts.part1_data import _seed_worker, _transform
from scripts.part1_utils import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    canonical_json,
    sha256_file,
    utc_timestamp,
)
from scripts.part2_config import (
    BUDGETS,
    PART2_DATASETS,
    RESULTS_ROOT,
    SUBSET_MANIFEST_PATH,
    SUBSET_SEED,
    SUBSETS_ROOT,
    subset_path,
)


Record = Dict[str, Any]


def _read_two_column_split(path: Path) -> List[Record]:
    rows: List[Record] = []
    for source_index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        fields = line.split()
        if len(fields) != 2:
            raise RuntimeError(f"invalid canonical split line in {path}: {line!r}")
        rows.append({
            "path": fields[0],
            "label": int(fields[1]),
            "source_index": source_index,
        })
    return rows


def _provenance_by_path(dataset: str, data_root: Path) -> Dict[str, Mapping[str, Any]]:
    path = data_root / dataset / "source_provenance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: Dict[str, Mapping[str, Any]] = {}
    for records in payload.get("splits", {}).values():
        for row in records:
            previous = result.setdefault(row["path"], row)
            if previous.get("source_id") != row.get("source_id"):
                raise RuntimeError(f"conflicting source provenance for {dataset}/{row['path']}")
    return result


def source_pool(dataset: str, data_root: Path = DATA_ROOT) -> List[Record]:
    if dataset not in PART2_DATASETS:
        raise ValueError(f"dataset is outside Part 2: {dataset}")
    split = data_root / dataset / "train800val200.txt"
    rows = _read_two_column_split(split)
    if len(rows) != 1000:
        raise RuntimeError(f"{dataset} source pool has {len(rows)} rows, expected 1000")
    provenance = _provenance_by_path(dataset, data_root)
    for row in rows:
        evidence = provenance.get(row["path"])
        if evidence is None:
            raise RuntimeError(f"missing source provenance for {dataset}/{row['path']}")
        if int(evidence["label"]) != row["label"]:
            raise RuntimeError(f"label/provenance mismatch for {dataset}/{row['path']}")
        row["source_id"] = evidence["source_id"]
        row["source_position"] = evidence.get("source_position")
    return rows


def class_aware_order(rows: Sequence[Mapping[str, Any]], seed: int = SUBSET_SEED) -> List[Record]:
    """Return one seeded per-class-shuffled round-robin ordering."""
    grouped: Dict[int, List[Record]] = defaultdict(list)
    for row in rows:
        grouped[int(row["label"])].append(dict(row))
    rng = random.Random(seed)
    for label in sorted(grouped):
        rng.shuffle(grouped[label])
    class_order = sorted(grouped)
    rng.shuffle(class_order)
    ordered: List[Record] = []
    while len(ordered) < len(rows):
        progressed = False
        for label in class_order:
            if grouped[label]:
                ordered.append(grouped[label].pop())
                progressed = True
        if not progressed:
            raise RuntimeError("class-aware ordering terminated early")
    if len({row["source_id"] for row in ordered}) != len(rows):
        raise RuntimeError("class-aware ordering contains duplicate source IDs")
    for rank, row in enumerate(ordered):
        row["selection_rank"] = rank
    return ordered


def _member_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    members = sorted(
        (str(row["source_id"]), str(row["path"]), int(row["label"]))
        for row in rows
    )
    return hashlib.sha256(canonical_json(members).encode("utf-8")).hexdigest()


def _ordering_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    ordered = [
        (str(row["source_id"]), str(row["path"]), int(row["label"]))
        for row in rows
    ]
    return hashlib.sha256(canonical_json(ordered).encode("utf-8")).hexdigest()


def _subset_text(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(
        f"{row['path']}\t{int(row['label'])}\t{row['source_id']}\n"
        for row in rows
    )


def _read_test_source_ids(dataset: str, data_root: Path) -> set[str]:
    test_rows = _read_two_column_split(data_root / dataset / "test.txt")
    provenance = _provenance_by_path(dataset, data_root)
    result = set()
    for row in test_rows:
        evidence = provenance.get(row["path"])
        if evidence is None:
            raise RuntimeError(f"missing test source provenance for {dataset}/{row['path']}")
        result.add(str(evidence["source_id"]))
    return result


def _coverage(dataset: str, budget: int, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    spec = get_dataset(dataset)
    distribution = Counter(int(row["label"]) for row in rows)
    counts = [distribution.get(label, 0) for label in range(spec.num_classes)]
    return {
        "dataset": dataset,
        "budget": budget,
        "number_of_examples": len(rows),
        "represented_classes": sum(value > 0 for value in counts),
        "total_dataset_classes": spec.num_classes,
        "minimum_examples_per_class": min(counts),
        "maximum_examples_per_class": max(counts),
        "mean_examples_per_class": len(rows) / spec.num_classes,
        "class_distribution": {str(label): count for label, count in enumerate(counts)},
        "missing_classes": [label for label, count in enumerate(counts) if count == 0],
        "status": "PASS" if all(count > 0 for count in counts) else "PASS_WITH_UNAVOIDABLE_MISSING_CLASSES",
    }


def construct_dataset_subsets(dataset: str, data_root: Path = DATA_ROOT) -> Tuple[List[Record], List[Record]]:
    pool = source_pool(dataset, data_root)
    ordering = class_aware_order(pool)
    regeneration = class_aware_order(source_pool(dataset, data_root))
    if _ordering_hash(ordering) != _ordering_hash(regeneration):
        raise RuntimeError(f"nondeterministic subset regeneration for {dataset}")
    test_ids = _read_test_source_ids(dataset, data_root)
    if set(row["source_id"] for row in pool) & test_ids:
        raise RuntimeError(f"train/test source-ID overlap for {dataset}")

    dataset_root = SUBSETS_ROOT / dataset
    dataset_root.mkdir(parents=True, exist_ok=True)
    ordering_path = dataset_root / "class_aware_ordering.jsonl"
    atomic_write_text(
        ordering_path,
        "".join(canonical_json(row) + "\n" for row in ordering),
    )
    manifest_rows: List[Record] = []
    coverage_rows: List[Record] = []
    previous_ids: set[str] = set()
    for budget in BUDGETS:
        selected_ids = {str(row["source_id"]) for row in ordering[:budget]}
        # Source order is deterministic and preserves exact Part 1 DataLoader
        # behavior at budget 1000. Membership is always the ranked prefix above.
        serialized = [row for row in pool if str(row["source_id"]) in selected_ids]
        if len(serialized) != budget or len(selected_ids) != budget:
            raise RuntimeError(f"invalid cardinality for {dataset}/budget {budget}")
        if previous_ids and not selected_ids.issubset(previous_ids):
            raise RuntimeError(f"subsets are not nested for {dataset}/budget {budget}")
        previous_ids = selected_ids
        for row in serialized:
            label = int(row["label"])
            if not 0 <= label < get_dataset(dataset).num_classes:
                raise RuntimeError(f"invalid label in {dataset}/budget {budget}")
            image = (data_root / dataset / str(row["path"])).resolve()
            if not image.is_file():
                raise FileNotFoundError(image)
        path = subset_path(dataset, budget)
        atomic_write_text(path, _subset_text(serialized))
        selected_ranked = ordering[:budget]
        manifest_rows.append({
            "dataset": dataset,
            "budget": budget,
            "path": str(path.relative_to(RESULTS_ROOT)),
            "examples": budget,
            "sha256": sha256_file(path),
            "membership_sha256": _member_hash(serialized),
            "selection_prefix_sha256": _ordering_hash(selected_ranked),
            "source_pool_sha256": sha256_file(data_root / dataset / "train800val200.txt"),
            "class_aware_ordering_sha256": sha256_file(ordering_path),
            "serialization_order": "canonical train800val200 source order",
            "selection_rule": f"first {budget} ranks of class_aware_ordering.jsonl",
            "subset_seed": SUBSET_SEED,
        })
        coverage_rows.append(_coverage(dataset, budget, serialized))
    full_ids = {row["source_id"] for row in read_subset(dataset, 1000)}
    if full_ids != {row["source_id"] for row in pool}:
        raise RuntimeError(f"budget 1000 membership differs from source pool for {dataset}")
    return manifest_rows, coverage_rows


def generate_all_subsets(data_root: Path = DATA_ROOT) -> Dict[str, Any]:
    manifest_rows: List[Record] = []
    coverage_rows: List[Record] = []
    for dataset in PART2_DATASETS:
        manifest, coverage = construct_dataset_subsets(dataset, data_root)
        manifest_rows.extend(manifest)
        coverage_rows.extend(coverage)
    payload = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "subset_seed": SUBSET_SEED,
        "datasets": list(PART2_DATASETS),
        "budgets": list(BUDGETS),
        "selection_order": "seeded per-class shuffle, seeded class shuffle, class round robin",
        "serialization_order": "canonical source-pool order among selected prefix members",
        "records": manifest_rows,
    }
    atomic_write_json(SUBSET_MANIFEST_PATH, payload)
    atomic_write_csv(
        RESULTS_ROOT / "subset_manifest.csv",
        manifest_rows,
        list(manifest_rows[0]),
    )
    atomic_write_json(
        RESULTS_ROOT / "class_coverage.json",
        {"status": "PASS", "timestamp": utc_timestamp(), "records": coverage_rows},
    )
    return payload


def read_subset(dataset: str, budget: int) -> List[Record]:
    rows: List[Record] = []
    for source_index, line in enumerate(subset_path(dataset, budget).read_text(encoding="utf-8").splitlines()):
        fields = line.split("\t")
        if len(fields) != 3:
            raise RuntimeError(f"invalid Part 2 subset row: {line!r}")
        rows.append({
            "path": fields[0],
            "label": int(fields[1]),
            "source_id": fields[2],
            "source_index": source_index,
        })
    if len(rows) != budget:
        raise RuntimeError(f"subset {dataset}/{budget} has {len(rows)} rows")
    return rows


def subset_manifest_record(dataset: str, budget: int) -> Record:
    payload = json.loads(SUBSET_MANIFEST_PATH.read_text(encoding="utf-8"))
    records = [
        row for row in payload.get("records", [])
        if row.get("dataset") == dataset and int(row.get("budget", -1)) == budget
    ]
    if len(records) != 1:
        raise RuntimeError(f"missing or duplicate subset manifest record for {dataset}/{budget}")
    row = records[0]
    path = subset_path(dataset, budget)
    if sha256_file(path) != row["sha256"]:
        raise RuntimeError(f"subset fingerprint changed for {dataset}/{budget}")
    return row


def _part2_flist_reader(path: str) -> List[Tuple[str, int]]:
    result = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) != 3:
            raise RuntimeError(f"invalid Part 2 training split line: {line!r}")
        result.append((fields[0], int(fields[1])))
    return result


def build_training_loader(
    dataset: str,
    budget: int,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    data_root: Path = DATA_ROOT,
) -> DataLoader:
    subset_manifest_record(dataset, budget)
    spec = get_dataset(dataset)
    image_list = ImageFilelist(
        root=str((data_root / dataset).resolve()),
        flist=str(subset_path(dataset, budget).resolve()),
        flist_reader=_part2_flist_reader,
        transform=_transform(training=True, simple_aug=spec.simple_aug),
    )
    if len(image_list) != budget:
        raise RuntimeError("Part 2 loader cardinality mismatch")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        image_list,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )

