"""Frozen scientific configuration for the AOFT Part 2 low-data study."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping

from scripts.part1_config import (
    ALPHA,
    CHECKPOINT,
    CHECKPOINT_SHA256,
    DATA_ROOT,
    EXPECTED_PEFT_PARAMETERS,
    IMAGE_SIZE,
    MINIMUM_LEARNING_RATE,
    RANK,
    WARMUP_LEARNING_RATE,
    get_dataset,
)
from scripts.part1_utils import canonical_json


REPO_ROOT = Path(__file__).resolve().parents[1]
PART1_BASE_COMMIT = "de009690d14086817671aafff0b71741a81b0270"
PART2_DATASETS = ("dtd", "eurosat", "clevr_count")
PART2_METHODS = ("lora", "lora_aoft", "adapter", "adapter_aoft_star")
BUDGETS = (1000, 500, 250, 100, 50)
TRAINING_SEEDS = (42, 43, 44)
PRIMARY_SEED = 42
SUBSET_SEED = 20260830
BOOTSTRAP_SEED = 20260830
BOOTSTRAP_REPLICATES = 10000
EXPECTED_SCIENTIFIC_ROWS = 180
EXPECTED_AGGREGATE_ROWS = 60

RESULTS_ROOT = REPO_ROOT / "results" / "part2"
SUBSETS_ROOT = RESULTS_ROOT / "subsets"
RUNS_ROOT = RESULTS_ROOT / "runs"
FINAL_ROOT = RESULTS_ROOT / "final"
ORTHOGONALITY_ROOT = RESULTS_ROOT / "orthogonality"
LOG_ROOT = REPO_ROOT / "logs" / "part2"
FROZEN_HP_PATH = RESULTS_ROOT / "frozen_part1_hyperparameters.json"
SUBSET_MANIFEST_PATH = RESULTS_ROOT / "subset_manifest.json"
STATE_PATH = RESULTS_ROOT / "state.json"
EVENTS_PATH = RESULTS_ROOT / "events.jsonl"
CORRECTIONS_PATH = RESULTS_ROOT / "corrections_log.jsonl"
TEST_ACCESS_LOG = RESULTS_ROOT / "test_access_log.jsonl"
PLAN_ROOT = RESULTS_ROOT / "plans"

PROTOCOL = {
    "study": "AOFT Part 2 low-data robustness",
    "part1_base_commit": PART1_BASE_COMMIT,
    "datasets": list(PART2_DATASETS),
    "budgets": list(BUDGETS),
    "methods": list(PART2_METHODS),
    "training_seeds": list(TRAINING_SEEDS),
    "subset_seed": SUBSET_SEED,
    "epochs": 100,
    "optimizer": "AdamW",
    "scheduler": "cosine_with_linear_warmup",
    "image_size": IMAGE_SIZE,
    "rank": RANK,
    "alpha": ALPHA,
    "warmup_learning_rate": WARMUP_LEARNING_RATE,
    "minimum_learning_rate": MINIMUM_LEARNING_RATE,
    "checkpoint_sha256": CHECKPOINT_SHA256,
    "preprocessing": "Part 1 direct bicubic Resize(224), optional frozen simple_aug horizontal flip, ToTensor, Normalize(0.5)",
    "selection": "frozen accepted Part 1 validation-selected hyperparameters; no Part 2 validation",
    "test_policy": "one guarded access per new configuration; exact Part 1 budget-1000 seed-42 results reused",
}
PROTOCOL_FINGERPRINT = hashlib.sha256(
    canonical_json(PROTOCOL).encode("utf-8")
).hexdigest()


def method_fingerprint() -> str:
    """Fingerprint the exact method implementation shared with Part 1."""
    digest = hashlib.sha256()
    for relative in (
        "model/table2_layers.py",
        "model/vit_table2.py",
        "model/vtab_methods.py",
    ):
        path = REPO_ROOT / relative
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


METHOD_FINGERPRINT = method_fingerprint()


@dataclass(frozen=True)
class Part2RunConfig:
    dataset: str
    budget: int
    method: str
    seed: int
    subset_sha256: str
    output_dir: str
    epochs: int = 100
    warmup_epochs: int = 10
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    drop_path: float = 0.0
    batch_size: int = 32
    num_workers: int = 6
    pilot: bool = False

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Part2RunConfig":
        run = cls(**{
            field: value[field]
            for field in cls.__dataclass_fields__
            if field in value
        })
        run.validate()
        return run

    def validate(self) -> None:
        get_dataset(self.dataset)
        if self.dataset not in PART2_DATASETS:
            raise ValueError(f"dataset is outside Part 2: {self.dataset}")
        if self.method not in PART2_METHODS:
            raise ValueError(f"method is outside Part 2: {self.method}")
        if self.budget not in BUDGETS:
            raise ValueError(f"invalid Part 2 budget: {self.budget}")
        if self.seed not in TRAINING_SEEDS:
            raise ValueError(f"invalid Part 2 training seed: {self.seed}")
        if len(self.subset_sha256) != 64:
            raise ValueError("subset SHA-256 is malformed")
        if self.epochs <= 0 or not 0 <= self.warmup_epochs <= self.epochs:
            raise ValueError("invalid epoch/warmup configuration")
        if not self.pilot and (self.epochs != 100 or self.warmup_epochs != 10):
            raise ValueError("scientific Part 2 runs require 100 epochs and 10 warmup epochs")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer configuration")
        if not 0.0 <= self.drop_path < 1.0:
            raise ValueError("drop_path must be in [0,1)")
        if self.batch_size <= 0 or self.num_workers < 0:
            raise ValueError("invalid loader configuration")

    def scientific_mapping(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "budget": self.budget,
            "method": self.method,
            "training_seed": self.seed,
            "subset_sha256": self.subset_sha256,
            "epochs": self.epochs,
            "warmup_epochs": self.warmup_epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "drop_path": self.drop_path,
            "batch_size": self.batch_size,
            "rank": RANK,
            "alpha": ALPHA,
            "image_size": IMAGE_SIZE,
            "warmup_learning_rate": WARMUP_LEARNING_RATE,
            "minimum_learning_rate": MINIMUM_LEARNING_RATE,
            "optimizer": "AdamW",
            "scheduler": "cosine_with_linear_warmup",
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "training_protocol_fingerprint": PROTOCOL_FINGERPRINT,
            "method_fingerprint": METHOD_FINGERPRINT,
            "pilot": self.pilot,
        }

    @property
    def configuration_hash(self) -> str:
        return hashlib.sha256(
            canonical_json(self.scientific_mapping()).encode("utf-8")
        ).hexdigest()


def load_frozen_hyperparameters(path: Path = FROZEN_HP_PATH) -> Dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("status") != "FROZEN":
        raise RuntimeError("Part 2 hyperparameters are not frozen")
    records = payload.get("records", [])
    expected = {(d, m) for d in PART2_DATASETS for m in PART2_METHODS}
    found = {(row.get("dataset"), row.get("method")) for row in records}
    if found != expected or len(records) != 12:
        raise RuntimeError("frozen hyperparameter file does not contain exactly 12 pairs")
    return payload


def frozen_record(dataset: str, method: str) -> Dict[str, Any]:
    payload = load_frozen_hyperparameters()
    return next(
        row for row in payload["records"]
        if row["dataset"] == dataset and row["method"] == method
    )


def subset_path(dataset: str, budget: int) -> Path:
    if dataset not in PART2_DATASETS or budget not in BUDGETS:
        raise ValueError("invalid Part 2 dataset/budget")
    return SUBSETS_ROOT / dataset / f"budget_{budget}.txt"


def scientific_run_dir(dataset: str, budget: int, method: str, seed: int) -> Path:
    return RUNS_ROOT / dataset / f"budget_{budget}" / method / f"seed_{seed}"


def expected_peft_parameters(method: str) -> int:
    return EXPECTED_PEFT_PARAMETERS[method]

