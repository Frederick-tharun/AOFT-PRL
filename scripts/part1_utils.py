"""Reproducibility, atomic persistence, and logging helpers for Part 1."""

from __future__ import annotations

import csv
import datetime as _datetime
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import tempfile
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence


def utc_timestamp() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def filename_timestamp() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_replace(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(path: Path, value: Any) -> None:
    _atomic_replace(Path(path), (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def atomic_write_text(path: Path, value: str) -> None:
    _atomic_replace(Path(path), value.encode("utf-8"))


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json(dict(value)) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            fcntl = None
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def command_output(command: Sequence[str], cwd: Optional[Path] = None) -> str:
    return subprocess.check_output(list(command), cwd=str(cwd) if cwd else None, text=True).strip()


def environment_snapshot(repo_root: Path) -> Dict[str, Any]:
    return {
        "timestamp": utc_timestamp(),
        "hostname": socket.gethostname(),
        "git_branch": command_output(("git", "branch", "--show-current"), repo_root),
        "git_commit": command_output(("git", "rev-parse", "HEAD"), repo_root),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
    }


def set_reproducible_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def initial_state(start_commit: str, primary_log: Path) -> Dict[str, Any]:
    timestamp = utc_timestamp()
    return {
        "schema_version": 1,
        "start_commit": start_commit,
        "created_at": timestamp,
        "updated_at": timestamp,
        "current_stage": "architecture_freeze",
        "current_dataset": None,
        "current_method": None,
        "current_run": None,
        "completed_items": [],
        "failed_items": [],
        "retry_counts": {},
        "blocked_external_items": {},
        "slurm_job_ids": [],
        "selected_hyperparameters": {},
        "validation_state": {},
        "primary_log": str(primary_log),
    }


def update_state(path: Path, **changes: Any) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        state = json.load(handle)
    state.update(changes)
    state["updated_at"] = utc_timestamp()
    atomic_write_json(path, state)
    return state


def log_action(primary_log: Path, *, stage: str, message: str, **fields: Any) -> None:
    record = {"timestamp": utc_timestamp(), "stage": stage, "message": message}
    record.update(fields)
    Path(primary_log).parent.mkdir(parents=True, exist_ok=True)
    with Path(primary_log).open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(record) + "\n")


def finite_number(value: Any) -> bool:
    try:
        import math
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def assess_training_curve_stability(
    rows: Sequence[Mapping[str, Any]],
    *,
    stage: str,
    max_accuracy_drop_points: float,
    max_loss_increase_factor: float,
    minimum_collapse_loss: float,
) -> Dict[str, Any]:
    """Detect an unmistakable final-training collapse without evaluation data."""
    if not rows:
        raise ValueError("training curve is empty")
    accuracies = [float(row["train_accuracy_percent"]) for row in rows]
    losses = [float(row["train_loss"]) for row in rows]
    if not all(finite_number(value) for value in accuracies + losses):
        raise ValueError("training curve contains a non-finite value")
    peak_accuracy = max(accuracies)
    final_accuracy = accuracies[-1]
    minimum_loss = min(losses)
    final_loss = losses[-1]
    accuracy_drop = peak_accuracy - final_accuracy
    loss_limit = max(
        float(minimum_collapse_loss),
        float(max_loss_increase_factor) * minimum_loss,
    )
    collapse = (
        stage in ("final_train", "pilot_final_train")
        and accuracy_drop > float(max_accuracy_drop_points)
        and final_loss > loss_limit
    )
    return {
        "status": "FAIL" if collapse else "PASS",
        "criterion": (
            "final accuracy drop > {drop:g} points AND final loss > max("
            "{factor:g} * minimum loss, {floor:g})"
        ).format(
            drop=max_accuracy_drop_points,
            factor=max_loss_increase_factor,
            floor=minimum_collapse_loss,
        ),
        "uses_validation_or_test_metrics": False,
        "peak_train_accuracy_percent": peak_accuracy,
        "final_train_accuracy_percent": final_accuracy,
        "train_accuracy_drop_points": accuracy_drop,
        "minimum_train_loss": minimum_loss,
        "final_train_loss": final_loss,
        "final_train_loss_limit": loss_limit,
        "catastrophic_training_collapse": collapse,
    }


def directory_size(path: Path) -> int:
    total = 0
    for root, _, filenames in os.walk(str(path)):
        for filename in filenames:
            candidate = Path(root) / filename
            if candidate.is_file():
                total += candidate.stat().st_size
    return total
