"""Scientific and leakage regression tests for AOFT Part 2."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import re
import tempfile
import unittest

try:
    import pytest
except ImportError:
    class _Mark:
        @staticmethod
        def parametrize(*_args, **_kwargs):
            return lambda function: function

    class _PytestFallback:
        mark = _Mark()

        @staticmethod
        @contextmanager
        def raises(exception, match=None):
            try:
                yield
            except exception as error:
                if match is not None and re.search(match, str(error)) is None:
                    raise AssertionError(f"{error!r} does not match {match!r}")
            else:
                raise AssertionError(f"{exception.__name__} was not raised")

    pytest = _PytestFallback()

from model.vtab_methods import build_vtab_model, parameter_counts
from scripts.part1_config import DATA_ROOT, EXPECTED_PEFT_PARAMETERS, get_dataset
from scripts.part2_config import (
    BUDGETS,
    FROZEN_HP_PATH,
    PART2_DATASETS,
    PART2_METHODS,
    PRIMARY_SEED,
    RESULTS_ROOT,
    SUBSET_SEED,
    Part2RunConfig,
    load_frozen_hyperparameters,
)
from scripts.part2_data import (
    _member_hash,
    _ordering_hash,
    build_training_loader,
    class_aware_order,
    read_subset,
    source_pool,
    subset_manifest_record,
)
from scripts.part2_evaluate import (
    _validate_training_preconditions,
    accuracy_drop,
    accuracy_retention,
    deterministic_bootstrap_ci,
    mean_std,
    robustness_gain,
)


def test_class_aware_order_is_deterministic_and_covers_classes_early():
    rows = [
        {"path": f"p{i}", "label": i % 4, "source_id": f"s{i}"}
        for i in range(40)
    ]
    first = class_aware_order(rows, SUBSET_SEED)
    second = class_aware_order(rows, SUBSET_SEED)
    assert _ordering_hash(first) == _ordering_hash(second)
    assert {row["label"] for row in first[:4]} == {0, 1, 2, 3}
    assert len({row["source_id"] for row in first}) == 40


@pytest.mark.parametrize("dataset", PART2_DATASETS)
def _require_prepared_dataset(dataset):
    if not (DATA_ROOT / dataset).is_dir():
        raise unittest.SkipTest(f"prepared VTAB data not found at {DATA_ROOT / dataset}; set AOFT_DATA_ROOT")


def test_saved_subsets_have_exact_nested_membership_and_source_pool(dataset):
    _require_prepared_dataset(dataset)
    subsets = {budget: read_subset(dataset, budget) for budget in BUDGETS}
    for budget, rows in subsets.items():
        assert len(rows) == budget
        assert len({row["source_id"] for row in rows}) == budget
        assert subset_manifest_record(dataset, budget)["membership_sha256"] == _member_hash(rows)
    ascending = sorted(BUDGETS)
    for small, large in zip(ascending, ascending[1:]):
        assert {row["source_id"] for row in subsets[small]} < {
            row["source_id"] for row in subsets[large]
        }
    pool = source_pool(dataset)
    assert {row["source_id"] for row in subsets[1000]} == {row["source_id"] for row in pool}
    assert [(row["path"], row["label"]) for row in subsets[1000]] == [
        (row["path"], row["label"]) for row in pool
    ]


@pytest.mark.parametrize("dataset", PART2_DATASETS)
def test_subsets_have_valid_labels_images_and_no_test_overlap(dataset):
    _require_prepared_dataset(dataset)
    provenance = json.loads((DATA_ROOT / dataset / "source_provenance.json").read_text(encoding="utf-8"))
    test_ids = {row["source_id"] for row in provenance["splits"]["test"]}
    for budget in BUDGETS:
        rows = read_subset(dataset, budget)
        assert not ({row["source_id"] for row in rows} & test_ids)
        assert all(0 <= row["label"] < get_dataset(dataset).num_classes for row in rows)
        assert all((DATA_ROOT / dataset / row["path"]).resolve().is_file() for row in rows)


def test_frozen_hyperparameters_contain_exactly_twelve_accepted_pairs():
    payload = load_frozen_hyperparameters(FROZEN_HP_PATH)
    pairs = {(row["dataset"], row["method"]) for row in payload["records"]}
    assert pairs == {(d, m) for d in PART2_DATASETS for m in PART2_METHODS}
    assert all(row["epochs"] == 100 and row["warmup_epochs"] == 10 for row in payload["records"])
    assert all(row["part1_validation_selection_provenance"]["test_data_used"] is False for row in payload["records"])


def test_configuration_hash_covers_budget_subset_and_training_seed(tmp_path):
    base = dict(
        dataset="dtd",
        budget=50,
        method="lora",
        seed=42,
        subset_sha256="a" * 64,
        output_dir=str(tmp_path),
        learning_rate=0.003,
        weight_decay=0.0005,
        drop_path=0.2,
        batch_size=32,
    )
    original = Part2RunConfig(**base)
    assert original.configuration_hash == Part2RunConfig(**base).configuration_hash
    assert original.configuration_hash != Part2RunConfig(**dict(base, budget=100)).configuration_hash
    assert original.configuration_hash != Part2RunConfig(**dict(base, seed=43)).configuration_hash
    assert original.configuration_hash != Part2RunConfig(**dict(base, subset_sha256="b" * 64)).configuration_hash


@pytest.mark.parametrize("method", PART2_METHODS)
def test_method_peft_parameter_counts_are_frozen(method):
    model = build_vtab_model(method, num_classes=10, checkpoint=None, drop_path=0.0, zero_head=True)
    assert parameter_counts(model).peft_parameter_count == EXPECTED_PEFT_PARAMETERS[method]


def test_training_seed_propagates_to_loader_generator():
    loader = build_training_loader("dtd", 50, batch_size=32, num_workers=0, seed=43)
    assert loader.generator.initial_seed() == 43


def test_pilot_test_access_is_rejected_before_any_dataset_open(tmp_path):
    run = Part2RunConfig(
        dataset="dtd",
        budget=50,
        method="lora",
        seed=PRIMARY_SEED,
        subset_sha256="a" * 64,
        output_dir=str(tmp_path),
        epochs=2,
        warmup_epochs=1,
        learning_rate=0.003,
        weight_decay=0.0005,
        drop_path=0.2,
        batch_size=32,
        pilot=True,
    )
    with pytest.raises(RuntimeError, match="pilot"):
        _validate_training_preconditions(run, tmp_path)


def test_part1_reuse_guard_has_twelve_exact_no_access_records():
    payload = json.loads((RESULTS_ROOT / "part1_reuse_audit.json").read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["reused"] == 12
    assert len(payload["records"]) == 12
    assert all(row["scientifically_identical"] for row in payload["records"])
    assert all(row["test_access_performed_by_part2"] is False for row in payload["records"])
    assert all(all(row["checks"].values()) for row in payload["records"])


def test_aggregation_drop_retention_and_robustness_math():
    assert accuracy_drop(80.0, 65.0) == 15.0
    assert accuracy_drop(80.0, 82.0) == -2.0
    assert accuracy_retention(80.0, 60.0) == 75.0
    assert robustness_gain(15.0, 10.0) == 5.0
    mean, std = mean_std([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert std == 1.0
    assert deterministic_bootstrap_ci([1.0, 2.0, 3.0], seed=7, replicates=1000) == deterministic_bootstrap_ci([1.0, 2.0, 3.0], seed=7, replicates=1000)


def _run_with_tmp_path(function):
    with tempfile.TemporaryDirectory() as temporary:
        function(Path(temporary))


def load_tests(_loader, _tests, _pattern):
    """Expose the same scientific checks to the repository's unittest runner."""
    suite = unittest.TestSuite()
    suite.addTest(unittest.FunctionTestCase(
        test_class_aware_order_is_deterministic_and_covers_classes_early
    ))
    for dataset in PART2_DATASETS:
        suite.addTest(unittest.FunctionTestCase(
            lambda dataset=dataset: test_saved_subsets_have_exact_nested_membership_and_source_pool(dataset)
        ))
        suite.addTest(unittest.FunctionTestCase(
            lambda dataset=dataset: test_subsets_have_valid_labels_images_and_no_test_overlap(dataset)
        ))
    suite.addTest(unittest.FunctionTestCase(test_frozen_hyperparameters_contain_exactly_twelve_accepted_pairs))
    suite.addTest(unittest.FunctionTestCase(
        lambda: _run_with_tmp_path(test_configuration_hash_covers_budget_subset_and_training_seed)
    ))
    for method in PART2_METHODS:
        suite.addTest(unittest.FunctionTestCase(
            lambda method=method: test_method_peft_parameter_counts_are_frozen(method)
        ))
    suite.addTest(unittest.FunctionTestCase(test_training_seed_propagates_to_loader_generator))
    suite.addTest(unittest.FunctionTestCase(
        lambda: _run_with_tmp_path(test_pilot_test_access_is_rejected_before_any_dataset_open)
    ))
    suite.addTest(unittest.FunctionTestCase(test_part1_reuse_guard_has_twelve_exact_no_access_records))
    suite.addTest(unittest.FunctionTestCase(test_aggregation_drop_retention_and_robustness_math))
    return suite
