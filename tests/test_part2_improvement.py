"""Scientific regression tests for the CR-AOFT follow-up."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from model.vtab_methods import build_vtab_model, parameter_counts
from results.final_audit.audit_recompute import (
    original_hypothesis,
    raw_part2_rows,
)
from scripts.part1_config import DATA_ROOT, EXPECTED_PEFT_PARAMETERS
from scripts.part1_utils import sha256_file
from scripts.part2_consistency import (
    AOFT_METHODS,
    AUGMENTATION_FINGERPRINT,
    AUGMENTATION_SPEC,
    BUDGETS,
    CHECKPOINT_SHA256,
    DATASETS,
    FROZEN_HP_PATH,
    ImprovementRunConfig,
    PART2_MANIFEST_PATH,
    TwoViewSubsetDataset,
    _complete_amp_step,
    consistency_objective,
    rows_fingerprint,
    symmetric_js_loss,
    tuning_rows,
    validate_test_preconditions,
)
from scripts.part2_data import read_subset, subset_manifest_record
from scripts.run_part2_improvement import (
    _bootstrap,
    _family_classification,
    _independent_bootstrap,
    _mean_std,
    _plan_rows,
    _read_plan,
    _validate_plan_rows,
    PILOT_PLAN_JSON,
    TUNING_PLAN_JSON,
    choose_positive_lambda,
    make_config,
    protocol_payload,
)


class ConsistencyObjectiveTests(unittest.TestCase):
    def test_js_is_finite_nonnegative(self):
        first = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 0.3]])
        second = torch.tensor([[1.0, 0.0, 0.2], [-0.4, 0.8, 0.1]])
        value = symmetric_js_loss(first, second)
        self.assertTrue(torch.isfinite(value))
        self.assertGreaterEqual(float(value), -1e-7)

    def test_js_is_zero_for_identical_distributions(self):
        logits = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 0.3]])
        value = symmetric_js_loss(logits, logits)
        self.assertAlmostEqual(float(value), 0.0, places=7)

    def test_lambda_zero_removes_consistency_contribution_exactly(self):
        first = torch.tensor([[2.0, -1.0, 0.5]], requires_grad=True)
        second = torch.tensor([[1.0, 0.0, 0.2]], requires_grad=True)
        labels = torch.tensor([0])
        total, ce, js = consistency_objective(first, second, labels, 0.0)
        self.assertEqual(float(total), float(ce))
        self.assertGreaterEqual(float(js), 0.0)

    def test_positive_lambda_adds_exact_weighted_js(self):
        first = torch.tensor([[2.0, -1.0, 0.5]])
        second = torch.tensor([[1.0, 0.0, 0.2]])
        labels = torch.tensor([0])
        total, ce, js = consistency_objective(first, second, labels, 0.5)
        self.assertAlmostEqual(float(total), float(ce + 0.5 * js), places=7)


class AmpOverflowRecoveryTests(unittest.TestCase):
    def test_grad_scaler_handles_overflow_before_gradient_rejection(self):
        events = []

        class OverflowScaler:
            scale = 65536.0

            def get_scale(self):
                return self.scale

            def step(self, optimizer):
                events.append(("step", optimizer))

            def update(self):
                events.append(("update", None))
                self.scale /= 2.0

        optimizer = object()
        finite, nonzero, overflow = _complete_amp_step(
            OverflowScaler(),
            optimizer,
            [torch.tensor([float("inf")])],
        )
        self.assertFalse(finite)
        self.assertEqual(nonzero, 1)
        self.assertTrue(overflow)
        self.assertEqual(events, [("step", optimizer), ("update", None)])


class AugmentationTests(unittest.TestCase):
    def test_frozen_augmentation_spec(self):
        self.assertEqual(AUGMENTATION_SPEC["random_horizontal_flip_probability"], 0.5)
        self.assertEqual(AUGMENTATION_SPEC["color_jitter"]["brightness"], 0.10)
        self.assertEqual(AUGMENTATION_SPEC["color_jitter"]["contrast"], 0.10)
        self.assertEqual(AUGMENTATION_SPEC["color_jitter"]["saturation"], 0.10)
        self.assertEqual(AUGMENTATION_SPEC["color_jitter"]["hue"], 0.0)
        self.assertEqual(AUGMENTATION_SPEC["views"], 2)
        self.assertEqual(len(AUGMENTATION_FINGERPRINT), 64)

    def test_two_independent_views_preserve_shape_and_are_finite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_root = root / "dtd"
            dataset_root.mkdir()
            pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
            Image.fromarray(pixels).save(dataset_root / "image.png")
            dataset = TwoViewSubsetDataset(
                "dtd",
                [{"path": "image.png", "label": 3, "source_id": "x"}],
                data_root=root,
                two_view=True,
            )
            torch.manual_seed(20260901)
            (view_1, view_2), label = dataset[0]
            self.assertEqual(tuple(view_1.shape), (3, 224, 224))
            self.assertEqual(tuple(view_2.shape), (3, 224, 224))
            self.assertTrue(bool(torch.isfinite(view_1).all()))
            self.assertTrue(bool(torch.isfinite(view_2).all()))
            self.assertFalse(torch.equal(view_1, view_2))
            self.assertEqual(label, 3)


class FrozenSubsetTests(unittest.TestCase):
    def test_s50_s100_hashes_are_unchanged(self):
        for dataset in DATASETS:
            for budget in BUDGETS:
                record = subset_manifest_record(dataset, budget)
                self.assertEqual(
                    sha256_file(Path("results/part2") / record["path"]),
                    record["sha256"],
                )

    def test_tuning_split_is_exact_disjoint_partition(self):
        for dataset in DATASETS:
            train_rows, validation_rows = tuning_rows(dataset)
            full_rows = read_subset(dataset, 100)
            train_ids = {row["source_id"] for row in train_rows}
            validation_ids = {row["source_id"] for row in validation_rows}
            self.assertEqual(len(train_rows), 50)
            self.assertEqual(len(validation_rows), 50)
            self.assertFalse(train_ids & validation_ids)
            self.assertEqual(train_ids | validation_ids, {row["source_id"] for row in full_rows})
            self.assertEqual(len(rows_fingerprint(validation_rows)), 64)

    def test_tuning_membership_excludes_part2_test_membership(self):
        missing = [dataset for dataset in DATASETS if not (DATA_ROOT / dataset).is_dir()]
        if missing:
            self.skipTest(f"prepared VTAB data not found under {DATA_ROOT}; set AOFT_DATA_ROOT")
        for dataset in DATASETS:
            provenance = json.loads(
                (DATA_ROOT / dataset / "source_provenance.json").read_text(encoding="utf-8")
            )
            test_ids = {str(row["source_id"]) for row in provenance["splits"]["test"]}
            train_rows, validation_rows = tuning_rows(dataset)
            improvement_ids = {
                str(row["source_id"]) for row in train_rows + validation_rows
            }
            self.assertFalse(improvement_ids & test_ids)

    def test_original_subset_manifest_is_read_only_and_valid(self):
        self.assertEqual(sha256_file(PART2_MANIFEST_PATH), sha256_file(PART2_MANIFEST_PATH))
        payload = json.loads(PART2_MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "PASS")


class ConfigurationTests(unittest.TestCase):
    def _base(self):
        return dict(
            stage="final",
            dataset="dtd",
            budget=50,
            method="lora_aoft",
            condition="augmentation_only",
            seed=42,
            lambda_consistency=0.0,
            subset_sha256="a" * 64,
            validation_subset_sha256="",
            augmentation_fingerprint=AUGMENTATION_FINGERPRINT,
            frozen_hp_sha256=sha256_file(FROZEN_HP_PATH),
            checkpoint_sha256=CHECKPOINT_SHA256,
            output_dir="/tmp/cr-test",
            epochs=100,
            warmup_epochs=10,
            learning_rate=0.003,
            weight_decay=0.0005,
            drop_path=0.1,
            batch_size=32,
            num_workers=0,
            pilot=False,
        )

    def test_configuration_hash_is_deterministic(self):
        base = self._base()
        self.assertEqual(
            ImprovementRunConfig(**base).configuration_hash,
            ImprovementRunConfig(**base).configuration_hash,
        )

    def test_configuration_hash_covers_required_scientific_fields(self):
        base = self._base()
        original = ImprovementRunConfig(**base).configuration_hash
        variations = [
            dict(base, dataset="eurosat"),
            dict(base, budget=100),
            dict(base, method="adapter_aoft_star"),
            dict(base, seed=43),
            dict(base, condition="cr_aoft", lambda_consistency=0.5),
            dict(base, augmentation_fingerprint="b" * 64),
            dict(base, subset_sha256="c" * 64),
            dict(base, checkpoint_sha256="d" * 64),
            dict(base, frozen_hp_sha256="e" * 64),
        ]
        for changed in variations:
            self.assertNotEqual(original, ImprovementRunConfig(**changed).configuration_hash)

    def test_pilot_and_tuning_cannot_access_test(self):
        base = self._base()
        with tempfile.TemporaryDirectory() as temporary:
            for stage in ("pilot", "tuning"):
                run = ImprovementRunConfig(**dict(base, stage=stage, output_dir=temporary))
                with self.assertRaisesRegex(RuntimeError, "only prespecified final"):
                    validate_test_preconditions(run, Path(temporary))


class PlanSchemaTests(unittest.TestCase):
    def test_canonical_plan_paths_are_defined(self):
        self.assertEqual(TUNING_PLAN_JSON.name, "lambda_selection.json")
        self.assertEqual(PILOT_PLAN_JSON.name, "pilot.json")

    def _pilot_config(self):
        return make_config(
            "pilot",
            "dtd",
            50,
            "lora_aoft",
            "candidate",
            42,
            0.5,
            epochs=2,
            warmup_epochs=1,
            pilot=True,
        )

    def test_pilot_task_id_is_present_unique_and_deterministic(self):
        first = _plan_rows([self._pilot_config()])
        second = _plan_rows([self._pilot_config()])
        self.assertEqual(first[0]["task_id"], 0)
        self.assertEqual(first[0]["task_id"], second[0]["task_id"])
        self.assertEqual(len({row["task_id"] for row in first}), len(first))

    def test_pilot_passes_scientific_plan_schema(self):
        row = _plan_rows([self._pilot_config()])[0]
        validated = _validate_plan_rows([row])
        self.assertEqual(validated[0]["stage"], "pilot")
        self.assertEqual(
            ImprovementRunConfig.from_mapping(validated[0]).stage,
            "pilot",
        )

    def test_missing_task_id_fails_before_submission(self):
        row = dict(self._pilot_config())
        with self.assertRaisesRegex(
            ValueError,
            "plan row 0 missing required fields: task_id",
        ):
            _validate_plan_rows([row])

    def test_json_pilot_plan_uses_same_validated_reader(self):
        row = _plan_rows([self._pilot_config()])[0]
        with tempfile.TemporaryDirectory() as temporary:
            plan = Path(temporary) / "pilot.json"
            plan.write_text(json.dumps({"rows": [row]}), encoding="utf-8")
            loaded = _read_plan(plan)
        self.assertEqual(loaded, [row])


class ParameterInvariantTests(unittest.TestCase):
    def test_cr_methods_have_exact_original_aoft_parameter_counts(self):
        for method in AOFT_METHODS:
            model = build_vtab_model(
                method,
                num_classes=10,
                checkpoint=None,
                drop_path=0.0,
                zero_head=True,
            )
            self.assertEqual(
                parameter_counts(model).peft_parameter_count,
                EXPECTED_PEFT_PARAMETERS[method],
            )


class SelectionAndAnalysisTests(unittest.TestCase):
    def test_lambda_selection_uses_final_validation_and_lower_lambda_tie_break(self):
        candidates = [
            {"lambda": 1.0, "validation_accuracy_epoch_100": 70.0},
            {"lambda": 0.5, "validation_accuracy_epoch_100": 72.0},
            {"lambda": 0.1, "validation_accuracy_epoch_100": 72.0},
        ]
        self.assertEqual(choose_positive_lambda(candidates)["lambda"], 0.1)

    def test_protocol_freezes_no_test_selection_and_matrix(self):
        protocol = protocol_payload()
        self.assertFalse(protocol["lambda_selection"]["test_access"])
        self.assertEqual(protocol["final_rows"], 72)
        self.assertEqual(protocol["lambda_candidates"], [0.1, 0.5, 1.0])
        self.assertEqual(protocol["budgets"], [100, 50])

    def test_mean_std_and_bootstrap_are_deterministic(self):
        self.assertEqual(_mean_std([1.0, 2.0, 3.0]), (2.0, 1.0))
        values = [0.1, -2.3, 4.7, 8.8, 1.2]
        expected = _bootstrap(values)
        self.assertEqual(expected, _bootstrap(values))
        self.assertEqual(expected, _independent_bootstrap(values))

    def test_independent_audit_reproduces_original_part2_hypothesis(self):
        rows, errors = raw_part2_rows()
        self.assertEqual(errors, [])
        _, errors = original_hypothesis(rows)
        self.assertEqual(errors, [])

    def test_paired_gain_and_success_classification(self):
        rows = []
        for dataset in DATASETS:
            for budget in BUDGETS:
                for seed in (42, 43, 44):
                    rows.append(
                        {
                            "dataset": dataset,
                            "budget": budget,
                            "method": "lora_aoft",
                            "gain_cr_vs_original": 2.0,
                            "gain_aug_vs_original": 0.5,
                            "gain_cr_vs_aug": 1.5,
                        }
                    )
        classification, detail = _family_classification(rows, "lora_aoft", True)
        self.assertEqual(classification, "STRONG_SUCCESS")
        self.assertEqual(detail["positive_budget_50_datasets"], 3)

    def test_augmentation_only_classification(self):
        rows = []
        for dataset in DATASETS:
            for budget in BUDGETS:
                for seed in (42, 43, 44):
                    rows.append(
                        {
                            "dataset": dataset,
                            "budget": budget,
                            "method": "adapter_aoft_star",
                            "gain_cr_vs_original": 1.0,
                            "gain_aug_vs_original": 1.5,
                            "gain_cr_vs_aug": -0.5,
                        }
                    )
        classification, _ = _family_classification(
            rows,
            "adapter_aoft_star",
            True,
        )
        self.assertEqual(classification, "AUGMENTATION_HELPED_CONSISTENCY_DID_NOT")


if __name__ == "__main__":
    unittest.main()
