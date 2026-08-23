from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from scripts.prepare_vtab_data import (
    _is_complete, _label, _native_identity, _preprocess_image)
from scripts.validate_vtab_data import MANIFEST_NAME, PROVENANCE_NAME, validate_dataset
from scripts.vtab_tasks import (
    TASKS,
    get_task,
    protocol_fingerprint,
    protocol_record,
    source_positions,
    split_expressions,
)


class VtabRegistryTests(unittest.TestCase):
    def test_all_19_tasks_are_pinned(self) -> None:
        self.assertEqual(len(TASKS), 19)
        self.assertEqual(get_task("cifar").tfds_builder, "cifar100:3.0.2")
        self.assertEqual(get_task("cifar").num_classes, 100)
        self.assertEqual(
            {name for name, spec in TASKS.items() if spec.manual},
            {"diabetic_retinopathy", "resisc45"},
        )

    def test_cifar_vpt_split_expressions(self) -> None:
        expressions = split_expressions(get_task("cifar"), {"train": 50_000})
        self.assertEqual(expressions["train800"], "train[:800]")
        self.assertEqual(expressions["val200"], "train[45000:45200]")
        self.assertEqual(
            expressions["train800val200"],
            "train[:800]+train[45000:45200]",
        )
        self.assertEqual(expressions["test"], "test")

    def test_official_derived_label_rules(self) -> None:
        clevr = {
            "objects": {
                "size": np.zeros(7),
                "pixel_coords": np.asarray([[0.0, 0.0, 8.75], [0.0, 0.0, 9.2]]),
            }
        }
        self.assertEqual(_label(clevr, "clevr_count"), 4)
        self.assertEqual(_label(clevr, "clevr_dist"), 2)
        kitti = {
            "objects": {
                "type": np.asarray([0, 3]),
                "location": np.asarray([[0.0, 0.0, 12.0], [0.0, 0.0, 2.0]]),
            }
        }
        self.assertEqual(_label(kitti, "kitti_closest_vehicle_distance"), 1)
        self.assertEqual(_label({"label_x_position": 31}, "dsprites_location"), 15)
        self.assertEqual(_label({"label_orientation": 39}, "dsprites_orientation"), 15)


    def test_dsprites_uint8_binary_pixels_match_vpt(self) -> None:
        binary = np.asarray([[[0], [1]], [[1], [0]]], dtype=np.uint8)
        result = _preprocess_image(
            binary, get_task("dsprites_loc").image_preprocessing
        )
        self.assertEqual(result.shape, (2, 2, 3))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(set(np.unique(result)), {0, 255})
        self.assertTrue(np.all(result[0, 1] == 255))
        generic = _preprocess_image(binary, "rgb_uint8_v1")
        self.assertEqual(set(np.unique(generic)), {0, 1})

    def test_source_positions_resolve_absolute_vpt_indices(self) -> None:
        counts = {"train": 50_000, "test": 10_000}
        expressions = split_expressions(get_task("cifar"), counts)
        self.assertEqual(next(source_positions(expressions["train800"], counts)), ("train", 0))
        self.assertEqual(next(source_positions(expressions["val200"], counts)), ("train", 45_000))
        self.assertEqual(next(source_positions(expressions["test"], counts)), ("test", 0))

    def test_caltech_native_filename_identity_is_recognized(self) -> None:
        self.assertEqual(
            _native_identity({"image/file_name": b"image_0001.jpg"}),
            ("image/file_name", "image_0001.jpg"),
        )


class VtabValidatorTests(unittest.TestCase):
    def _write_image(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (2, 2), color=(10, 20, 30)).save(path)

    def _write_valid_export(
        self, root: Path, *, test_count: int = 1
    ) -> tuple[Path, dict[str, list[tuple[str, int]]]]:
        task = root / "cifar"
        entries = {
            "train800.txt": [("images/train0.png", 0), ("images/train1.png", 1)],
            "val200.txt": [("images/val0.png", 2)],
            "train800val200.txt": [
                ("images/train0.png", 0),
                ("images/train1.png", 1),
                ("images/val0.png", 2),
            ],
            "test.txt": [
                (f"images/test{index}.png", index % 100)
                for index in range(test_count)
            ],
        }
        for split_entries in entries.values():
            for relative, _label_value in split_entries:
                self._write_image(task / relative)
        for filename, split_entries in entries.items():
            (task / filename).write_text(
                "".join(f"{path} {label}\n" for path, label in split_entries),
                encoding="utf-8",
            )

        identities = {
            "train800": ["cifar:id:train0", "cifar:id:train1"],
            "val200": ["cifar:id:val0"],
            "test": [
                f"cifar:id:test{index}" for index in range(test_count)
            ],
        }
        identities["train800val200"] = identities["train800"] + identities["val200"]
        provenance_splits = {}
        for filename, split_entries in entries.items():
            logical_name = filename[:-4]
            provenance_splits[logical_name] = [
                {
                    "path": path,
                    "label": label,
                    "source_id": source_id,
                    "source_position": f"fixture:{index}",
                    "native_key": "id",
                    "native_value": source_id.rsplit(":", 1)[-1],
                }
                for index, ((path, label), source_id) in enumerate(
                    zip(split_entries, identities[logical_name])
                )
            ]
        (task / PROVENANCE_NAME).write_text(
            json.dumps({"schema_version": 1, "splits": provenance_splits}),
            encoding="utf-8",
        )

        split_counts = {"train": 50_000, "test": test_count}
        protocol = protocol_record(get_task("cifar"), split_counts)
        manifest = {
            "status": "complete",
            "dataset": "cifar",
            "tfds_builder": "cifar100:3.0.2",
            "tfds_version": "3.0.2",
            "tfds_split_counts": split_counts,
            "split_expressions": protocol["split_expressions"],
            "counts": {
                filename[:-4]: len(split_entries)
                for filename, split_entries in entries.items()
            },
            "provenance_file": PROVENANCE_NAME,
            "protocol": protocol,
            "protocol_fingerprint": protocol_fingerprint(protocol),
        }
        (task / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        return task, entries

    def _validate_small(self, root: Path) -> dict[str, object]:
        with mock.patch.dict(
            "scripts.validate_vtab_data.EXPECTED_COUNTS",
            {"train800.txt": 2, "val200.txt": 1, "train800val200.txt": 3},
            clear=True,
        ):
            return validate_dataset(root, "cifar")

    def test_valid_layout_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_valid_export(root)
            report = self._validate_small(root)
            self.assertEqual(report["status"], "PASS", report["errors"])

    def test_source_identity_overlap_fails_despite_different_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task, _entries = self._write_valid_export(root)
            provenance_path = task / PROVENANCE_NAME
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            duplicate_id = provenance["splits"]["train800"][0]["source_id"]
            provenance["splits"]["val200"][0]["source_id"] = duplicate_id
            provenance["splits"]["train800val200"][2]["source_id"] = duplicate_id
            provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
            report = self._validate_small(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(
                any("source-identity overlap" in error for error in report["errors"])
            )

    def test_stale_protocol_fingerprint_prevents_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task, _entries = self._write_valid_export(root)
            manifest_path = task / MANIFEST_NAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["protocol_fingerprint"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            report = self._validate_small(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("fingerprint" in error for error in report["errors"]))
            with mock.patch.dict(
                "scripts.validate_vtab_data.EXPECTED_COUNTS",
                {"train800.txt": 2, "val200.txt": 1, "train800val200.txt": 3},
                clear=True,
            ):
                self.assertFalse(_is_complete(root, get_task("cifar")))

    def test_truncated_test_set_fails_manifest_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task, entries = self._write_valid_export(root, test_count=2)
            path, label = entries["test.txt"][0]
            (task / "test.txt").write_text(f"{path} {label}\n", encoding="utf-8")
            report = self._validate_small(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(
                any(
                    "test.txt: manifest expected 2, found 1" in error
                    for error in report["errors"]
                )
            )

    def test_mismatched_split_expressions_prevent_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task, _entries = self._write_valid_export(root)
            manifest_path = task / MANIFEST_NAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["split_expressions"]["val200"] = "train[800:1000]"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            report = self._validate_small(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(
                any("split expressions" in error for error in report["errors"])
            )
            with mock.patch.dict(
                "scripts.validate_vtab_data.EXPECTED_COUNTS",
                {"train800.txt": 2, "val200.txt": 1, "train800val200.txt": 3},
                clear=True,
            ):
                self.assertFalse(_is_complete(root, get_task("cifar")))

    def test_valid_current_manifest_is_reusable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_valid_export(root)
            with mock.patch.dict(
                "scripts.validate_vtab_data.EXPECTED_COUNTS",
                {"train800.txt": 2, "val200.txt": 1, "train800val200.txt": 3},
                clear=True,
            ):
                self.assertTrue(_is_complete(root, get_task("cifar")))

    def test_duplicate_and_corrupt_image_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = root / "cifar"
            task.mkdir()
            (task / "broken.png").write_text("not an image", encoding="utf-8")
            (task / "train800.txt").write_text("broken.png 0\nbroken.png 0\n")
            (task / "val200.txt").write_text("")
            (task / "train800val200.txt").write_text("broken.png 0\n")
            (task / "test.txt").write_text("")
            report = validate_dataset(root, "cifar")
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("duplicate" in error for error in report["errors"]))
            self.assertTrue(any("unreadable" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
