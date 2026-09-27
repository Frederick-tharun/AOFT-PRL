from __future__ import annotations

import hashlib
import json
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from scripts.prepare_vtab_data import (
    _configured_exclusion, _historical_vpt_label, _is_complete, _label,
    _native_identity,
    _preprocess_image, _sun_archive_without_configured_sources,
    _validated_source_record, prepare_from_prepared_release)
from scripts.part1_config import (
    PREPARED_RELEASE_MODE,
    PREPARED_RELEASE_SOURCES,
    VERIFIED_SOURCE_FALLBACKS,
)
from scripts.run_part1 import _archive_verification_matches
from scripts.validate_vtab_data import (
    BUILDER_EXCLUSION_SPLITS,
    LOGICAL_EXCLUSION_SPLITS,
    MANIFEST_NAME,
    PROVENANCE_NAME,
    expected_protocol,
    validate_dataset,
)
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
        self.assertEqual(_historical_vpt_label(clevr, "clevr_count"), 4)
        self.assertEqual(_historical_vpt_label(clevr, "clevr_dist"), 2)
        kitti = {
            "objects": {
                "type": np.asarray([0, 3]),
                "location": np.asarray([[0.0, 0.0, 12.0], [0.0, 0.0, 2.0]]),
            }
        }
        self.assertEqual(_label(kitti, "kitti_closest_vehicle_distance"), 1)
        self.assertEqual(_label({"label_x_position": 31}, "dsprites_location"), 15)
        self.assertEqual(_label({"label_orientation": 39}, "dsprites_orientation"), 15)
        self.assertEqual(
            _historical_vpt_label({"label_x_position": 31}, "dsprites_location"), 15
        )
        self.assertEqual(
            _historical_vpt_label({"label_orientation": 39}, "dsprites_orientation"), 15
        )
        self.assertEqual(
            _historical_vpt_label({"label_elevation": 8}, "smallnorb_elevation"), 8
        )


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
    def test_sun397_exclusion_matches_only_the_exact_configured_source(self) -> None:
        spec = get_task("sun397")
        excluded = "t/track/outdoor/sun_aophkoiosslinihb.jpg"
        self.assertEqual(spec.excluded_sources, (excluded,))
        self.assertEqual(
            _configured_exclusion({"file_name": ("/" + excluded).encode()}, spec),
            excluded,
        )
        self.assertIsNone(
            _configured_exclusion(
                {"file_name": b"/t/track/outdoor/sun_aophkoiosslinihc.jpg"},
                spec,
            )
        )
        archive = iter(
            [
                ("SUN397/" + excluded, io.BytesIO(b"corrupt")),
                (
                    "SUN397/t/track/outdoor/sun_aophkoiosslinihc.jpg",
                    io.BytesIO(b"neighbor"),
                ),
            ]
        )
        retained = list(
            _sun_archive_without_configured_sources(
                archive, spec.excluded_sources
            )
        )
        self.assertEqual(
            [path for path, _ in retained],
            ["SUN397/t/track/outdoor/sun_aophkoiosslinihc.jpg"],
        )
        self.assertEqual(retained[0][1].read(), b"neighbor")
        self.assertIn("builder_train", BUILDER_EXCLUSION_SPLITS)
        self.assertNotIn("builder_train", LOGICAL_EXCLUSION_SPLITS)

    def test_verified_fallbacks_are_immutable_and_checksum_pinned(self) -> None:
        self.assertEqual(
            set(VERIFIED_SOURCE_FALLBACKS), {"eurosat", "sun397", "dmlab"}
        )
        for name in ("eurosat", "sun397"):
            record = VERIFIED_SOURCE_FALLBACKS[name]
            self.assertEqual(
                record["classification"],
                "CHECKSUM_VERIFIED_IMMUTABLE_MIRROR",
            )
            self.assertEqual(len(record["sha256"]), 64)
            self.assertGreater(record["size_bytes"], 0)
            self.assertIn("/resolve/", record["url"])
            self.assertNotIn("manual_placement_only", record)

    def test_dmlab_verified_fallback_is_manual_local_archive_only(self) -> None:
        record = VERIFIED_SOURCE_FALLBACKS["dmlab"]
        self.assertEqual(record["filename"], "dmlab.tar.gz")
        self.assertEqual(record["classification"], "MANUAL_LOCAL_ARCHIVE_REQUIRED")
        self.assertEqual(record["size_bytes"], 3_017_022_789)
        self.assertEqual(
            record["sha256"],
            "638b18fa69a5d61bbc310cd0b87ac603a39f41de0fdb07b6e77de274a24480a4",
        )
        self.assertIs(record["manual_placement_only"], True)
        self.assertNotEqual(
            record["classification"], "CHECKSUM_VERIFIED_IMMUTABLE_MIRROR"
        )

    def test_verified_archive_requires_matching_stat_bound_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "fixture.zip"
            archive.write_bytes(b"exact archive bytes")
            archive = archive.resolve()
            stat = archive.stat()
            expected = {
                "filename": archive.name,
                "url": "https://example.invalid/resolve/immutable/fixture.zip",
                "sha256": "a" * 64,
                "size_bytes": stat.st_size,
                "classification": "CHECKSUM_VERIFIED_IMMUTABLE_MIRROR",
            }
            record = {
                "status": "VERIFIED",
                "dataset": "eurosat",
                "archive_path": str(archive),
                "source_url": expected["url"],
                "source_classification": expected["classification"],
                "expected_sha256": expected["sha256"],
                "observed_sha256": expected["sha256"],
                "expected_size_bytes": stat.st_size,
                "observed_size_bytes": stat.st_size,
                "archive_mtime_ns": stat.st_mtime_ns,
            }
            self.assertTrue(
                _archive_verification_matches(archive, record, expected)
            )
            sidecar = archive.with_name(archive.name + ".verification.json")
            sidecar.write_text(json.dumps(record), encoding="utf-8")
            with mock.patch.dict(
                "scripts.prepare_vtab_data.VERIFIED_SOURCE_FALLBACKS",
                {"eurosat": expected},
                clear=True,
            ):
                validated = _validated_source_record(
                    get_task("eurosat"), archive
                )
            self.assertEqual(validated["mode"], "VERIFIED_LOCAL_ARCHIVE")
            archive.write_bytes(b"changed")
            self.assertFalse(
                _archive_verification_matches(archive, record, expected)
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


def _png_bytes(index: int) -> bytes:
    array = np.zeros((6, 8, 3), dtype=np.uint8)
    array[0, 0] = (index % 256, index // 256, 7)
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _synthetic_release(root: Path, tamper: str = "") -> tuple[Path, dict]:
    """Build a tiny prepared release shaped like the audited DMLab release."""

    prefix = "vtab-1k/dmlab/"
    sizes = {"train800": 800, "val200": 200, "test": 12}
    members: dict[str, bytes] = {}
    lists: dict[str, list[str]] = {}
    content_index = 0
    by_split: dict[str, list[tuple[int, int]]] = {}
    for split, count in sizes.items():
        rows = []
        for row in range(count):
            label = content_index % 6
            rows.append((content_index, label))
            content_index += 1
        by_split[split] = rows
    if tamper == "test_leak":
        by_split["test"][0] = by_split["train800"][0]
    if tamper == "bad_label":
        by_split["val200"][0] = (by_split["val200"][0][0], 6)
    for split, rows in by_split.items():
        lists[split] = []
        for row, (content, label) in enumerate(rows):
            path = f"images/{split}/{row:06d}.png"
            members[path] = _png_bytes(content)
            lists[split].append(f"{path} {label}")
    union = by_split["val200"] + by_split["train800"]
    if tamper == "broken_union":
        union[0] = (union[0][0], (union[0][1] + 1) % 6)
    lists["train800val200"] = []
    for row, (content, label) in enumerate(union):
        path = f"images/train800val200/{row:06d}.png"
        members[path] = _png_bytes(content)
        lists["train800val200"].append(f"{path} {label}")
    archive = root / "fake-release.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        payloads = dict(members)
        payloads.update(
            {f"{name}.txt": ("\n".join(rows) + "\n").encode() for name, rows in lists.items()}
        )
        for name, data in payloads.items():
            info = tarfile.TarInfo(prefix + name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    record = dict(
        PREPARED_RELEASE_SOURCES["dmlab"],
        source="test/fake-release",
        filename=archive.name,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        size_bytes=archive.stat().st_size,
        counts={"train800": 800, "val200": 200, "train800val200": 1000, "test": 12},
        image_size=[8, 6],
    )
    if tamper == "wrong_hash":
        record["sha256"] = "0" * 64
    return archive, record


SYNTHETIC_SPLIT_COUNTS = {"train": 1000, "validation": 300, "test": 12}


class PreparedReleaseTests(unittest.TestCase):
    def test_prepared_release_record_is_distinct_and_fully_pinned(self) -> None:
        record = PREPARED_RELEASE_SOURCES["dmlab"]
        self.assertEqual(set(PREPARED_RELEASE_SOURCES), {"dmlab"})
        self.assertEqual(record["classification"], PREPARED_RELEASE_MODE)
        self.assertEqual(
            PREPARED_RELEASE_MODE, "PREPARED_VTAB_RELEASE_WITH_PROVENANCE_LIMITATION"
        )
        self.assertNotEqual(record["classification"], "CHECKSUM_VERIFIED_IMMUTABLE_MIRROR")
        self.assertEqual(record["equivalence_audit"], "EQUIVALENT_WITH_PROVENANCE_LIMITATION")
        self.assertEqual(record["source"], "huggingface.co/datasets/anhth/vtab")
        self.assertEqual(record["filename"], "vtab-1k-combined.tar.gz")
        self.assertEqual(
            record["sha256"],
            "dca579dac0ac3d285ec8d898033795f2eb55fe83cbd8d0c10b074455a9d2aa1c",
        )
        self.assertEqual(record["size_bytes"], 4_399_950_016)
        self.assertEqual(record["target_tfds_builder"], get_task("dmlab").tfds_builder)
        self.assertEqual(
            record["counts"],
            {"train800": 800, "val200": 200, "train800val200": 1000, "test": 22_735},
        )
        self.assertNotEqual(record["sha256"], VERIFIED_SOURCE_FALLBACKS["dmlab"]["sha256"])
        limitations = " ".join(record["provenance_limitations"])
        self.assertIn("not byte-identical", limitations)
        self.assertIn("val200 equivalence is supported indirectly", limitations)

    def test_prepared_release_import_passes_strict_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, record = _synthetic_release(root)
            data_root = root / "data"
            with mock.patch.dict(PREPARED_RELEASE_SOURCES, {"dmlab": record}):
                result = prepare_from_prepared_release(
                    data_root, get_task("dmlab"), archive, record,
                    SYNTHETIC_SPLIT_COUNTS, "2.0.1", force=False,
                )
                self.assertEqual(result["status"], "PREPARED")
                self.assertEqual(validate_dataset(data_root, "dmlab")["status"], "PASS")
                self.assertTrue(_is_complete(data_root, get_task("dmlab")))
            task = data_root / "dmlab"
            manifest = json.loads((task / MANIFEST_NAME).read_text())
            acquisition = manifest["source_acquisition"]
            self.assertEqual(acquisition["mode"], PREPARED_RELEASE_MODE)
            self.assertIs(acquisition["byte_identical_to_historical_archive"], False)
            self.assertIs(acquisition["native_filenames_available"], False)
            self.assertEqual(acquisition["sha256"], record["sha256"])
            self.assertEqual(
                manifest["protocol"]["source_identity"], "prepared_release_member_path_v1"
            )
            plain = protocol_record(get_task("dmlab"), SYNTHETIC_SPLIT_COUNTS)
            self.assertNotEqual(manifest["protocol_fingerprint"], protocol_fingerprint(plain))
            provenance = json.loads((task / PROVENANCE_NAME).read_text())["splits"]
            first = provenance["train800"][0]
            self.assertEqual(
                first["source_id"],
                "test/fake-release:vtab-1k/dmlab/images/train800/000000.png",
            )
            self.assertEqual(first["identity_kind"], "prepared_release_member")
            self.assertIsNone(first["native_value"])
            self.assertEqual((task / first["path"]).read_bytes(), _png_bytes(0))
            self.assertEqual(
                (task / "train800val200.txt").read_text(),
                (task / "train800.txt").read_text() + (task / "val200.txt").read_text(),
            )

    def test_prepared_release_rejects_tampering(self) -> None:
        for tamper in ("wrong_hash", "test_leak", "broken_union", "bad_label"):
            with self.subTest(tamper=tamper), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                archive, record = _synthetic_release(root, tamper)
                with mock.patch.dict(PREPARED_RELEASE_SOURCES, {"dmlab": record}):
                    with self.assertRaises(RuntimeError):
                        prepare_from_prepared_release(
                            root / "data", get_task("dmlab"), archive, record,
                            SYNTHETIC_SPLIT_COUNTS, "2.0.1", force=False,
                        )

    def test_validator_rejects_unpinned_prepared_release_claims(self) -> None:
        claim = {
            "mode": PREPARED_RELEASE_MODE,
            **{key: PREPARED_RELEASE_SOURCES["dmlab"][key]
               for key in ("source", "filename", "sha256", "size_bytes")},
        }
        with self.assertRaises(ValueError):
            expected_protocol(get_task("cifar"), {"train": 50000, "test": 10000}, claim)
        with self.assertRaises(ValueError):
            expected_protocol(
                get_task("dmlab"), SYNTHETIC_SPLIT_COUNTS, dict(claim, sha256="0" * 64)
            )
        self.assertEqual(
            expected_protocol(get_task("dmlab"), SYNTHETIC_SPLIT_COUNTS),
            protocol_record(get_task("dmlab"), SYNTHETIC_SPLIT_COUNTS),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, record = _synthetic_release(root)
            data_root = root / "data"
            with mock.patch.dict(PREPARED_RELEASE_SOURCES, {"dmlab": record}):
                prepare_from_prepared_release(
                    data_root, get_task("dmlab"), archive, record,
                    SYNTHETIC_SPLIT_COUNTS, "2.0.1", force=False,
                )
                manifest_path = data_root / "dmlab" / MANIFEST_NAME
                manifest = json.loads(manifest_path.read_text())
                manifest["source_acquisition"]["sha256"] = "0" * 64
                manifest_path.write_text(json.dumps(manifest))
                report = validate_dataset(data_root, "dmlab")
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("current protocol" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
