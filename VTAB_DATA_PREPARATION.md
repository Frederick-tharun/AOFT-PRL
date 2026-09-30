# VTAB-1k Data Preparation Protocol

This repository uses the AOFT/VPT image-list layout, but the dataset versions,
task definitions, and 800/200 selections below come from the official VPT and
Google VTAB/task_adaptation sources. They are not attributed to AOFT.

## Authoritative pins

- VPT: <https://github.com/KMnP/vpt>, commit
  `4410440ec1b489f24f66b9fad3d9b10ff3443567`.
- Google VTAB/task_adaptation: <https://github.com/google-research/task_adaptation>,
  commit `d7630d3c43ba052b5a35546b312d9454a9f2c96b`.
- VPT runtime provenance: `tfds-nightly 4.4.0.dev202201080107` (reported by
  VPT as `4.4.0+nightly`).
- The verified historical environment uses Python 3.7.12 and the exact nightly
  above. VPT's setup installed unversioned `tensorflow`; it did not publish a
  TensorFlow pin. CPU TensorFlow 2.7.4 is therefore an explicit, era-compatible
  reproduction choice inferred from the nightly date, not an attributed VPT
  pin.
- The Python 3.12 / TFDS 4.9.7 environment and its existing CIFAR export are
  retained as comparison evidence. Final scale-up must use the historical
  environment because current TFDS cannot construct every pinned builder.
  No builder is silently upgraded.

## Pinned tasks

| Repository task | Official VPT task/source | TFDS version | Classes |
|---|---|---:|---:|
| `caltech101` | Caltech101 | 3.0.1 | 102 |
| `cifar` | CIFAR-100 | 3.0.2 | 100 |
| `dtd` | DTD | 3.0.1 | 47 |
| `oxford_flowers102` | Oxford Flowers 102 | 2.1.1 | 102 |
| `oxford_iiit_pet` | Oxford-IIIT Pet | 3.2.0 | 37 |
| `svhn` | SVHN Cropped | 3.0.0 | 10 |
| `sun397` | SUN397 `tfds` config | 4.0.0 | 397 |
| `patch_camelyon` | Patch Camelyon | 2.0.0 | 2 |
| `eurosat` | EuroSAT `rgb` config | 2.0.0 | 10 |
| `resisc45` | RESISC45 | 3.0.0 | 45 |
| `diabetic_retinopathy` | Retinopathy `btgraham-300` | 3.0.0 | 5 |
| `clevr_count` | CLEVR `count_all` | 3.1.0 | 8 |
| `clevr_dist` | CLEVR `closest_object_distance` | 3.1.0 | 6 |
| `dmlab` | DMLab | 2.0.1 | 6 |
| `kitti` | KITTI `closest_vehicle_distance` | 3.2.0 | 4 |
| `dsprites_loc` | dSprites `label_x_position`, 16 bins | 2.0.0 | 16 |
| `dsprites_ori` | dSprites `label_orientation`, 16 bins | 2.0.0 | 16 |
| `smallnorb_azi` | SmallNORB `label_azimuth` | 2.0.0 | 18 |
| `smallnorb_ele` | SmallNORB `label_elevation` | 2.0.0 | 9 |

## Special handling

- CIFAR, Caltech101, CLEVR, Oxford-IIIT Pet, and SVHN use the deterministic
  TFDS order and the exact percentage boundary encoded by VPT. CIFAR is
  `train[:800]` plus `train[45000:45200]`; no new random split is generated.
- SUN397 uses the `tfds` config. Future preparation must exclude only VPT's
  documented undecodable source
  `t/track/outdoor/sun_aophkoiosslinihb.jpg`, log that exact exclusion, and
  record it in the manifest/fingerprint. Broad `ignore_errors=True` is
  forbidden; every other decoding failure remains fatal.
- KITTI is pinned to 3.2.0, correcting the older task_adaptation pin. Its label
  is the official four-bin closest-vehicle-distance transformation.
- SVHN uses only the official train and test splits, not `extra`.
- dSprites images use the exact VPT transform: tile the one binary channel to
  RGB and multiply uint8 values {0,1} to {0,255}. Location and orientation
  labels use the official 16-bin floor divisions; their image store is shared.
- SmallNORB images are expanded to RGB. Azimuth/elevation tasks share images;
  validation is `test[:200]` and benchmark test is `test[50%:]`.
- CLEVR count subtracts three from object count; distance uses the official
  `[0, 8, 8.5, 9, 9.5, 10, 100]` thresholds. Both tasks share images.
- DMLab, Patch Camelyon, Flowers, DTD, SUN397, and KITTI take 800 from train
  and 200 from validation. EuroSAT uses the official deterministic 60/20/20
  partition of its single split.
- Diabetic Retinopathy and RESISC45 require manual source acquisition. The
  preparation tool refuses to bypass those requirements.

## Storage audit and selected roots

Audit date: 2026-08-21.

- Home: 49.6 GB used, 104.9 GB soft quota, 209.7 GB hard quota.
- Local scratch: 942.4 MB used, 62.9 GB soft quota, 125.8 GB hard quota.
- Vault path advertised by the environment was not provisioned for this account.
- User work allocation: `/home/woody/rlvl/rlvl177v`, 1 TB soft quota,
  essentially empty. NHR@FAU documents `$WORK` as account-lifetime storage with
  no backup.

Selected locations:

```text
data root:   /home/woody/rlvl/rlvl177v/datasets/vtab
source root: /home/woody/rlvl/rlvl177v/datasets/vtab_sources
```

The Git repository contains only code, metadata, documentation, and list files
created outside Git. Raw datasets and exported images remain under `$WORK`.

## Dedicated CPU environment

The data environment is separate from the PyTorch `.venv`:

```text
.vtab-data-venv
Python                    3.12.3
tensorflow-cpu            2.18.1
tensorflow-datasets       4.9.7
tensorflow-metadata       1.16.1
Pillow                    11.1.0
SciPy                     1.15.1
opencv-python-headless    4.11.0.86
importlib-resources       6.5.2
GPU devices visible       []
```

All resolved packages are recorded in `requirements-vtab-data-lock.txt` and
are intentionally not added to the PyTorch lock.

## Commands

The commands use the `AOFT_DATA_ROOT` and `AOFT_SOURCE_ROOT` variables
described in the README. Export them first; on NHR@FAU they correspond to the
locations above:

```bash
export AOFT_DATA_ROOT=/path/to/datasets/vtab
export AOFT_SOURCE_ROOT=/path/to/datasets/vtab_sources
```

Dry run:

```bash
.vtab-data-venv/bin/python scripts/prepare_vtab_data.py \
  --dataset cifar \
  --data-root "$AOFT_DATA_ROOT" \
  --source-root "$AOFT_SOURCE_ROOT" \
  --dry-run
```

Prepare CIFAR only:

```bash
TF_CPP_MIN_LOG_LEVEL=2 .vtab-data-venv/bin/python scripts/prepare_vtab_data.py \
  --dataset cifar \
  --data-root "$AOFT_DATA_ROOT" \
  --source-root "$AOFT_SOURCE_ROOT"
```

Validate and write a machine-readable report:

```bash
.vtab-data-venv/bin/python scripts/validate_vtab_data.py \
  --dataset cifar \
  --data-root "$AOFT_DATA_ROOT" \
  --json-report "$AOFT_DATA_ROOT"/cifar/validation_report.json
```

The exporter is resumable: an existing valid export with a matching manifest is
skipped. Partial/incompatible exports fail unless `--force` is explicit. Even
with `--force`, only known outputs are overwritten; directories are never
recursively deleted.

## CIFAR proof of pipeline

The single authorized proof run completed on 2026-08-21 using
`cifar100:3.0.2` and the exact split expressions recorded in its preparation
manifest:

| List | Entries |
|---|---:|
| `train800.txt` | 800 |
| `val200.txt` | 200 |
| `train800val200.txt` | 1,000 |
| `test.txt` | 10,000 |

The strict validator reported PASS with labels 0--99, all 100 classes present,
11,000 unique images, no split overlap, no duplicate paths, and no warnings.
The exported task consumes 44 MiB. The prepared TFDS records consume 133 MiB;
the retained download/extraction cache consumes 337 MiB. Re-running the exact
preparation command returned `SKIPPED_VALID`, proving idempotent reuse.

The unmodified AOFT `ImageFilelist` class loaded all four lists. Every sampled
tensor had shape `[3, 224, 224]`, labels were Python integers in range, and a
CPU `DataLoader` with `num_workers=0` produced a `[4, 3, 224, 224]` batch.

## Full-suite storage estimate

This is a planning envelope, not a claim that the other tasks were prepared.
TFDS metadata for the pinned automatic sources totals approximately 80--85 GiB
of compressed downloads (dominated by SUN397 36.41 GiB, CLEVR 17.72 GiB,
KITTI 11.71 GiB, and Patch Camelyon 7.48 GiB). CIFAR retained about 2.9 times
its published download size when download, extracted-cache, and prepared-record
copies coexisted. Because this ratio is format-dependent, the plan uses
separate conservative ranges rather than applying it blindly:

- automatic raw/download, extraction cache, and TFDS records: 220--260 GiB;
- repository-facing PNG exports for the selected 1,000 plus test images:
  35--70 GiB, allowing separately for high-resolution Flowers, Pets, SUN,
  CLEVR, DMLab, and KITTI rather than extrapolating from 32-pixel CIFAR;
- automatic-dataset peak with temporary duplication: 300--350 GiB;
- manual datasets: RESISC45 has a 407.97 MiB prepared TFDS representation;
  Retinopathy `btgraham-300` has a 3.65 GiB prepared representation but its
  manually acquired high-resolution Kaggle source and conversion workspace
  warrant an additional 100--180 GiB conservative allowance;
- conservative complete 19-task peak: 400--550 GiB.

The selected 1 TiB `$WORK` allocation can hold that envelope with substantial
headroom. The 60 GiB scratch and roughly 50 GiB remaining home soft quota
cannot. Data should be staged one source at a time if real measurements exceed
the envelope; manual source archives must not be duplicated unnecessarily.

## Controlled scale-up gate

Do not scale with TFDS 4.9.7. The historical environment constructs all 14
automatic pinned source builders exactly and the CIFAR/Caltech controlled proofs
pass. This verifies the environment gate, but does not itself authorize dataset
scale-up. RESISC45 and diabetic retinopathy remain manual. SUN397 must not be
prepared until the one-file exclusion policy above is implemented and tested.

## Preparation schema and provenance

Preparation schema version 2 stores a canonical JSON protocol and its SHA-256
fingerprint. The fingerprint covers the schema version, repository task, exact
builder/version, VPT and task_adaptation commits, split scheme and resolved
expressions, label transform, image preprocessing, source-identity policy,
class count, and deterministic source exclusions.

The AOFT list files remain unchanged. Each export additionally contains
`source_provenance.json` with one record per list entry: exported path, label,
stable source ID, absolute TFDS base-split position, and any native key/value.
Unique native IDs are preferred. Caltech's `image/file_name` is only a basename
and repeats across classes, so its source ID is label-scoped; the raw basename is
retained for release checks. If no usable native ID exists, identity is the TFDS
base split plus absolute source index. The validator checks disjointness of
train/validation/test identities and requires train800val200 to be exactly the
source-ID/label multiset union.

A manifest is reusable only when its protocol record and fingerprint equal the
current implementation. Validation also checks 800/200/1000 and the manifest's
full test count, so a stale protocol or truncated test list cannot be skipped as
valid.

## Verified legacy CPU environment

The isolated environment is outside the repository and does not alter
`.venv` or `.vtab-data-venv`:

```text
environment                 /home/woody/rlvl/rlvl177v/envs/vtab-legacy
Python                      3.7.12
tensorflow-cpu              2.7.4
tfds-nightly                4.4.0.dev202201080107
reported TFDS version       4.4.0+nightly
numpy                       1.21.6
scipy                       1.7.3
protobuf                    3.19.6
Pillow                      9.5.0
GPU devices visible         []
legacy proof root           /home/woody/rlvl/rlvl177v/datasets/vtab_legacy_proof
legacy TFDS/source root     /home/woody/rlvl/rlvl177v/datasets/vtab_sources_legacy
```

The full pip lock is `requirements-vtab-legacy-lock.txt`. TensorFlow 2.7.4 is
the tested reproduction choice; VPT did not pin it.

SciPy 1.7.3 is required by the historical Oxford Flowers 102 builder for
`scipy.io.loadmat`. The builder preflight imports `scipy.io`, and B3 checks the
exact SciPy version before beginning any dataset preparation.

Construction-only preflight (no `download_and_prepare`) passed exact version
resolution and required exporter features for every automatic source:

| Builder | Result |
|---|---|
| `caltech101:3.0.1` | PASS |
| `cifar100:3.0.2` | PASS |
| `dtd:3.0.1` | PASS |
| `oxford_flowers102:2.1.1` | PASS |
| `oxford_iiit_pet:3.2.0` | PASS |
| `svhn_cropped:3.0.0` | PASS |
| `sun397/tfds:4.0.0` | PASS |
| `patch_camelyon:2.0.0` | PASS |
| `eurosat/rgb:2.0.0` | PASS |
| `clevr:3.1.0` | PASS |
| `dmlab:2.0.1` | PASS |
| `kitti:3.2.0` | PASS |
| `dsprites:2.0.0` | PASS |
| `smallnorb:2.0.0` | PASS |

The machine-readable report is `results/vtab/legacy_builder_preflight.json`.

## Controlled historical proofs

Only CIFAR-100 and Caltech101 were prepared. Both strict validations pass:

| Task | train800 | val200 | train800val200 | test |
|---|---:|---:|---:|---:|
| CIFAR-100 3.0.2 | 800 | 200 | 1,000 | 10,000 |
| Caltech101 3.0.1 | 800 | 200 | 1,000 | 6,084 |

The historical Caltech builder's Google Drive object now returns HTTP 404.
The official CaltechDATA `caltech-101.zip` bundle was used instead. Its inner
`101_ObjectCategories.tar.gz` is 131,740,031 bytes with SHA-256
`af6ece2f339791ca20f855943d8b55dd60892c0a25105fcd631ee3d6430f9926`,
exactly matching the checksum and size bundled with TFDS 3.0.1. No builder code
or version was changed.

The unmodified AOFT `ImageFilelist` loaded all four Caltech lists with lengths
800/200/1000/6084. Labels are Python integers and a representative transformed
tensor is `[3, 224, 224]`.

The existing modern CIFAR proof and new legacy proof are identical for resolved
split expressions and, for every split, ordered counts, labels, stable source
IDs, and decoded RGB pixel SHA-256 sequences. This demonstrates CIFAR
invariance only; it is not generalized to other tasks. Evidence is in
`results/vtab/cifar_modern_vs_legacy.json`.

## VPT split-release cross-check

VPT commit `4410440...` references first-party Google Drive and Box releases
of `vtab_trainval_splits.json`. Both first-party URLs returned HTTP 404 on
2026-08-23. No first-party file was therefore claimed as downloaded. As
secondary evidence, copies in two independent VPT-derived repositories were
byte-identical with SHA-256
`812741d9e08941c675b1254af16822f3b6d86723afa85d450b06429d45b3d925`.

For CIFAR, the released train-800 ID multiset equals the proof (order differs
because VPT shuffles the training loader); validation-200 IDs match in order and
as a set. For Caltech, the release contains only repeated basenames such as
`image_0001.jpg`, without class/path information. Those values are not usable
as unique identifiers, so no mapping was invented and no Caltech pass/fail is
claimed from that file. VPT also explicitly provides no stable split IDs for
dSprites, SmallNORB, or SVHN.


## Test-set policy

`test.txt` is used only once after the tune-stage choices are frozen. It must
not select epochs, checkpoints, learning rates, weight decay, seeds, or methods.
Tune-stage model selection uses only `train800.txt` and `val200.txt`; final
training uses `train800val200.txt`.

<!-- B3_BATCH1_START -->
## B3 Batch 1

Completed on `2026-08-24T10:53:27.561053+00:00` on Slurm compute node `tg081` using the verified legacy environment with TensorFlow GPU visibility disabled.

| Task | TFDS version | train800 | val200 | train800val200 | test | Provenance identity | Added storage |
|---|---:|---:|---:|---:|---:|---|---:|
| `dtd` | `3.0.1` | 800 | 200 | 1000 | 1880 | native_identifier:file_name | 0.00 B |
| `oxford_flowers102` | `2.1.1` | 800 | 200 | 1000 | 6149 | native_identifier:file_name | 3.06 GiB |
| `oxford_iiit_pet` | `3.2.0` | 800 | 200 | 1000 | 3669 | native_identifier:file_name | 3.63 GiB |
| `svhn` | `3.0.0` | 800 | 200 | 1000 | 26032 | base_split:absolute_index | 2.60 GiB |

Every task passed strict validation, the unmodified AOFT `ImageFilelist`
check, CPU `[4, 3, 224, 224]` DataLoader checks for all four lists, and
an identical second preparation invocation returned `SKIPPED_VALID`.
SVHN used only `train` and `test`; `extra` was not selected.
<!-- B3_BATCH1_END -->

## Final status: remaining three datasets

All 19/19 VTAB-1k datasets are now prepared and pass strict validation
(including the AOFT `ImageFilelist` loader check and the idempotent second
preparation run). The last three were completed as follows. Per-dataset
evidence is in `results/part1/data_validation/<dataset>.json`, and the
preparation manifests are preserved in `results/part1/dataset_manifests/`.

| Dataset | Builder / target | Classes | train800 | val200 | train800val200 | test | Strict validation |
|---|---|---:|---:|---:|---:|---:|---|
| `resisc45` | `resisc45:3.0.0` | 45 | 800 | 200 | 1,000 | 6,300 | PASS |
| `diabetic_retinopathy` | `diabetic_retinopathy_detection/btgraham-300:3.0.0` | 5 | 800 | 200 | 1,000 | 42,670 | PASS |
| `dmlab` | `dmlab:2.0.1` | 6 | 800 | 200 | 1,000 | 22,735 | PASS |

- **RESISC45:** official NWPU-RESISC45 archive (45 class folders, 31,500 JPEG
  source images), extracted unmodified into the TFDS manual directory.
- **Diabetic Retinopathy:** Kaggle `diabetic-retinopathy-detection`
  competition data; acquisition requires a Kaggle account and acceptance of the
  competition rules. The multi-part `train.zip`/`test.zip` archives were
  reassembled and extracted with `trainLabels.csv` and the `sample/` images
  into the TFDS manual directory.
- **DMLab:** the historical `dmlab.tar.gz` (3,017,022,789 bytes, SHA-256
  `638b18fa69a5d61bbc310cd0b87ac603a39f41de0fdb07b6e77de274a24480a4`) is no
  longer accessible. The final source is the pinned prepared VTAB release
  `anhth/vtab` (`vtab-1k-combined.tar.gz`, 4,399,950,016 bytes, SHA-256
  `dca579dac0ac3d285ec8d898033795f2eb55fe83cbd8d0c10b074455a9d2aa1c`),
  classified `EQUIVALENT_WITH_PROVENANCE_LIMITATION`. It is not byte-identical
  to the historical archive, its images are JPEG re-encodings, and the
  original TFDS filenames are lost, so provenance identities are release
  member paths. `train800` and `test` were independently cross-checked
  image-by-image and label-by-label against `clip-benchmark/wds_vtab-dmlab`;
  `val200` is supported only indirectly, because the release's split generator
  reproduces seven independently prepared tasks exactly.
