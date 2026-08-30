# Final targeted Table-2 root-cause audit

## Outcome

The before and after result tables are identical: 51/64 runnable cells are within five percentage points, mean absolute gap is 3.3738161519491787, median is 2.0044794347237627, and maximum is 19.09. No new test access or GPU run was made.

This is a scientific stopping point, not a tuning failure. The remaining references combine results from mutually different public implementations and test-selection procedures. There is no public, leakage-free protocol that uniquely identifies replacements for the 13 cells.

## CIFAR shared-protocol forensics

- Dataset identity is exact: CIFAR-100 (`cifar100:3.0.2`), 100 classes, train800, val200, their 1,000-example union, and test. Active and legacy exports have identical labels, source identities, and image hashes on every split (`results/vtab/cifar_modern_vs_legacy.json`). CIFAR-10 and split corruption are ruled out.
- Our preprocessing exactly matches released AOFT preprocessing on 10/10 deterministic CIFAR images. V-PETL differs because it uses default resize interpolation plus ImageNet normalization; historical VPT differs again because it resizes the short side to 256 and center-crops 224.
- The paper's vanilla Adapter and LoRA row values exactly match V-PETL's published table. V-PETL differs in preprocessing, stochastic depth, classifier and PEFT initialization, label smoothing, scheduler details, and per-dataset hyperparameters.
- V-PETL's released evaluation path trains on train800val200 and repeatedly evaluates test, retaining maximum test accuracy. Exact replay is prohibited. A val200-selected variant would not reproduce the published protocol.
- For AOFT variants, our clean implementation follows the printed equations and Table-2 method names, while the public AOFT model code uses a squared denominator, always has lambda, changes additional matrices/locations, and its training loop also retains maximum test accuracy. The paper's Table 2 and appendix placement ablation do not uniquely map the released variants to the reported rows.

Therefore all four positive CIFAR gaps are explained by mixed table provenance plus implementation/selection non-equivalence, not CIFAR-10, wrong class count, corrupt VTAB lists, or a legitimate reason to tune toward worse test accuracy.

## Structured-task semantics

The raw-target audit joins 50 examples per affected task to legacy TFDS and independently applies the VPT transformation. All 250/250 tuples match `VPT target == our target == exported class ID`. Full train800, val200, train800val200, and test class distributions are recorded in `structured_semantics_audit.json`. Dataset-label errors are ruled out.

The remaining vanilla structured gaps inherit the V-PETL provenance/implementation mismatch. The two Adapter+AOFT* structured gaps remain method-definition ambiguity: the clean Table-2 interpretation and released AOFT implementation are not numerically equivalent, and the public material does not identify which executable variant produced each printed cell.

## Per-cell classification

Classification priority follows the requested A/B/C/D/E scheme. Multiple letters are retained where the evidence supports both; the first is dominant.

| Dataset / method | Gap | Classification | Evidence-backed disposition |
|---|---:|---|---|
| CIFAR / LoRA | +19.09 | A, B | V-PETL row provenance; different pipeline/initialization; published selection leaks test. |
| CIFAR / Adapter | +16.66 | A, B | V-PETL row provenance; different pipeline/initialization; published selection leaks test. |
| CIFAR / LoRA+AOFT | +11.37 | B, E | Clean Eq. 5 and released author code are non-equivalent; row mapping and leakage-free selection are unresolved. |
| CIFAR / Adapter+AOFT* | +10.68 | B, E | Clean one-FFN interpretation differs from released two-location/extra-normalization code; row mapping unresolved. |
| CLEVR Count / Adapter+AOFT* | +10.5867 | B, E | Labels exact; released implementation does not uniquely identify Table-2 variant. |
| dSprites Location / LoRA | +9.9757 | A, B | Labels exact; vanilla reference comes from V-PETL protocol. |
| CLEVR Distance / Adapter | +7.4867 | A, B | Labels exact; vanilla reference comes from V-PETL protocol. |
| SmallNORB Elevation / LoRA | +7.3827 | A, B | Labels exact; vanilla reference comes from V-PETL protocol. |
| CLEVR Distance / LoRA | +7.0067 | A, B | Labels exact; vanilla reference comes from V-PETL protocol. |
| dSprites Location / Adapter | +6.1692 | A, B | Labels exact; vanilla reference comes from V-PETL protocol. |
| CLEVR Distance / Adapter+AOFT* | +6.1667 | B, E | Labels exact; released implementation does not uniquely identify Table-2 variant. |
| CLEVR Count / LoRA | +6.02 | A, B | Labels exact; vanilla reference comes from V-PETL protocol. |
| dSprites Orientation / Adapter | +5.8769 | A, B | Labels exact; vanilla reference comes from V-PETL protocol. |

## Excluded hypotheses and actions

- C, insufficient validation search: not dominant. Exact public per-dataset commands were recovered; earlier validation-only expansion is preserved. The paper's appendix grid conflicts with both public repositories and has no documented Cartesian procedure.
- D, stochastic variance: not tested. A seed study is not interpretable until protocol and method are identified, and choosing seeds by closeness to test would be invalid.
- No model change was made. Replacing printed Eq. 5 with the released squared-denominator code or changing adapter placement would choose one undocumented interpretation and would affect already-passing cells.
- No preprocessing change was made. Current preprocessing is exactly the released AOFT pipeline; switching all rows to V-PETL would incorrectly alter AOFT rows and the 51 already-passing cells.
- No canonical package was regenerated because no corrected final run exists. Historical and canonical results remain intact.
