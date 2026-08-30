# AOFT Part 1 final protocol audit

Status: `PASS`
Dimensions audited: 45

## Findings

- **F1 (CORRECTED_HYPOTHESIS)**: Table-2 group means are correctly excluded; per-task reference mappings are correct. Action: No reference-value change.
- **F2 (PASS)**: Seven structured target mappings are exact on 21 raw TFDS examples and exported labels. Action: No label-code change.
- **F3 (CORRECTED)**: Transient-best validation selection was replaced by paper-fixed epoch-100 validation selection across all 64 runnable pairs. Action: Complete: 21 legitimate selection changes recorded with zero test use.
- **F4 (CORRECTED)**: The reduced search was expanded with a frozen 44-run original-grid subset for 11 negative-gap pairs. Action: Complete: 44/44 stable, finite, test-free tuning runs validated.
- **F5 (LIMITATION)**: Released AOFT selects maximum test accuracy across epochs. Action: Do not emulate leakage.
- **F6 (CORRECTED)**: CIFAR schema-2 provenance was restored from the independently verified pixel-identical legacy proof. Action: Complete: strict validator passes; no examples or labels changed.

## Dimension comparison

| Dimension | Paper | Upstream AOFT | Our implementation | Match / difference | Effect | Required action |
|---|---|---|---|---|---|---|
| pretrained checkpoint | ViT-B/16 pretrained on ImageNet-21K | ViT-B_16.npz CLI default; no published checksum | ViT-B_16.npz SHA-256 ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d | MATCH paper/backbone; stronger local identity | Critical shared representation | KEEP; revalidate checksum |
| image resize | VTAB directly resized to 224x224 | Resize((224,224), interpolation=3) | same | MATCH | Shared preprocessing | NONE |
| resize interpolation | NOT SPECIFIED | PIL code 3 (bicubic) | same code 3 | MATCH upstream; paper underspecified | Potential small shift | KEEP upstream behavior |
| crop strategy | Direct resize; no VTAB crop stated | No crop | No crop | MATCH | Shared preprocessing | NONE |
| normalization | NOT SPECIFIED | mean/std=(0.5,0.5,0.5) | same | MATCH upstream; VPT uses ImageNet mean/std | Material shared shift possible | KEEP AOFT upstream behavior; document VPT difference |
| train augmentation | Default VTAB settings; details not enumerated | Per-dataset simple_aug random horizontal flip after resize | same flags from VTABConfig | MATCH upstream; paper partial | Dataset-shared effect | KEEP; do not infer stronger augmentation |
| validation transform | NOT SPECIFIED beyond resize | Bicubic resize, no flip, 0.5 normalization | same | MATCH upstream | Validation ranking | NONE |
| test transform | NOT SPECIFIED beyond resize | Bicubic resize, no flip, 0.5 normalization | same | MATCH upstream | Final accuracy | NONE |
| channel conversion | NOT SPECIFIED | PIL RGB | RGB PNG; dSprites binary tiled/scaled 255; SmallNORB tiled | SEMANTIC MATCH VPT/AOFT | Can destroy structured signal | KEEP; semantic audit PASS |
| training split | 1000 examples per VTAB task | train800val200 in evaluate=True mode | tune train800; final exact 800+200 union | MATCH benchmark; current adds staging | Core comparability | KEEP |
| validation split | NOT SPECIFIED | Loader supports val200; released train script does not use it | Exact VPT val200 expressions | DIFFER released AOFT; MATCH VPT | HP selection | KEEP current |
| test split | Official VTAB task test | test.txt | Pinned VPT test expressions | MATCH | Final metric | KEEP |
| number of classes | 19 canonical tasks | VTABConfig counts | Pinned registry; structured counts verified | MATCH | Critical | KEEP |
| task-specific target transformation | Task names only; formulas not printed | Pre-exported labels; formulas absent | Exact KMnP/vpt formulas and TFDS pins | MATCH historical VPT | High priority | KEEP; structured audit PASS |
| optimizer | AdamW | torch.optim.AdamW | torch.optim.AdamW | MATCH | Optimization | NONE |
| optimizer parameter groups | NOT SPECIFIED | bias/norm no decay; others decay | same for trainable parameters | MATCH upstream | Regularization | KEEP |
| learning rate | NOT SPECIFIED | Author per-dataset values | Validation-only author start plus one neighbor, expanded with a frozen original-grid subset for 11 audited negative-gap pairs | CORRECTED; validation-only expanded coverage | Likely material | COMPLETE; see scientific_tuning_plan and scientific_reselection |
| learning-rate scheduler | Cosine | timm cosine; epoch step | Cosine per optimizer step | Both cosine; granularity differs and paper underspecified | Small/moderate | DOCUMENT; no global change without paper evidence |
| warmup | NOT SPECIFIED in paper text | 10 epochs, warmup_lr=1e-7 | same duration/endpoints, per-step | MATCH upstream duration | Early optimization | KEEP |
| weight decay | NOT SPECIFIED | Author per-dataset; bias/norm zero | Validation-only candidates plus frozen expanded original-grid subset for 11 audited pairs; bias/norm zero | CORRECTED; expanded where scientifically justified | Material | COMPLETE |
| batch size | NOT SPECIFIED | Author 16/32 | Author values retained generally; batch 32 fixed for the frozen 44-run scientific expansion | MATCH upstream and audited expansion | Gradient noise | COMPLETE |
| gradient accumulation | NOT SPECIFIED | Argument says 2 but loop does not accumulate | None | EFFECTIVE MATCH | None | NONE |
| AMP behavior | NOT SPECIFIED | autocast + NativeScaler | autocast + GradScaler and finite checks | MATCH intent | Numerical variance | KEEP |
| loss function | NOT SPECIFIED | CrossEntropyLoss; no smoothing | cross_entropy; no smoothing | MATCH | Optimization | KEEP |
| dropout | NOT SPECIFIED | MLP dropout 0.1; attention 0 | same | MATCH upstream | Regularization | KEEP |
| drop_path regularization | NOT SPECIFIED | VTABConfig; linearly increasing nn.Dropout on residual branches | same behavior/values | MATCH upstream; nonstandard name | Material | KEEP semantics; search lower grid values |
| epochs | 100 | parser 100; scheduler return can include cooldown depending unpinned timm | exactly 100 | MATCH paper; upstream ambiguity | Material | KEEP paper-fixed 100 |
| classifier-head initialization | NOT SPECIFIED | zero weight/bias | same, validated | MATCH upstream | Material early training | KEEP |
| PEFT initialization | NOT fully specified | AOFT q zero; lambda normal/uniform; baselines unreleased | LoRA A random/B zero; Adapter down random/up zero; AOFT q zero | PARTIAL assumptions documented | Early optimization | KEEP absent primary contrary evidence |
| LoRA rank | Implied by Table setup | shape=8 | rank 8 | MATCH upstream/intended | Capacity | KEEP |
| LoRA scaling | NOT SPECIFIED | No vanilla release; AOFT shown | alpha=8/rank=8; unstarred no lambda | ASSUMPTION | Method-specific | KEEP intended semantics |
| adapted layers | Eq.6/figure: Wq and Wv | released code adapts Q,V,FC1,FC2 | Q,V only | MATCH paper; DIFFER release | Large effect | KEEP paper/intended semantics |
| adapter location | Intended Table-2 count supports one FFN-side; general figure also shows MHA+FFN | released file has MHA and FFN adapters | one FFN-side per block | MATCH intended; DIFFER release | Large effect | KEEP specified primary semantics |
| adapter non-linearity | Vanilla exact activation unspecified; AOFT Eq.7 linear | released AOFT linear; no vanilla release | vanilla GELU; AOFT* linear | MATCH intended interpretation | Method-specific | KEEP |
| AOFT equation | Eq.5/6/7 | released algebra differs | literal paper equations | MATCH paper; DIFFER release | Large effect | KEEP paper |
| AOFT denominator | 1+q0 | released uses factor based on (1+q0)^2+1 | 1+q0 with singularity guard | MATCH paper; DIFFER release | Material | KEEP paper |
| AOFT lambda/star semantics | Unstarred no lambda; star scales down columns | released shown variants define q_lambda | explicit unstarred LoRA+AOFT and starred Adapter+AOFT* | MATCH paper/intended | Critical identity | KEEP |
| random seed behavior | NOT SPECIFIED | seed 42 | seed 42 deterministic | MATCH upstream | Run variance | KEEP; report single-seed limitation |
| checkpoint selection | NOT SPECIFIED; 100-epoch results | evaluates test every epoch and saves max test | Tuning ranks epoch-100 validation; final reset trains exactly 100 epochs | MATCH fixed final objective and historical VPT selection semantics | Proven unstable HP selection | COMPLETE; selector corrected and 64 pairs reselected without test data |
| final retraining behavior | NOT SPECIFIED beyond 100 epochs | train1000; test every epoch | reset pretrained; train1000; test once | Current is leakage-free | Core validity | KEEP firewall |
| normalization of accuracy | Percent top-1 | top-1 percent | 100*correct/examples | MATCH | Metric scale | KEEP |
| data leakage prevention | NOT DISCUSSED | test every epoch and max-test selection | zero tuning test opens; one final open per config | INTENTIONAL DIFFERENCE | Paper-code comparability limit | KEEP firewall; document limitation |
| hyperparameter selection metric | NOT SPECIFIED | Author configs; VPT ranks final validation epoch | Epoch-100 val200 accuracy with deterministic lower-index tie break; zero test use | MATCH fixed final objective and historical VPT | Material for KITTI/CLEVR | COMPLETE |
| final seed count | NOT SPECIFIED | one seed 42 | one seed 42 | MATCH upstream; differs VPT five-run workflow | Variance | REPORT; no test-driven seed choice |
| CIFAR source identity | CIFAR-100 VTAB | pre-exported list | Schema-2 manifest/provenance materialized from the pixel-identical legacy proof; examples and labels unchanged | CONTENT AND PINNED METADATA MATCH | Auditability only | COMPLETE; strict validator PASS |

## Correction evidence

- New scientific tuning: 44 / 44 valid.
- Runnable pairs reselected using epoch-100 validation only: 64.
- Hyperparameter selections changed: 21.
- Test data used for selection: no.
- Structured target audit: PASS (7 tasks, 21 raw examples).
- CIFAR examples or labels changed: no.

## Source scope

Primary paper and repository sources are listed in `final_protocol_audit.json`. Passing implementation tests are not treated as proof of paper equivalence.
