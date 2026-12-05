# Same Mammogram, Different Marker
<img width="776" height="93" alt="image" src="https://github.com/user-attachments/assets/c09119c6-e78e-48a7-9873-86191ef5cee8" />


Exploratory mammography AI reliability study using marker redraws, matched sham edits, and participant-disjoint evaluation on CBIS-DDSM.

![Study](https://img.shields.io/badge/Study-Exploratory-orange)
![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![Dataset](https://img.shields.io/badge/Dataset-CBIS--DDSM-blue)
![License](https://img.shields.io/badge/Code%20License-MIT-green)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/Mehedi16009/Breast_cancer_mammo_marker_audit)

## Research question

For the same mammogram, does replacing a readable laterality/view marker with a standardized redraw change a malignancy model's score beyond a matched off-tissue sham edit?

## Aggregate result

![Signed and absolute held-out score changes](results/aggregate/figures/heldout_endpoint_audit.png)

*78 confirmed includes. Left: signed mean marker-redraw-minus-sham probability difference and participant-bootstrap 95% interval. Right: absolute score movements and their paired contrast. Absolute summaries were added after held-out results were examined and are descriptive.*

## Current findings, scope, and uncertainty

The held-out selection contained 349 participants: 78 confirmed includes, 228 excludes, and 43 unresolved/pending. The confirmed cohort had 56 non-malignant and 22 malignant participants. The frozen target was 171 total participants with at least 30 per class. Even if all pending participants qualified, the maximum would be 121, still 50 short. The feasibility gate failed, so all held-out findings are exploratory. Pending and excluded cases were not scored.

The development ResNet-18 had validation AUROC 0.647. Its validation-selected threshold was 0.580606 and was locked before held-out inference. Held-out AUROCs were 0.589 for original images, 0.605 for marker redraws, and 0.585 for matched shams. Original-image discrimination was modest in this small cohort.

The evaluation implementation reported the signed mean `p(marker redraw) - p(sham)` as its primary contrast: **0.00731** (95% participant t interval −0.00403 to 0.01865; participant-bootstrap interval −0.00319 to 0.01899). Both intervals include zero. Protocol v1 did not explicitly choose between a signed and absolute marker-versus-sham endpoint, and the saved materials do not provide a separate time-stamped preregistration of that choice. The signed contrast is implementation-defined rather than an endpoint choice explicitly stated in the frozen text.

After held-out results were examined, an absolute-change audit was added. Mean `|p(marker redraw) - p(sham)|` was 0.03344; mean absolute movement from original was 0.03312 for marker redraw and 0.00686 for sham. These post-hoc summaries discard direction, have no multiplicity adjustment, and do not replace the signed contrast. Marker-removal and consistency-training comparisons were not completed.

## CLAHE and digital-rotation extension

Completed on the frozen **244-person validation cohort** (125 non-malignant, 119 malignant), not on a new test cohort. The extension evaluates the exact locked Stage 3 ResNet-18 (seed 20261105, SHA256 `2d6f…9ee5`) and standard SimSiam-fine-tuned ResNet-18 (seed 20261110, SHA256 `eb55…70d4`). A newer seed-20261110 scratch checkpoint (`21bb…7178`) was not scored in Stage 6.

The primary movement references are CLAHE and padded 0° vs original, and ±5° rotations vs padded 0°. The zero-angle padded condition changed predictions substantially: 14.24 pp / 17.54 pp mean absolute movement and 31.6% / 40.6% decision flips for the two models. It changes canvas, scale, margins, and interpolation; it is not a neutral identity transformation. Thus the ±5° results are incremental to this altered geometry. Direct comparisons with original images remain in the detailed tables.

![CLAHE and rotation validation comparison](results/aggregate/figures/clahe_rotation_validation_comparison.png)

All comparisons use the same 244 participants. Cross-model differences and their confidence intervals are paired by participant. SimSiam had lower mean absolute movement than the locked model by 0.95 pp for CLAHE and by 6.51/6.70 pp for −5°/+5° rotations relative to padded 0°. However, paired AUROC-difference intervals cross zero for CLAHE and both rotations. No noninferiority margin was prespecified, so no discrimination-preservation claim is made. These validation-reuse results are exploratory.

See [`docs/contrast_rotation_extension.md`](docs/contrast_rotation_extension.md) for both models × all five conditions, direct-original movement and AUROC effects, paired cross-model tables, exact hashes/thresholds, and commands. [`results/aggregate/final_report.md`](results/aggregate/final_report.md) combines the extension with the original 78-person held-out marker audit. `src/stage6_audit_predictions.py` reconciles saved predictions with the saved aggregates and generates the paired tables/figure.

Exact reproduction requires private local CBIS-DDSM JPEGs, the frozen manifest and 244-person cohort provenance, the Stage 3 and SimSiam checkpoints/reports, and saved per-participant predictions/run aggregates. These private files are intentionally not published. The pending 15-pair Marker-Aware pilot is separate from this completed extension; independent human confirmation remains outstanding and the original 97-pair gate is unmet. Marker-removal and consistency-training comparisons remain unrun.


## Installation and tested environment

The saved project environment was macOS 15.2, Apple Silicon, Python 3.12.4. The pinned direct dependencies are in `requirements.txt`; `requirements-lock.txt` records the full installed package set from that environment. A clean temporary environment installed `requirements.txt` successfully, passed `pip check`, and ran the synthetic smoke test.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

For the exact full package versions from the recorded environment, install `requirements-lock.txt` instead of the direct requirements file. PyTorch device availability depends on the local platform; the reported model comparison ran on CPU.

## Quick start: synthetic smoke test

```bash
.venv/bin/python examples/synthetic_smoke_test.py
```

This generates a temporary synthetic JPEG, synthetic review row, and synthetic manifest, then runs the development review validator. It checks project imports, CSV parsing, image loading, marker text checks, conservative mask checks, and validator output. It uses no CBIS-DDSM data and does not train a model or validate the held-out study.

## Real-data preparation

Prepare a local CBIS-DDSM export containing the four case-description CSV files, `dicom_info.csv`, and the matching full-image JPEG files under `csv/` and `jpeg/`. A raw TCIA DICOM download alone is not the format these scripts consume. Dataset acquisition, expected layout, licensing, read-only handling, and visual-review instructions are in [docs/data_preparation.md](docs/data_preparation.md). The frozen specification is in [docs/protocol_lock_v1.md](docs/protocol_lock_v1.md) and [configs/protocol_lock_v1.json](configs/protocol_lock_v1.json); the implementation and endpoint audit are in [docs/analysis_protocol.md](docs/analysis_protocol.md) and [docs/analysis_audit.md](docs/analysis_audit.md). Edit the paths in [configs/example.yaml](configs/example.yaml) and pass the same values through the scripts' CLI options; the YAML is a path template and is not auto-loaded.

## Reproduction commands, in execution order

Run from the repository root. Replace `/path/to/CBIS-DDSM/archive` with your local export. Keep generated manifests, review annotations, images, and checkpoints under ignored `runs/` directories. The completed study's individual review annotations and model checkpoint are not included, so the commands below define the workflow but cannot regenerate the exact completed cohort without those local files.

### 1. Build the participant-disjoint cohort

```bash
DATA_ROOT=/path/to/CBIS-DDSM/archive

.venv/bin/python src/stage1_freeze.py \
  --data-root "$DATA_ROOT" \
  --output-dir runs/stage1 \
  --seed 42 \
  --validation-fraction 0.20
```

The optional `--prior-manifest` can validate and reuse a matching local crosswalk. When omitted, Stage 1 rebuilds the mapping from the supplied archive. The source study's prior crosswalk is not included.

### 2. Create the held-out review inventory

Use a fresh output directory. This writes a participant-level review table and image-only proposals; it does not decide eligibility.

```bash
.venv/bin/python src/stage2_test_eligibility_audit.py \
  --data-root "$DATA_ROOT" \
  --manifest runs/stage1/frozen_image_manifest.csv \
  --protocol-lock configs/protocol_lock_v1.json \
  --output-dir runs/stage2/heldout_eligibility_v1
```

### 3. Review markers and record decisions

Render an image-first batch with expected side/view hidden. Repeat with each next start position until all selected cases have been reviewed. Save visual notes before consulting any permitted metadata.

```bash
.venv/bin/python src/stage2_render_blinded_batch.py \
  --data-root "$DATA_ROOT" \
  --candidate-csv runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv \
  --output-dir runs/stage2/heldout_eligibility_v1/blinded_review_images \
  --start <first_audit_id> \
  --count 12 \
  --hide-expected
```

After creating a decision JSON from the review, merge it without replacing untouched pending decisions:

```bash
.venv/bin/python src/stage2_record_heldout_reviews.py \
  --review-csv runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv \
  --decisions-json runs/stage2/heldout_eligibility_v1/decision_batches/<batch_decisions>.json \
  --snapshot-tag <unique_batch_name>
```

For each possible include, run the edit check with reviewer-approved native-image boxes, inspect all generated images and reports, and retain the evidence locally:

```bash
.venv/bin/python src/stage2_test_candidate_edit_check.py \
  --data-root "$DATA_ROOT" \
  --candidate-csv runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv \
  --audit-id <audit_id> \
  --marker-text '<reviewed side and view>' \
  --marker-box <x0,y0,x1,y1> \
  --sham-box <x0,y0,x1,y1>
```

### 4. Validate confirmed eligibility, preserving pending status

```bash
.venv/bin/python src/stage2_validate_heldout_eligibility.py \
  --data-root "$DATA_ROOT" \
  --review-csv runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv \
  --manifest runs/stage1/frozen_image_manifest.csv \
  --protocol-lock configs/protocol_lock_v1.json \
  --output-dir runs/stage2/heldout_eligibility_v1/validation
```

This validator accepts a partial review, validates each confirmed include, and reports unresolved cases as pending. The older `stage2_validate_review.py` is for a completed development review sample, not the held-out cohort.

### 5. Run the development training pilot

```bash
.venv/bin/python src/stage3_train_dev_pilot.py \
  --data-root "$DATA_ROOT" \
  --manifest runs/stage1/frozen_image_manifest.csv \
  --output-dir runs/stage3/development_pilot \
  --max-train-examples 128 \
  --max-val-examples 64 \
  --batch-size 8 \
  --seed 20261105 \
  --device cpu
```

The pilot is a timing and compute smoke run only. It does not choose a final model.

### 6. Compare development models and lock the primary model

```bash
.venv/bin/python src/stage3_compare_models.py \
  --data-root "$DATA_ROOT" \
  --manifest runs/stage1/frozen_image_manifest.csv \
  --output-dir runs/stage3/model_comparisons \
  --epochs 5 \
  --batch-size 32 \
  --seed 20261105 \
  --device cpu
```

The saved CPU comparison took about 24 minutes. It compares a pixel logistic baseline, compact CNN, and from-scratch ResNet-18 using train and validation data only.

### 7. Run the exploratory held-out evaluation

This requires the validated local review directory, all per-case edit-check evidence and variants, and the locked model/checkpoint produced in the prior stages.

```bash
MPLBACKEND=Agg .venv/bin/python src/stage4_locked_evaluation.py \
  --data-root "$DATA_ROOT" \
  --review-dir runs/stage2/heldout_eligibility_v1 \
  --validation-dir runs/stage2/heldout_eligibility_v1/validation \
  --model-dir runs/stage3/model_comparisons \
  --output-dir runs/stage4/locked_evaluation \
  --aggregate-dir results/aggregate \
  --bootstrap-replicates 20000 \
  --bootstrap-seed 20261105 \
  --device cpu
```

### 8. Rebuild the endpoint audit, aggregate tables, and figures

The endpoint audit needs the local participant-level prediction CSV. It writes only aggregate values. The full evaluation command above regenerates the original aggregate tables; the figure script rebuilds all publication figures from aggregate CSVs only.

```bash
.venv/bin/python src/audit_endpoints.py \
  --predictions runs/stage4/locked_evaluation/participant_predictions_local.csv \
  --output-csv results/aggregate/endpoint_audit.csv \
  --bootstrap-replicates 20000 \
  --bootstrap-seed 20261105

MPLBACKEND=Agg .venv/bin/python src/plot_aggregate_results.py \
  --aggregate-dir results/aggregate
```



## Repository contents, limitations, attribution, and license

```text
Breast_cancer_mammo_marker_audit/
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── requirements.txt
├── requirements-extra-credit.txt
├── requirements-lock.txt
├── configs/
│   ├── example.yaml
│   └── protocol_lock_v1.json
├── src/
│   └── pipeline scripts, endpoint audit, Stage 6 transforms/evaluators, and prediction reconciliation
├── docs/
│   ├── analysis_protocol.md
│   ├── analysis_audit.md
│   ├── protocol_lock_v1.md
│   ├── data_preparation.md
│   ├── contrast_rotation_extension.md
│   ├── EXTRA_CREDIT_STATUS.md
│   └── THIRD_PARTY_NOTICES.md
├── tests/
│   └── test_contrast_rotation.py
├── examples/
│   └── synthetic_smoke_test.py
└── results/aggregate/
    ├── final_report.md
    ├── aggregate CSV/JSON tables, including reconciled CLAHE/rotation predictions, paired comparisons, and quality checks
    └── figures/
```

### Included and excluded artifacts

Included files are original project scripts, frozen-method documentation, aggregate-only results, figures, dependency pins, and a synthetic fixture generator. The synthetic fixture is created at runtime and removed automatically. Raw mammograms, participant-level manifests and review annotations, review panels, treatment-image variants, checkpoints, and individual predictions are excluded for provenance, participant-level sensitivity, and size. Recreating the exact held-out cohort requires the matching local CBIS-DDSM export and the original local review/evidence and checkpoint files; the public repository alone cannot reproduce the completed evaluation exactly.

### Limitations

Review used one AI visual reviewer with manual localization; it was oracle-assisted. Pathology context was exposed before final decisions for 12 records, and expected side/view metadata before transcription was saved for 24 records. Forty-three cases remain pending. The sample-size target was unattainable, the malignant confirmed subgroup had 22 participants, and the held-out original-image AUROC was 0.589. Results are exploratory and do not establish clinical performance or utility. Marker removal and consistency training were not completed.

### Data attribution and citation

CBIS-DDSM is separate from the code license. TCIA lists this collection under CC BY 3.0 and requires citation. Follow the [TCIA collection terms](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) and [Data Usage Policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/).

> Sawyer-Lee, R., Gimenez, F., Hoogi, A., & Rubin, D. (2016). *Curated Breast Imaging Subset of Digital Database for Screening Mammography (CBIS-DDSM)* [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY

### Code license and software citation

Original project code is licensed under the MIT License in [LICENSE](LICENSE). Runtime packages remain under their own licenses; see [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md). Cite this repository using [CITATION.cff](CITATION.cff). No verified preprint or automated build workflow is associated with this repository, so none is claimed.
