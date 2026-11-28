# CLAHE and digital rotation extension

## Research question and scope

This extension asks how native-resolution CLAHE and whole-image digital rotations change model predictions for the same mammograms. It is a **development-validation analysis** on the frozen 244-person validation cohort (125 non-malignant, 119 malignant). The cohort was used earlier for model selection and threshold selection, so this is exploratory development evidence, not an independent test. No test images or test predictions were accessed; the original 78-person held-out marker-redraw analysis remains unchanged.

The saved cohort SHA256 is `34a81420ca2c18829cc1587debf3dfd2a303377e9584b804d427bd6ff88b2a57`. Each participant contributes one deterministic image. The validation thresholds remain fixed and checkpoint-specific.

## Exact model identities

| Role in this extension | Checkpoint and identity | Validation results |
|---|---|---|
| Locked primary model | Stage 3 ResNet-18; seed `20261105`; best validation-BCE epoch 3/5; SHA256 `2d6f308fc767fd880b095ba6cc212a02f0c47d1298447cacf8f852f894df9ee5` | AUROC 0.646790; threshold 0.5806064183708874 |
| SSL comparator | Standard SimSiam pretraining followed by ResNet-18 fine-tuning; seed `20261110`; best validation-BCE epoch 3/5; SHA256 `eb552bdef37ff88cb0b406694b9be9c0e26b6777bd5d044ef6cbb206c10170d4` | AUROC 0.675563; threshold 0.40849856948222957 |

The newer seed-`20261110` **scratch** ResNet-18 classifier (SHA256 `21bb2607ed44cf9f675966f0c37851cb0d67b9d89a721d716357f3ea1cb87178`, selected epoch 1/5, validation AUROC 0.609815, threshold 0.522081) is a separate development comparator. It was **not evaluated** in this CLAHE/rotation extension. “Locked model” here means the Stage 3 seed-20261105 checkpoint, never the later scratch checkpoint.

## Transformations, references, and checks

The input is grayscale; the existing pipeline resizes bilinearly to 224 × 224, scales to `[-1, 1]`, and repeats across three channels. CLAHE (clip limit 2.0; 8 × 8 tiles) is applied at native resolution before resize. Rotations are −5° and +5°, bilinear, with black padding on a common canvas sized for the full rotated image plus four additional pixels. The same canvas construction at 0° is called `padded_0`.

Prespecified references are: CLAHE vs original; `padded_0` vs original; rotations vs `padded_0`. The extension verifies source hashes, strict checkpoint loading, original-preprocessing compatibility, selected cohort and thresholds, and per-image output geometry. The original-condition probabilities match the existing validation pipeline exactly (maximum absolute difference 0.0). Development previews showed CLAHE texture/noise amplification. Rotations act on the whole image, including the burned-in marker; they do not simulate newly acquired views.

For participant *i*, mean absolute score movement is `mean(|p_i(condition) − p_i(reference)|)`. A decision flip is `1[(p_i(condition) ≥ t) ≠ (p_i(reference) ≥ t)]`, using the same locked model threshold for both images. AUROC is threshold-free; the AUROC difference compares the transformed and reference predictions. Main table intervals are percentile participant-bootstrap intervals, 2,000 resamples with seed `20261128`; the original run aggregates also retain their frozen 2,000-resample seed `20261127` intervals for audit. AUROC and within-model AUROC differences use paired participant resamples. The additional cross-model analysis resamples the same participant indices for both checkpoints, so its intervals estimate aligned differences directly.

## Results against each condition's prespecified reference

The following table is regenerated from saved predictions. Movement and flip rates are percentages/percentage points; AUROC differences are absolute AUROC units. Original rows are zero-change baselines by definition.

| Model | Condition (reference) | Mean absolute movement, pp (95% CI) | Decision flips (95% CI) | AUROC (95% CI) | ΔAUROC vs reference (95% CI) |
|---|---|---:|---:|---:|---:|
| Locked Stage 3 ResNet-18 | Original (self) | 0.00 (0.00–0.00) | 0.0% (0.00–0.00%) | 0.647 (0.578–0.714) | +0.000 (+0.000–+0.000) |
| Locked Stage 3 ResNet-18 | CLAHE (original) | 4.82 (4.32–5.35) | 11.1% (7.38–15.16%) | 0.630 (0.561–0.699) | -0.016 (-0.042–+0.009) |
| Locked Stage 3 ResNet-18 | Padded 0° (original) | 14.24 (12.87–15.70) | 31.6% (25.82–37.70%) | 0.530 (0.460–0.602) | -0.117 (-0.184–-0.048) |
| Locked Stage 3 ResNet-18 | Rotation −5° (padded 0°) | 8.78 (7.92–9.74) | 24.6% (19.26–29.92%) | 0.553 (0.481–0.628) | +0.024 (-0.028–+0.077) |
| Locked Stage 3 ResNet-18 | Rotation +5° (padded 0°) | 8.90 (8.02–9.81) | 21.7% (16.39–27.05%) | 0.557 (0.485–0.631) | +0.027 (-0.019–+0.074) |
| Standard SimSiam + ResNet-18 fine-tuning | Original (self) | 0.00 (0.00–0.00) | 0.0% (0.00–0.00%) | 0.676 (0.611–0.740) | +0.000 (+0.000–+0.000) |
| Standard SimSiam + ResNet-18 fine-tuning | CLAHE (original) | 3.87 (3.46–4.33) | 9.4% (5.74–13.52%) | 0.672 (0.607–0.734) | -0.004 (-0.025–+0.017) |
| Standard SimSiam + ResNet-18 fine-tuning | Padded 0° (original) | 17.54 (16.05–19.19) | 40.6% (34.02–46.72%) | 0.643 (0.575–0.716) | -0.032 (-0.111–+0.051) |
| Standard SimSiam + ResNet-18 fine-tuning | Rotation −5° (padded 0°) | 2.28 (2.07–2.49) | 0.4% (0.00–1.23%) | 0.643 (0.573–0.716) | -0.001 (-0.020–+0.020) |
| Standard SimSiam + ResNet-18 fine-tuning | Rotation +5° (padded 0°) | 2.20 (2.01–2.41) | 0.8% (0.00–2.05%) | 0.627 (0.556–0.699) | -0.016 (-0.035–+0.002) |

## Direct total preprocessing effect relative to original images

`padded_0` itself is not an identity transformation. Its common canvas and final resize change scale, margins, and interpolation. The observed mean absolute movements of 14.24 pp (locked model) and 17.54 pp (SimSiam comparator), with 31.6% and 40.6% decision flips, show that the canvas/resizing preparation materially affects predictions. The likely mechanisms are changed tissue occupancy/scale, black margins, and resampling; this experiment does not isolate those mechanisms individually.

Therefore, rotations relative to `padded_0` describe only the incremental effect of angular interpolation within that already altered geometry. The table below keeps each ±5° condition's total effect versus the original image visible too.

| Model | Condition | Mean absolute movement vs original, pp (95% CI) | Flips vs original (95% CI) | AUROC | ΔAUROC vs original (95% CI) |
|---|---|---:|---:|---:|---:|
| Locked Stage 3 ResNet-18 | CLAHE | 4.82 (4.33–5.38) | 11.1% (7.38–15.16%) | 0.630 | -0.016 (-0.042–+0.009) |
| Locked Stage 3 ResNet-18 | Padded 0° | 14.24 (12.90–15.64) | 31.6% (25.82–37.70%) | 0.530 | -0.117 (-0.184–-0.048) |
| Locked Stage 3 ResNet-18 | Rotation −5° | 15.93 (14.43–17.38) | 33.2% (27.05–39.34%) | 0.553 | -0.093 (-0.156–-0.028) |
| Locked Stage 3 ResNet-18 | Rotation +5° | 15.57 (14.25–16.90) | 33.6% (27.05–39.75%) | 0.557 | -0.089 (-0.147–-0.029) |
| Standard SimSiam + ResNet-18 fine-tuning | CLAHE | 3.87 (3.44–4.33) | 9.4% (5.74–13.52%) | 0.672 | -0.004 (-0.025–+0.017) |
| Standard SimSiam + ResNet-18 fine-tuning | Padded 0° | 17.54 (15.89–19.03) | 40.6% (34.02–46.72%) | 0.643 | -0.032 (-0.111–+0.051) |
| Standard SimSiam + ResNet-18 fine-tuning | Rotation −5° | 17.07 (15.49–18.55) | 40.2% (33.61–46.31%) | 0.643 | -0.033 (-0.109–+0.047) |
| Standard SimSiam + ResNet-18 fine-tuning | Rotation +5° | 17.52 (15.92–18.98) | 40.6% (34.43–46.72%) | 0.627 | -0.048 (-0.131–+0.033) |

## Paired model comparison

Between-model comparisons are calculated as participant-aligned SimSiam-minus-locked differences, with the same 2,000 paired participant bootstrap samples (seed `20261128`). Separate model-specific confidence intervals are not used to decide whether a model difference exists.

| Condition | Movement reference | SimSiam − locked mean absolute movement, pp (95% paired CI) | Flip-rate difference, pp (95% paired CI) | AUROC difference (95% paired CI) |
|---|---|---:|---:|---:|
| Original | self | +0.00 (0.00–0.00) | +0.00 (0.00–0.00) | +0.029 (-0.033–+0.093) |
| CLAHE | original | -0.95 (-1.55–-0.36) | -1.64 (-6.97–3.69) | +0.041 (-0.017–+0.099) |
| Padded 0° | original | +3.30 (1.38–5.12) | +9.02 (0.81–17.21) | +0.113 (+0.014–+0.208) |
| Rotation −5° | padded 0° | -6.51 (-7.48–-5.58) | -24.18 (-29.51–-18.85) | +0.089 (-0.002–+0.177) |
| Rotation +5° | padded 0° | -6.70 (-7.61–-5.83) | -20.90 (-26.23–-15.57) | +0.070 (-0.028–+0.165) |

For CLAHE, SimSiam had 0.95 pp lower mean absolute movement than the locked checkpoint (95% paired CI −1.55 to −0.36 pp), but the paired flip-rate difference CI crosses zero and the AUROC difference CI crosses zero. For rotations relative to padded 0°, SimSiam movement was lower by 6.51 pp at −5° and 6.70 pp at +5°; the paired AUC-difference intervals for both rotations cross zero. These are measured score-response differences. They do not show a discrimination-preserving robustness improvement.

No noninferiority margin was chosen before analysis. Thus no claim that discrimination was “preserved” is supported. AUROC-difference intervals crossing zero leave the size and direction of the discrimination effect uncertain; they do not prove equivalence. The independent claim of clinical or out-of-domain benefit is outside this design.

## Interpretation and limitations

Classification performance and perturbation sensitivity answer different questions. Original-image AUROC was 0.647 for the locked checkpoint and 0.676 for the SimSiam-fine-tuned checkpoint on this same validation cohort. The AUROC changes under CLAHE and rotations must be read with their paired uncertainty. In particular, the large `padded_0` movement warns against treating its control as a neutral canvas. A smaller ±5° change relative to `padded_0` can coexist with a much larger total difference from the original image, as shown by the direct-original rows.

These findings are exploratory, reuse the validation cohort, and involve one frozen model seed per arm. The cohort is not an independent external validation set. The extension did not compare acquisition-angle variation, optimize preprocessing, evaluate clinical utility, or establish noninferiority. The original marker eligibility study also remains exploratory: 349 candidates yielded 78 includes, 228 excludes, and 43 pending; the maximum eligible count is 121 versus the planned 171. The marker-aware SimSiam pilot remains pending independent human confirmation of 15 training pairs; the 97-pair gate remains unmet. It is separate from the completed CLAHE/rotation analysis. Marker-removal and consistency-training comparisons remain unrun.

## Aggregate files and reproduction

- [`clahe_rotation_validation_results.csv`](../results/aggregate/clahe_rotation_validation_results.csv): original run aggregate, including the frozen run CIs.
- [`clahe_rotation_validation_reconciled.csv`](../results/aggregate/clahe_rotation_validation_reconciled.csv): all 10 model-condition rows recalculated from saved predictions; AUROC, direct-original movements/flips and their intervals; primary-reference flip intervals.
- [`clahe_rotation_paired_model_comparison.csv`](../results/aggregate/clahe_rotation_paired_model_comparison.csv): paired cross-model differences and intervals for all five conditions.
- [`clahe_rotation_prediction_audit.json`](../results/aggregate/clahe_rotation_prediction_audit.json): alignment, exact reconciliation, and no-test-access assertions.
- [`clahe_rotation_development_quality.csv`](../results/aggregate/clahe_rotation_development_quality.csv): development-only image-quality checks.
- [`figures/clahe_rotation_validation_comparison.png`](../results/aggregate/figures/clahe_rotation_validation_comparison.png): movement and AUROC comparison figure.

For an exact local rerun, place the read-only CBIS-DDSM JPEG tree at `$CBIS_DDSM_ROOT` and restore the private frozen Stage 1 manifest, validation cohort/selection provenance, Stage 3 lock/report, SimSiam report, the two named checkpoint files, and the saved validation predictions/aggregates used for the reconciliation audit. These participant-level artifacts and model weights are excluded from publication. Install the tested dependencies with `.venv/bin/python -m pip install -r requirements-extra-credit.txt`. The commands below assume the private artifact paths listed in `docs/EXTRA_CREDIT_STATUS.md` are restored under `runs/` and run from the repository root; adapt only the paths if the local filenames differ.

```bash
export CBIS_DDSM_ROOT='/path/to/CBIS-DDSM/archive'

.venv/bin/python src/stage6_prepare_validation.py \
  --data-root "$CBIS_DDSM_ROOT" \
  --manifest runs/stage1/frozen_image_manifest.csv \
  --output-dir runs/extra_credit/precheck

.venv/bin/python src/stage6_contrast_rotation.py \
  --data-root "$CBIS_DDSM_ROOT" \
  --cohort runs/extra_credit/precheck/frozen_validation_cohort.csv \
  --checkpoint runs/stage3/model_comparisons_20261105/resnet18_best_validation.pt \
  --checkpoint-sha256 2d6f308fc767fd880b095ba6cc212a02f0c47d1298447cacf8f852f894df9ee5 \
  --threshold 0.5806064183708874 \
  --split val \
  --output-dir runs/extra_credit/contrast_rotation_stage3_val_aligned \
  --device cpu

.venv/bin/python src/stage6_contrast_rotation.py \
  --data-root "$CBIS_DDSM_ROOT" \
  --cohort runs/extra_credit/precheck/frozen_validation_cohort.csv \
  --checkpoint runs/simsiam_extension/classifiers/standard/seed_20261110/classifier_best_validation.pt \
  --checkpoint-sha256 eb552bdef37ff88cb0b406694b9be9c0e26b6777bd5d044ef6cbb206c10170d4 \
  --threshold 0.40849856948222957 \
  --split val \
  --output-dir runs/extra_credit/contrast_rotation_simsiam_val_aligned \
  --device cpu

.venv/bin/python src/stage6_summarize_aggregate.py \
  --baseline-run runs/extra_credit/contrast_rotation_stage3_val_aligned \
  --simsiam-run runs/extra_credit/contrast_rotation_simsiam_val_aligned \
  --compatibility-report runs/extra_credit/precheck/validation_compatibility_report.json \
  --quality-report runs/extra_credit/precheck/validation_quality/quality_report.json \
  --output-dir results/aggregate

.venv/bin/python src/stage6_audit_predictions.py \
  --baseline-predictions runs/extra_credit/contrast_rotation_stage3_val_aligned/predictions.csv \
  --simsiam-predictions runs/extra_credit/contrast_rotation_simsiam_val_aligned/predictions.csv \
  --baseline-aggregate runs/extra_credit/contrast_rotation_stage3_val_aligned/aggregate.json \
  --simsiam-aggregate runs/extra_credit/contrast_rotation_simsiam_val_aligned/aggregate.json \
  --published-aggregate-csv results/aggregate/clahe_rotation_validation_results.csv \
  --output-dir results/aggregate \
  --bootstrap 2000 \
  --seed 20261128
```

Do not substitute a different checkpoint or threshold. In the audit command, `--published-aggregate-csv` is the unmodified output from `stage6_summarize_aggregate.py`; the prediction-audit script checks it before writing the reconciled and paired outputs.

The public package contains runnable scripts, dependency pins, protocol, and aggregate tables/figure only. Raw mammograms, review records, participant-level predictions, cohort files, checkpoints, and private preview sheets must be recovered from the local research workspace. Without those files, the published aggregate result can be inspected but the exact inference rerun cannot be reproduced.
