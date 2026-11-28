# Same Mammogram, Different Marker: aggregate final report

## Research question

For the same mammogram, does replacing a readable laterality/view marker with a same-meaning redraw change a locked malignancy model's score more than a magnitude-matched off-tissue sham edit? A separate development-validation extension evaluates CLAHE and small digital rotations.

## Original held-out marker audit

The frozen test selection contains 349 candidates: 78 confirmed includes, 228 excludes, and 43 unresolved/pending. The scored cohort has 56 non-malignant and 22 malignant participants. The frozen target is 171 (including at least 30 in each pathology class). Even if all pending cases were eligible, the maximum would be 121, leaving a 50-person shortfall. The analysis is exploratory and the malignant minimum is not met. Eligibility decisions were made independently of model predictions; pending/excluded cases were not scored.

| Original image condition | n | AUROC | Brier | Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Original | 78 | 0.589 | 0.256 | 0.603 | 0.364 | 0.696 |
| Marker redrawn | 78 | 0.605 | 0.255 | 0.615 | 0.409 | 0.696 |
| Matched sham | 78 | 0.585 | 0.257 | 0.628 | 0.364 | 0.732 |

The original primary endpoint is signed `p(redraw) − p(sham)`: mean +0.0073 probability units (95% participant-bootstrap CI −0.0032 to +0.0190; t interval −0.0040 to +0.0186). This interval crosses zero. Post-hoc absolute-change summaries are separate and do not replace the locked signed endpoint.

## Development model comparison and lock

The original Stage 3 ResNet-18 was selected by lowest validation BCE at epoch 3/5 and threshold 0.5806064183708874 (maximum validation Youden J). Its Stage 6 identity is seed 20261105, checkpoint SHA256 `2d6f308fc767fd880b095ba6cc212a02f0c47d1298447cacf8f852f894df9ee5`. The standard SimSiam-fine-tuned model has seed 20261110, selected epoch 3/5, validation AUROC 0.675563, threshold 0.40849856948222957, SHA256 `eb552bdef37ff88cb0b406694b9be9c0e26b6777bd5d044ef6cbb206c10170d4`. A newer seed-20261110 scratch comparator (SHA256 `21bb2607ed44cf9f675966f0c37851cb0d67b9d89a721d716357f3ea1cb87178`, validation AUROC 0.609815) is a separate model and was not included in Stage 6.

## CLAHE and digital rotation: 244-person validation extension

This is development validation, reused for model and threshold selection. It is not an independent held-out test. Both models were evaluated on the same 244 participants (125 non-malignant, 119 malignant), one image per participant. Original probabilities matched the existing pipeline exactly. No test images/outcomes were accessed. CLAHE clip limit was 2.0 on an 8×8 grid before resize; rotations were ±5° with a shared black canvas and four-pixel extra margin. Preprocessing and checkpoint-specific thresholds remained fixed. Main CIs below use 2,000 paired participant bootstrap replicates, seed 20261128; the saved per-run CSV retains the initial run CIs (seed 20261127) for reproducibility.

### Movement and discrimination against each prespecified reference

Movement reference is original for CLAHE and padded 0°, and padded 0° for both rotations. `padded_0` is the common-canvas zero-angle control. Flips compare the fixed model thresholded class labels.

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

### Total effect relative to original images

The padded 0° condition itself changes image geometry and predictions materially: mean absolute movement is 14.24 pp (95% CI 12.90–15.64) for the locked checkpoint and 17.54 pp (15.89–19.03) for SimSiam; decision flips are 31.6% and 40.6%. It is not an identity or neutral control. Adding black canvas margins and resizing change tissue occupancy/scale and interpolation. The data do not separate those geometric effects. The ±5° movements relative to padded 0° are incremental effects within this changed geometry. For transparency, direct-to-original totals are retained below.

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

### Paired model contrasts

Cross-model effects use participant-aligned SimSiam-minus-locked differences and the same bootstrap indices; comparing separate confidence intervals is not treated as a model comparison.

| Condition | Movement reference | SimSiam − locked mean absolute movement, pp (95% paired CI) | Flip-rate difference, pp (95% paired CI) | AUROC difference (95% paired CI) |
|---|---|---:|---:|---:|
| Original | self | +0.00 (0.00–0.00) | +0.00 (0.00–0.00) | +0.029 (-0.033–+0.093) |
| CLAHE | original | -0.95 (-1.55–-0.36) | -1.64 (-6.97–3.69) | +0.041 (-0.017–+0.099) |
| Padded 0° | original | +3.30 (1.38–5.12) | +9.02 (0.81–17.21) | +0.113 (+0.014–+0.208) |
| Rotation −5° | padded 0° | -6.51 (-7.48–-5.58) | -24.18 (-29.51–-18.85) | +0.089 (-0.002–+0.177) |
| Rotation +5° | padded 0° | -6.70 (-7.61–-5.83) | -20.90 (-26.23–-15.57) | +0.070 (-0.028–+0.165) |

The paired analysis finds lower score movement for SimSiam at CLAHE and both rotations relative to their defined references. CLAHE flip-rate difference uncertainty spans zero; rotation flip-rate differences are lower in this cohort. AUROC-difference intervals for the model comparison cross zero for CLAHE and both rotations, leaving the discrimination difference uncertain. No noninferiority margin was prespecified, so these results do not establish preserved discrimination or a robust-model advantage. AUROC intervals for individual conditions that cross zero likewise do not prove equivalence. The large padded-control effect cautions against reading small relative-to-pad changes as small total preprocessing effects.

![CLAHE and digital rotation summary](figures/clahe_rotation_validation_comparison.png)

## Separate pending SimSiam mitigation pilot

Standard SimSiam pretraining (25 epochs, 6,000 steps) and a seed-matched scratch/standard supervised development comparison completed. Fifteen AI-reviewed training pairs from 15 participants await independent human confirmation. The pragmatic 97-pair gate remains unmet; Marker-Aware and matched-sham pretraining have not run. Marker-removal and consistency-training comparisons also remain unrun. These are not part of the completed CLAHE/rotation analysis.

## Limitations and reproduction

The original marker cohort is smaller than planned, has 43 unresolved eligibility decisions, and underwent single AI-assisted visual review with identified label/metadata exposure concerns; independent pathology-blinded review is needed. Model discrimination is modest, and the extension reuses a validation cohort. Neither extension supports clinical utility claims.

Aggregate outputs contain no participant IDs, individual predictions, raw images, review annotations, or checkpoints. Exact reproduction needs the local CBIS-DDSM JPEG export, frozen manifest and cohort-selection artifacts, review records and passed image variants for the original audit, model locks/reports/checkpoints, and the local environment. Extension commands and exact hashes are in [`docs/contrast_rotation_extension.md`](../../docs/contrast_rotation_extension.md).

## Figures

![Eligibility decisions](figures/eligibility_counts.png)

![Validation model comparison](figures/validation_model_comparison.png)

![Original held-out paired marker effect](figures/heldout_paired_score_effect.png)
