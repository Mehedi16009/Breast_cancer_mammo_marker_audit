# Analysis audit and result reconciliation

Audit date: 2026-11-05. This audit compares the saved terminal review CSV, held-out validation report, development comparison table, locked evaluation report, local participant-level predictions, and the public aggregate tables. Participant-level source files remain local and are not included here.

## Cohort and feasibility

The saved held-out candidate review contains 349 participants: 78 includes, 228 excludes, and 43 pending. The terminal saved review and validation report agree. The partial held-out validator supports unresolved rows and reports them as pending; it does not require a decision for every candidate and does not promote pending cases. All 78 confirmed includes passed saved edit-check, source-hash, tissue-mask, and protected-pixel validation.

The included cohort has 56 non-malignant and 22 malignant participants. Excluded counts are 116 non-malignant and 112 malignant; pending counts are 27 non-malignant and 16 malignant. Under the frozen participant-label rule, the upper bound if every pending case qualified is 83 non-malignant plus 38 malignant = 121 participants. This is 50 below the 171 total target. The confirmed cohort itself is 93 below target, and the confirmed malignant class is below the required minimum of 30. The total feasibility gate cannot be met with this candidate set, so the completed evaluation is exploratory. Unresolved cases remain pending and were not scored.

## Split and label audit

Stage 1 mapped 3,568 case-description rows to 3,103 distinct full-image JPEG paths, matched 10,237 `dicom_info.csv` rows to 10,237 JPEG files, and found 465 repeated case rows beyond unique images. There were 17 unique images with conflicting binary labels across associated source pathology records. The implemented rule is positive if any selected associated pathology is malignant; benign and benign-without-callback map to non-malignant. This is a programmatic aggregation rule, not an independent clinical adjudication. Mixed-label participants are flagged and count as malignant; five selected test participants had mixed labels.

Thirty-one participants appeared in the official train and test lists. Their train-side rows were reserved out (64 train-side images), leaving participant-disjoint partitions: 973 train participants / 1,921 images, 244 validation participants / 473 images, and 349 test participants / 645 images.

## Model development and threshold

The separate development throughput pilot used 128 train images from 121 participants and 64 validation images from 60 participants. It took 13.782 seconds on the recorded CPU run and accessed no test rows, labels, or held-out images. It is a throughput check only.

The full train/validation-only comparison included a 32×32 pixel logistic baseline, a compact CNN, and a from-scratch ResNet-18. It used 1,921 training images from 973 participants and one deterministic validation image per each of 244 participants. The five-epoch CPU comparison took approximately 64 seconds, 405 seconds, and 955 seconds for the three candidates, respectively. Validation ROC AUCs were 0.636, 0.554, and 0.647; validation log losses were 0.678, 0.690, and 0.663. ResNet-18 remained the primary model and its epoch-3 checkpoint was selected by validation BCE. The validation Youden threshold, 0.5806064184, was locked before held-out prediction generation.

Performance is modest: the held-out original-image AUROC is 0.589. These results do not establish useful clinical discrimination.

## Held-out metrics

Only the 78 confirmed includes were scored across original, marker-redrawn, and matched-sham images. No excluded or pending participant was sent to the model, and eligibility decisions were not changed by predictions. AUROCs were 0.589 for original, 0.605 for marker redraw, and 0.585 for matched sham. Accuracy at the validation-locked threshold was 0.603, 0.615, and 0.628, respectively. These are descriptive small-sample metrics, not a clinical validation.

## Signed versus absolute endpoint audit

The locked protocol v1 describes paired score contrasts and interval reporting but does **not** explicitly choose a signed versus absolute primary marker-versus-sham summary. The evaluation implementation reported the signed `p(marker redraw) - p(sham)` contrast as primary. Protocol v1 did not choose signed versus absolute change, and the saved materials do not provide a separate time-stamped preregistration of that choice. Describe the contrast as implementation-defined, not as an explicitly preregistered endpoint choice. The aggregate table keeps that signed estimate intact and adds the following audit: the signed mean is 0.00731 (95% participant t interval −0.00403 to 0.01865; 20,000-resample participant-bootstrap interval −0.00319 to 0.01899). Both intervals include zero.

After examining held-out results, an absolute-change audit was added. Mean `|p(marker redraw) - p(sham)|` is 0.03344 (bootstrap 95% interval 0.02563 to 0.04236). Mean absolute movement from original is 0.03312 for marker redraw and 0.00686 for sham; their paired difference is 0.02626 (bootstrap interval 0.01816 to 0.03582). Absolute change discards direction; it is not a replacement for the signed estimand. These are post-hoc descriptive summaries without multiplicity adjustment. They do not establish a confirmatory marker effect. Full precision and t/bootstrap intervals are in [`endpoint_audit.csv`](../results/aggregate/endpoint_audit.csv).

## Review provenance and limitations

Eligibility review was performed by one AI visual reviewer with manual marker localization, so it was oracle-assisted and single-reviewer. During review, pathology values were exposed in context before final decisions for 12 records; expected side/view metadata was exposed before transcription was saved for 24 records. Independent pathology-blinded human review is needed before confirmatory claims. Forty-three cases remain unresolved; their individual identifiers and annotations are deliberately not published.

Marker removal and consistency-training comparisons were **not completed**. No corresponding models, outputs, or completed comparison scripts are present in the saved project. They are not part of this repository's findings.

The intervention changes font/orientation appearance as part of the marker redraw. Pixel-magnitude matching of the sham does not imply equal model-score magnitude. The selected readable-marker cohort may not represent all mammograms or institutions. The dataset is not redistributed; aggregate tables contain no participant identifiers.


## Subsequent development-only CLAHE and rotation analysis

The separate Stage 6 analysis completed on the frozen 244-participant validation cohort (125 non-malignant, 119 malignant), not on held-out/test data. Its locked checkpoint is the Stage 3 seed-20261105 ResNet-18 (SHA256 `2d6f308fc767fd880b095ba6cc212a02f0c47d1298447cacf8f852f894df9ee5`, threshold 0.5806064183708874). The second checkpoint is standard SimSiam pretraining plus ResNet-18 fine-tuning (seed 20261110; SHA256 `eb552bdef37ff88cb0b406694b9be9c0e26b6777bd5d044ef6cbb206c10170d4`; threshold 0.40849856948222957). The newer scratch classifier with SHA256 `21bb2607ed44cf9f675966f0c37851cb0d67b9d89a721d716357f3ea1cb87178` was **not evaluated** in Stage 6.

Saved predictions were reconciled against the aggregate CSV and each model's run JSON: 10 condition rows, aligned participant IDs/labels, exact recomputed point estimates, and matching saved CIs. A supplemental paired participant bootstrap (2,000 samples, seed 20261128) estimated direct-original intervals and paired SimSiam-minus-locked differences. Thus cross-model conclusions use participant-aligned differences, not overlap or non-overlap of separate model confidence intervals.

The `padded_0` canvas control itself caused mean absolute movements of 14.24 pp (95% CI 12.90–15.64) for the locked model and 17.54 pp (15.89–19.03) for SimSiam; decisions flipped for 31.6% and 40.6%. Black margins plus canvas resizing alter tissue scale/occupancy and interpolation, so this is not an identity control. Rotation results are reported relative to `padded_0` to estimate incremental rotation effects inside that altered geometry, with direct-original totals retained. The ±5° mean absolute movement vs padded 0° was 8.78/8.90 pp for the locked model and 2.28/2.20 pp for SimSiam. The paired between-model movement differences at ±5° were −6.51 pp (95% CI −7.48 to −5.58) and −6.70 pp (−7.61 to −5.83), but paired AUROC-difference intervals cross zero for both rotations and CLAHE. These validation-reuse results are exploratory; no noninferiority margin was prespecified, so discrimination preservation is not established.

See [the full extension protocol and results](contrast_rotation_extension.md), [paired comparison table](../results/aggregate/clahe_rotation_paired_model_comparison.csv), and [reconciled condition table](../results/aggregate/clahe_rotation_validation_reconciled.csv). The original 78-person marker result and its signed endpoint remain unchanged. Marker-Aware SimSiam is a separate pending pilot (15 AI-reviewed pairs await independent human confirmation; 97-pair gate unmet); marker-removal and consistency-training comparisons were not completed.
