# CLAHE and rotation extension status

Last updated: 2026-11-27 (America/Phoenix)

## Completed and audited

- Rebuilt and checked the frozen **244-person validation cohort** (125 non-malignant, 119 malignant); cohort SHA256 `34a81420ca2c18829cc1587debf3dfd2a303377e9584b804d427bd6ff88b2a57`.
- Verified the locked Stage 3 seed-20261105 ResNet-18 checkpoint (SHA256 `2d6f308fc767fd880b095ba6cc212a02f0c47d1298447cacf8f852f894df9ee5`, validation threshold 0.5806064183708874) and the standard SimSiam-fine-tuned checkpoint (SHA256 `eb552bdef37ff88cb0b406694b9be9c0e26b6777bd5d044ef6cbb206c10170d4`, threshold 0.40849856948222957). Original-condition predictions match the existing validation pipeline exactly.
- Completed original, CLAHE, padded 0°, rotation −5°, and rotation +5° for each model. Both runs completed on CPU. No held-out/test images or scores were accessed.
- Reconciled 10 model-condition rows directly against saved participant predictions and each run's aggregate JSON. Participant IDs/order and labels match across models. Point estimates recompute exactly; saved original-run confidence intervals match the saved run aggregates.
- Added paired participant-bootstrap model contrasts (2,000 resamples, seed 20261128), direct-original movement/flip/AUROC intervals, and a clearer two-panel aggregate figure.
- Main measured signals: `padded_0` vs original moved scores 14.24 pp (locked) and 17.54 pp (SimSiam), flipping 31.6% and 40.6% of decisions. Rotation movements vs `padded_0` were 8.78/8.90 pp for locked and 2.28/2.20 pp for SimSiam; these rotations still produced total direct-original movements 15.93/15.57 pp and 17.07/17.52 pp respectively. These paired validation differences do not establish noninferiority or clinical robustness.
- Clarified that the newer scratch checkpoint, seed 20261110 and SHA256 `21bb2607ed44cf9f675966f0c37851cb0d67b9d89a721d716357f3ea1cb87178`, was not evaluated in Stage 6.
- Updated final report, README, extension methods, final course deck, and this status. Marker-aware SimSiam remains a separate pending small pilot; the original 97-pair gate is unmet and 15 pairs await independent human confirmation. Marker-removal and consistency-training comparisons remain unrun.

## Files and checks

Aggregate outputs: `results/aggregate/clahe_rotation_validation_reconciled.csv`, `clahe_rotation_paired_model_comparison.csv`, `clahe_rotation_prediction_audit.json`, `clahe_rotation_validation_results.csv`, `clahe_rotation_development_quality.csv`, and `figures/clahe_rotation_validation_comparison.png`. Methods and commands: `docs/contrast_rotation_extension.md`. Full study: `results/aggregate/final_report.md`.

Checks completed in the research workspace: five `unittest` cases passed; Python compilation passed for the audit and Stage 6 modules; prediction reconciliation regenerated 10 rows and five paired model comparisons; all five project tests passed. A `pytest` invocation was not available in `.venv` (`No module named pytest`); the project-supported `unittest` suite was used. Presentation export/render validation is recorded in `RESUME_STATUS.md` after the final file is generated.

## Exact reproduction boundary

An exact rerun needs the read-only CBIS-DDSM JPEGs, frozen Stage 1 manifest, 244-person selected validation cohort/provenance, Stage 3 model lock/report, SimSiam checkpoint report, the two checkpoint `.pt` files, local Python environment, and participant-level prediction outputs/run JSON for reproducing the reconciliation audit without rerunning inference. These private artifacts are not published. No public result contains participant IDs or scores.
