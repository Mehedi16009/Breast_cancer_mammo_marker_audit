# Exploratory mammography marker audit — final report

## Research question

For the same mammogram, does replacing a readable laterality/view marker with a standardized redraw change a malignancy model's score beyond a magnitude-matched off-tissue sham edit?

## Cohort and sample-size feasibility

The held-out selection included 349 participants: 78 confirmed eligible, 228 excluded, and 43 unresolved/pending. The scored cohort included 56 non-malignant and 22 malignant participants. The frozen sample-size target was 171, with at least 30 participants per class. The confirmed total was 93 below target. Even if every pending participant qualified, the maximum would be 121, still 50 below target. The confirmed malignant class also falls below its minimum of 30. The protocol's feasibility gate failed, so this is an exploratory evaluation. Pending and excluded participants were not scored.

## Development model results

The train/validation-only comparison included pixel logistic regression, a compact CNN, and the prespecified ResNet-18. ResNet-18 achieved the highest validation AUROC (0.647) and lowest log loss (0.663). The checkpoint was selected at epoch 3 of 5. The validation-selected Youden threshold, locked before held-out inference, was 0.580606.

| Model | Validation participants | AUROC | Average precision | Brier score | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pixel logistic regression | 244 | 0.636 | 0.611 | 0.241 | 0.678 |
| Compact CNN | 244 | 0.554 | 0.530 | 0.249 | 0.690 |
| ResNet-18 | 244 | 0.647 | 0.651 | 0.236 | 0.663 |

## Held-out condition metrics

Only the 78 confirmed includes were scored. The original-image AUROC was approximately 0.589, indicating modest discrimination in this small cohort.

| Condition | Participants | AUROC | Accuracy at locked threshold | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 78 | 0.589 | 0.603 | 0.364 | 0.696 |
| Marker redrawn | 78 | 0.605 | 0.615 | 0.409 | 0.696 |
| Matched sham | 78 | 0.585 | 0.628 | 0.364 | 0.732 |

## Signed primary contrast and absolute-change audit

The evaluation implementation reported the signed mean paired contrast `p(marker redraw) - p(sham)` as primary: **0.00731** (95% participant t interval −0.00403 to 0.01865; participant-bootstrap interval −0.00319 to 0.01899). Both intervals include zero. Protocol v1 did not explicitly choose signed versus absolute change, and the saved materials do not provide a separate time-stamped preregistration of that choice. The signed endpoint is implementation-defined, not a signed-versus-absolute choice explicitly written into the frozen text.

An absolute-change audit was added after held-out results were examined. The mean absolute marker-versus-sham probability change was **0.03344** (bootstrap 95% interval 0.02563 to 0.04236). Absolute movement from original averaged 0.03312 for marker redraw and 0.00686 for sham; their paired difference was 0.02626 (bootstrap interval 0.01816 to 0.03582). These post-hoc magnitude summaries discard direction and have no multiplicity adjustment. They do not supersede the signed contrast or establish a confirmatory effect.

![Signed and absolute held-out score changes](figures/heldout_endpoint_audit.png)

*Left: implementation-defined signed marker-minus-sham mean with participant-bootstrap 95% interval. Right: post-hoc absolute movement summaries with participant-bootstrap intervals. The absolute endpoints were added after held-out results were examined.*

## Label audit, review limitations, and scope

Source-label aggregation found 17 unique images with conflicting binary labels across associated pathology records. The code assigns a positive image label if any selected associated pathology is malignant; mixed-label participants count as malignant. This is a deterministic data rule rather than clinical adjudication.

Eligibility review used one AI visual reviewer with manual marker localization, making review single-reviewer and oracle-assisted. Pathology context was exposed before final decisions for 12 records, and expected side/view metadata was exposed before transcription was saved for 24 records. Forty-three decisions remain unresolved, and those participants were not scored. Independent pathology-blinded human review is needed before confirmatory claims.

The model was trained from scratch with a short five-epoch budget. The limited sample and held-out original AUROC of 0.589 mean classification performance is modest. Results do not establish clinical performance or utility. Marker removal and consistency-training comparisons were not completed and are not reported as findings.

## Reproducibility

The repository includes source scripts, pinned direct and full environment requirements, the frozen protocol and audit, aggregate-only tables, figures, and a synthetic smoke-test generator. It excludes mammograms, participant-level manifests, review sheets and annotations, edit variants, predictions, and checkpoints. Exact reproduction of the completed held-out evaluation requires a matching local CBIS-DDSM export plus the original frozen manifest, review decisions, per-case edit-check evidence and variants, and the locked ResNet-18 checkpoint. See the README and data-preparation guide.
