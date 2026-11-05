# Frozen study protocol and analysis record

## Study question

For the same mammogram, does replacing a readable laterality/view marker with a standardized, same-meaning redraw change a supervised malignancy model's score beyond a magnitude-matched off-tissue sham edit?

## Frozen marker intervention

Protocol v1 was frozen after nine development cases passed pixel and mask checks and before held-out marker review. The marker edit fills a reviewer-approved half-open `x0,y0,x1,y1` marker box with the median surrounding background and renders the exact reviewed side/view text horizontally. The sham changes a separate, text-free off-tissue patch with a smooth low-frequency luminance field. Sham-to-marker L1 change must be 0.8–1.2 at native and bilinear 224×224 resolution. Both edit boxes must have zero overlap with the conservative tissue mask at both resolutions. Protected tissue pixels must remain exactly unchanged, and the sham must preserve original marker pixels.

## Held-out selection and eligibility

The frozen test partition contains 349 participants. One image per participant was selected before visual review by the lexicographically smallest SHA256 of `202608|participant_id|jpeg_path`. This selection does not use pixels, marker findings, labels, or predictions. Participant pathology class is the maximum binary label across that participant's test rows. Mixed-label participants count as malignant for planning.

Eligibility requires a complete readable marker burned into the JPEG, explicit agreement with frozen laterality and view metadata, exact transcription, no clip or lesion annotation in the marker region, a complete reviewer-approved box outside conservative tissue at native and 224×224 resolution, readability after 224×224 resize, and a separate text-free sham that passes the frozen mask and magnitude checks. At most one image per participant is included. Ambiguous or unreviewed decisions stay pending and are not eligible.

## Feasibility gate

The locked target is at least 171 eligible participants total and at least 30 participants in each binary pathology class. The total target uses a worst-case standard deviation of 1 for a paired endpoint in [-1,1], a 95% normal approximation, and confidence interval half-width 0.15:

`ceil((1.96 × 1 / 0.15)^2) = 171`

If the gate fails, model training or evaluation is exploratory. The frozen gate failed: 78 confirmed includes, 228 excludes, and 43 pending. Even if every pending case qualified, the maximum cohort would be 121, 50 below target. Confirmed includes comprise 56 non-malignant and 22 malignant participants.

## Development model comparison and lock

ResNet-18 was the planned primary model. A train/validation-only comparison also included a compact CNN and a 32×32 grayscale pixel logistic regression baseline. The neural models were initialized from scratch and trained for five epochs with AdamW (`lr=1e-4`); each training participant contributed equal total loss weight across their images. The checkpoint was selected by lowest validation BCE. Validation used one deterministic image per participant and the participant-level maximum binary label.

The ResNet-18 remained primary. Its best checkpoint was epoch 3 of 5. The operating threshold was set before held-out inference by maximizing Youden J on validation participants; ties choose the threshold nearest 0.5, then the lower threshold. The locked threshold is 0.5806064184. The candidate comparison schedule is a development analysis and does not alter the frozen image intervention or eligibility criteria.

## Held-out endpoint as implemented

Only the 78 confirmed includes were scored. Excluded and pending cases were not sent to the model. The evaluation implementation reported the signed participant-level contrast, predicted malignancy probability for the marker-redrawn image minus the probability for the matched-sham image, as primary. Secondary paired contrasts compare each edited condition with the original. The study reports a two-sided 95% t interval, a participant-bootstrap percentile interval, and the frozen normal-approximation interval. Classification metrics use the validation-locked threshold. The frozen v1 text does not explicitly choose a signed or absolute marker-versus-sham endpoint; see the audit note below.

All evaluation is exploratory. The confirmed malignant subgroup has 22 participants, below the class minimum of 30. The results do not establish clinical performance or clinical utility.

## Review and interpretation limits

Eligibility review used one AI visual reviewer with manual marker localization, making the review oracle-assisted. Pathology context was exposed before final decisions for 12 records; expected side/view metadata was exposed before transcription was saved for 24 records. Forty-three decisions remain unresolved and were not scored. Independent pathology-blinded human confirmation is required before confirmatory claims.

The marker redraw changes font/orientation appearance as part of the intervention. The paired contrast does not isolate typography from every visual implementation cue. Eligibility also requires a readable, matching marker, so this selected cohort may not represent all mammograms or sites.


## Endpoint implementation and audit note

Protocol lock v1 defines paired score endpoints and interval reporting but does not explicitly state whether the primary marker-versus-sham summary is signed or absolute. The evaluation implementation reported the signed participant-level contrast `p(marker redraw) - p(sham)` as primary before inference was summarized. Treat this as implementation-defined, not as an explicit signed-versus-absolute preregistration in the frozen text; the saved record does not independently establish a time-stamped preregistration of that choice. The absolute-change comparisons in [`endpoint_audit.csv`](../results/aggregate/endpoint_audit.csv) were added after held-out results were examined and are descriptive. See [the analysis audit](analysis_audit.md).
