# Protocol lock v1 — Same Mammogram, Different Marker

Frozen after development checks and before held-out marker review. No test predictions have been read.

## Intervention

The marker edit replaces the approved view/laterality marker inside its reviewer-approved half-open `x0,y0,x1,y1` box with the exact reviewer-confirmed transcription, rendered horizontally after filling the box with the median surrounding background. Pixels outside the box remain unchanged. The sham uses a separate same-size, text-free off-tissue box with a smooth feathered low-frequency luminance perturbation. Its amplitude is tuned so sham-to-marker L1 change is 0.8–1.2 at native resolution and after full-frame bilinear resize to 224×224. The sham must leave the original marker pixels unchanged. Both edit boxes must have zero overlap with the conservative tissue mask at native and 224×224, and protected tissue pixels must be exactly identical before and after both edits at both resolutions.

## Held-out eligibility

The test split contains 349 distinct participants. For each, choose one test image before visual inspection using the lexicographically smallest SHA256 of `202608|participant_id|jpeg_path`. This selection does not use pixels, marker findings, labels, or model predictions. Participant class is the maximum binary label over that participant’s test manifest rows (1=malignant; 0=non-malignant); mixed-label participants are separately flagged and count as malignant for planning.

An image is eligible only when a reviewer confirms a complete readable marker burned into the JPEG; visible laterality and view that explicitly match metadata; exact transcription; no clip or lesion annotation in the marker region; a complete half-open box entirely outside conservative breast tissue at native and 224×224; marker readability at 224×224; and an available separate text-free off-tissue sham box meeting the same mask and magnitude requirements. Count at most one image per participant. Eligibility is reviewed before any model predictions are generated or read.

## Feasibility gate

Proceed to locked evaluation only with at least 171 eligible participants total and at least 30 participants in each binary pathology class. If the gate fails, any training or evaluation is exploratory and reported with the observed eligibility shortfall.

The machine-readable specification, exact provenance hashes, and development evidence are in [`protocol_lock_v1.json`](../configs/protocol_lock_v1.json).
