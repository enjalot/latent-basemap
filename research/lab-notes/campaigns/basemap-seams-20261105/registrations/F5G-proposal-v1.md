# F5G: error at the teacher-neighborhood scale — prospective proposal

This saved-array diagnostic asks whether the corrected F5R students are accurate at the scale of the teacher's usable neighborhoods. It is motivated by already exposed F5R results. It creates no fit, model request, source query, ranking, reference scan, new random stream, or promotion gate. The manager has not admitted execution.

The full roster is both sources × five arms × two checkpoints (16,384/32,768) × two levels (16/64) × owned/global views × 2M/4M references: **160 logical student cells**. Each uses all original 6,656 queries, separately reporting development, fitted A/B/C, and calibration, including native-teacher-support and other-input subsets within each panel. Empty subsets remain visible. Existing full-2M training-fidelity summaries provide context; this does not invent a training-query neighbor roster.

For each cell, the radius is the square root of the saved teacher's fifteenth squared map distance. The numerator is an FP64 Euclidean displacement between saved student and teacher **common-display coordinates**. The earlier parent-scale normalized error is not reused as a display-distance numerator.

The worker also gathers the already saved teacher-neighbor reference positions. It reports reference displacement, relative pair-vector displacement, and absolute pair-distance distortion, each by per-query mean/max and relative to the same radius. Relative displacement removes a common translation of query and references; query error alone cannot do that. This component is part of the complete proposed roster. It never searches for other neighbors.

Short teacher sets have undefined primary r15 ratios, with their last available radius and count retained separately. For a full set, positive error over zero radius is +infinity; exact match over zero radius is explicitly undefined 0/0, with its own count. Per-panel/support denominators preserve empty, short, zero-radius and undefined observations.

The existing stable-ID teacher-top15 retention is checked and reused. Fixed ratio bins summarize its association with source B15/B250/B2000 recovery, zeros, coverage and inverse90. Bins are [0,.25), [.25,.5), [.5,1), [1,2), [2,4), [4,infinity), infinity, and undefined. Pearson summaries use explicitly counted finite pairs and remain undefined for constant or undersized subsets. These are adaptive conditional associations, not causal explanations.

A single 320-column bootstrap/source replays and hashes the original 8,192 F5R family draws, using sorted 4,096 development families and original interval indices 204/7987. Four endpoints cover query/radius, mean reference/radius, mean relative-vector/radius, and existing retention. The saved columns support 64 architecture, 40 checkpoint and 40 density paired contrasts/source. Any undefined resample leaves the full-population interval undefined; no conditional-valid interval silently replaces it. Other panels and support strata are descriptive, without new bootstrap families.

Density summaries authenticate identical query coordinate error across 2M/4M. A changing radius or teacher-neighbor set is not map motion; current source truth also changes. Error on the saved teacher neighbors omits outside competitors and local ordering margins. Neither a large nor a small ratio establishes rank instability or stability. No model-family rejection, hidden-information diagnosis, optimization attribution, natural arrival claim or gate change follows from these summaries.

## Complete prospective cost

| Consumer | Count | CPU bound each | Total |
|---|---:|---:|---:|
| Saved-coordinate extraction and all-panel associations | 10 | 30 s | 300 s |
| Original-draw replay and paired intervals | 2 | 90 s | 180 s |
| Complete-roster summary | 1 | 20 s | 20 s |
| Preparation/review/publication bound | — | — | 30 s |
| Failure and I/O reserve | — | — | 70 s |
| **All-in ceiling** | | | **600 CPU s / 0 GPU s** |

Each task bound includes its closure time. Extraction/uncertainty use one thread and at most 2 GiB host; completion uses 1 GiB. Prospective retained and scratch ceilings are each 1 GiB. The selected input file metadata totals about 2.28 GB before repeated per-worker authentication; this hashing cost is included. Numerical work gathers only the saved positions.

The empirical anchor is the ten completed F5R diagnostics at 21.254343 CPU seconds, which included full-training summaries and original fidelity bootstraps. F5G has more bootstrap columns and reference gathers. Its bounds are extrapolations, not measured F5G runtime. No numerical pilot has run.

Admission must preserve all already admitted remaining work and closeout under the original 60 CPU/11 GPU-stage hour limits and original deadline. The new 600-second ceiling is inclusive, not a fixed accounting charge. Actual failures remain charged; an incomplete diagnostic cannot be presented as complete or used to reject a family.

## Prepared interface

- \`runtime/neighborhood_error.py\`: \`extract(spec)\` or \`--spec PATH\`.
- \`runtime/neighborhood_error_analysis.py\`: \`uncertainty(spec)\`, \`complete(spec)\`, or \`--action … --spec PATH\`.
- \`registrations/F5G-input-bindings-v1.json\` pins corrected targets, projections, diagnostics, all 176 input profiles and original query/reference identities.
- \`F5G-proposal-v1.json\` contains all 13 prospective task rows, limits and exact source hashes. A spec supplies its registration and input-manifest bindings; downstream specs additionally bind completed extraction/uncertainty results.

Only standard-library AST and metadata inspection has been performed. The independent reviewer authored this proposal and source at the manager's request; the manager and a distinct source reviewer will assess it. That authorship is not independent confirmation of implementation correctness. Old implementation-invalid F5 fine/student results remain excluded; the previously authenticated eight coarse-teacher aliases are the only inherited profile reuse.
