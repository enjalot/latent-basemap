# Compact basemap batch — morning summary

Updated November 06, 2026, 10:31 PM EST. Campaign date November 7 UTC; execution timestamps below are EST.

The batch completed all three studies on OpenAlex and MONET. **Learned routing now gives a compact map function that needs no source-neighbor lookup**, but reliable tight detail is still missing.

- **C1:** Local-density-weighted coordinate loss did not raise teacher retention and B15 together. Both point estimates fell in all four fine/global cells; most B15 intervals overlap zero. B2000 fell by 2.86–5.45 percentage points, with every interval below zero. This rejects the tested weighting recipe as an improvement, not neighborhood objectives as a family.
- **C2:** The complete learned package is **8,565,168 bytes per dataset**, plus runtime/code and caller preprocessing. Fine-level warm singleton placement is **6.439 ms on OpenAlex and 6.353 ms on MONET**, versus 13.089/13.410 ms with lookup routing. B2000 improves in all four cells; B15 changes remain unresolved and teacher-neighbor retention declines. At 4M references, learned B15 is only **0.246% [0.202, 0.293] / 0.415% [0.356, 0.475]**.
- **C3:** Sibling supervision raises sibling B2000 recovery by **0.044–0.130 points** against matched owned-positive training and meets the registered same-window B15 noninferiority margin in all four cells. However, **both continuations lose tight detail against the starting dense teacher**. SIB loses 0.815–1.848 B15 points; every paired interval is below zero. The relative sibling gain does not justify replacing the original teacher.

The original dense layouts remain the better tight-detail training targets. Keep the learned request function as a research baseline; do not adopt the weighted loss or promote either continued teacher. The large remaining student error leaves capacity, optimization and a more direct neighborhood objective unresolved. No additional fits were launched to spend the unused ceiling.

Headline quality comparisons and recovery/retention tables below use **fine level 64, global visibility, and the development panel**, crossing OpenAlex/MONET with 2M/4M references. Route-agreement panels and request timing samples are identified separately.

All intervals are pointwise 95% whole-family bootstrap intervals over the original 4,096 exposed development families (8,192 draws), conditional on these fitted instances. Other fitted/calibration panels and original-A/added-A/outside-A strata remain in per-profile summary.json. They do not measure seed uncertainty, simultaneous confirmation, upstream encoder exposure or navigation success. Recovery and teacher-retention percentages use the full target mass 15. Zero-B15 incidence and route agreement are percentages of queries. Differences are percentage points.


## Main contrasts

| Study | Dataset / refs | Metric | Difference, pp [95% interval] |
| --- | --- | --- | ---: |
| C1 SCALE−MSE | openalex / 2M | True B15 | -0.076 [-0.145, -0.007] |
| C1 SCALE−MSE | openalex / 2M | Teacher B15 retention | -0.096 [-0.177, -0.016] |
| C1 SCALE−MSE | openalex / 4M | True B15 | -0.041 [-0.094, 0.013] |
| C1 SCALE−MSE | openalex / 4M | Teacher B15 retention | -0.078 [-0.133, -0.023] |
| C1 SCALE−MSE | monet / 2M | True B15 | -0.047 [-0.142, 0.052] |
| C1 SCALE−MSE | monet / 2M | Teacher B15 retention | -0.078 [-0.169, 0.018] |
| C1 SCALE−MSE | monet / 4M | True B15 | -0.034 [-0.112, 0.042] |
| C1 SCALE−MSE | monet / 4M | Teacher B15 retention | -0.046 [-0.112, 0.023] |
| C2 LEARNED−FIXED | openalex / 2M | True B15 | -0.008 [-0.057, 0.037] |
| C2 LEARNED−FIXED | openalex / 2M | True B2000 | 1.693 [1.260, 2.131] |
| C2 LEARNED−FIXED | openalex / 4M | True B15 | 0.021 [-0.016, 0.057] |
| C2 LEARNED−FIXED | openalex / 4M | True B2000 | 1.213 [0.864, 1.572] |
| C2 LEARNED−FIXED | monet / 2M | True B15 | 0.042 [-0.003, 0.088] |
| C2 LEARNED−FIXED | monet / 2M | True B2000 | 1.136 [0.724, 1.546] |
| C2 LEARNED−FIXED | monet / 4M | True B15 | 0.008 [-0.021, 0.039] |
| C2 LEARNED−FIXED | monet / 4M | True B2000 | 0.651 [0.293, 0.993] |
| C3 SIB−OWN | openalex / 2M | Sibling B2000 | 0.130 [0.080, 0.186] |
| C3 SIB−OWN | openalex / 2M | Same-window B15 | -0.069 [-0.243, 0.107] |
| C3 SIB−OWN | openalex / 4M | Sibling B2000 | 0.075 [0.039, 0.116] |
| C3 SIB−OWN | openalex / 4M | Same-window B15 | -0.016 [-0.173, 0.138] |
| C3 SIB−OWN | monet / 2M | Sibling B2000 | 0.063 [0.015, 0.124] |
| C3 SIB−OWN | monet / 2M | Same-window B15 | 0.341 [0.060, 0.631] |
| C3 SIB−OWN | monet / 4M | Sibling B2000 | 0.044 [0.003, 0.096] |
| C3 SIB−OWN | monet / 4M | Same-window B15 | 0.109 [-0.154, 0.376] |

## Absolute unseen-point detail

| Dataset / refs | Map | True B15 % [95% interval] | Zero B15 % [95% interval] |
| --- | --- | ---: | ---: |
| openalex / 2M | MSE | 0.358 [0.299, 0.420] | 95.581 [94.922, 96.216] |
| openalex / 2M | SCALE | 0.282 [0.228, 0.337] | 96.777 [96.240, 97.314] |
| openalex / 2M | LEARNED | 0.350 [0.298, 0.409] | 95.410 [94.751, 96.021] |
| openalex / 2M | BASE | 6.597 [6.265, 6.945] | 57.251 [55.762, 58.740] |
| openalex / 2M | OWN | 5.668 [5.364, 5.983] | 60.889 [59.375, 62.378] |
| openalex / 2M | SIB | 5.599 [5.293, 5.916] | 61.572 [60.083, 63.013] |
| openalex / 4M | MSE | 0.225 [0.181, 0.272] | 97.144 [96.606, 97.632] |
| openalex / 4M | SCALE | 0.184 [0.146, 0.225] | 97.632 [97.144, 98.071] |
| openalex / 4M | LEARNED | 0.246 [0.202, 0.293] | 96.753 [96.191, 97.290] |
| openalex / 4M | BASE | 4.907 [4.629, 5.195] | 65.308 [63.867, 66.772] |
| openalex / 4M | OWN | 4.108 [3.849, 4.364] | 68.945 [67.529, 70.386] |
| openalex / 4M | SIB | 4.092 [3.835, 4.355] | 68.750 [67.334, 70.142] |
| monet / 2M | MSE | 0.715 [0.636, 0.796] | 91.431 [90.552, 92.285] |
| monet / 2M | SCALE | 0.667 [0.589, 0.750] | 92.358 [91.528, 93.164] |
| monet / 2M | LEARNED | 0.757 [0.677, 0.840] | 91.064 [90.161, 91.943] |
| monet / 2M | BASE | 12.639 [12.169, 13.108] | 35.840 [34.375, 37.378] |
| monet / 2M | OWN | 10.446 [10.018, 10.872] | 42.041 [40.552, 43.579] |
| monet / 2M | SIB | 10.790 [10.354, 11.237] | 41.602 [40.039, 43.115] |
| monet / 4M | MSE | 0.407 [0.352, 0.465] | 94.629 [93.945, 95.312] |
| monet / 4M | SCALE | 0.373 [0.314, 0.435] | 95.459 [94.824, 96.094] |
| monet / 4M | LEARNED | 0.415 [0.356, 0.475] | 94.678 [93.970, 95.361] |
| monet / 4M | BASE | 9.283 [8.900, 9.668] | 44.458 [42.896, 45.996] |
| monet / 4M | OWN | 7.450 [7.095, 7.811] | 51.831 [50.293, 53.369] |
| monet / 4M | SIB | 7.561 [7.209, 7.915] | 51.807 [50.269, 53.320] |

[C1 full six-budget recovery and retention](experiments/C1-learning.md) · [C2 routing, quality and request cost](experiments/C2-learning.md) · [C3 native sibling/within-window accounting](experiments/C3-learning.md).

Complete scalar CSV: `gsv:/data2/latent-basemap-research/compact-20261107/reports/all-profiles-and-contrasts.csv`. Complete artifacts: `gsv:/data2/latent-basemap-research/compact-20261107/`. `models/` retains model.pt, heads.pt and native coordinates; `coordinates/` retains query and 4M reference arrays. Standalone packages: `serving/openalex/` and `serving/monet/`.

## Failures and boundaries

Two C3 preparation attempts failed before fitting because the harness equated native fitted A ownership with query-like A routing. The repair uses native owner for graph/negative/frame semantics, preserves the registered anchor IDs, and keeps evaluation routing unchanged. Both failed attempts remain charged. No scientific arm was shortened or replaced.

All user-authorized studies retain OpenAlex and MONET, 2M A support, 2M/4M references, the same 6,656-query roster and six budgets. Sealed evaluation rows 255000+, confirmation sets and predecessor reserves stayed closed. MONET retains inherited 6M PCA exposure; with disjoint 2M A this is an 8M known preprocessing/support union, not newly isolated encoder exposure.

## Measured resources, verification and closure

Numerical execution ran **November 6, 2026, 10:03:33–10:22:41 p.m. EST**; the controller closed at **10:23:05 p.m. EST**. All dates here are EST; the campaign directory uses November 7 UTC. There were **113 task attempts: 111 completed and two repaired preparation failures**. All four C1 fits, two router fits and four C3 continuations reached their full registered horizons. All 72 profiles and 56 direct contrasts are retained.

- **GPU-stage time: 0.269274 hours / 8-hour ceiling** (969.385523 seconds).
- **CPU-core time: 0.981915 hours / 40-hour ceiling** (3534.895753 seconds).
- Approximately **2.003 GiB** retained in this batch. Final free space was **326.01 GiB on /data** and **447.48 GiB on /data2**, both above 60 GiB throughout recorded checks.

CPU measurement covers the systemd cgroup, including controller, numerical children and failures. Interactive authoring/review CPU is outside that measurement; inherited teacher, graph and truth construction is historical spending, not charged again. GPU-stage time covers full GPU child lifetimes, including load and insertion work; it is not integrated hardware utilization. Useful GPU work overlapped independent CPU scoring. Idle gaps were preparation/registration dependencies and the completed GPU roster; no unchanged filler fits ran.

Post-run checks passed: 96 exhaustive four-million-reference rank/top15 witnesses across both sources; eight independent A-radius witnesses; saved-model/head and native-layout replay; full native affine roundtrips; 100 input bindings authenticated; category sums reconciled; and exact singleton/bulk/reverse/duplicate serving equality on the registered calibration roster. These are implementation checks, not independent scientific replications. Full panels, severe inverse90 tails and undefined cases remain saved.

The two failed preparations occurred at **10:08:43 and 10:08:45 p.m. EST** and used about 4.003 total wall seconds, with zero GPU-stage time; their CPU remains in the total. Independent registration reviews passed after precision clarifications. [Independent final claims review passed](reviews/final-claims-review-v2.md) at **10:29 p.m. EST** after three wording corrections; the [root adopted the reviewed limits](reviews/root-claims-adoption.md). The systemd service is inactive, its queue is closed, and no further jobs or timers are scheduled. No commits or pushes.

