# What does native-map serving actually cost?

**Complete; independently reviewed and adopted by the manager.** The earlier roughly 13-fold 3D/2D singleton gap does not persist in the registered paired processes. Current uninstrumented single requests take about 8.1–8.4 ms in 2D and 11.2–12.4 ms in 3D. This changes the cost assessment; it does not identify why the old processes were slower.

## What did we test?

F5COST holds the completed coarse 2M native maps, inputs, routing, insertion law and frame arithmetic fixed. Each source keeps both dimensions resident in one process, using the original 1,024 calibration queries, batches 1/32/256, eight starts and three repeats. Dimension order alternates within each phase. There are 144 uninstrumented requests and 144 instrumented requests per source, with 13,872 instrumented point observations. The original uninstrumented request is the operating-cost anchor. The instrumented copy invokes the original placement and solver functions. All outputs match the saved full-calibration projection exactly.

No fits, ranks, quality outcomes or numerical algorithms changed. Constructor order is 2D then 3D for OpenAlex and the reverse for MONET. Requests reuse a fixed roster; these are empirical timing observations, not independent workload samples.

## What changed?

Times below are whole-request medians in milliseconds. Batch times cover the entire batch, not one point.

| Source | Map | Batch 1, ms | Batch 32, ms | Batch 256, ms | Constructor, s |
| --- | --- | ---: | ---: | ---: | ---: |
| openalex | 2D | 8.053 | 34.274 | 42.845 | 7.567 |
| openalex | 3D | 11.207 | 37.426 | 46.199 | 11.707 |
| monet | 2D | 8.361 | 35.351 | 44.200 | 18.947 |
| monet | 3D | 12.425 | 39.286 | 48.475 | 20.143 |

Median paired singleton 3D/2D ratios are 1.357 for OpenAlex and 1.497 for MONET; median paired differences are 2.766 and 4.276 ms. The paired ratio is the median of request ratios, not the ratio of medians. At batch 256 the median paired ratios are 1.086 and 1.096. The old 3D observations of 125.762/108.131 ms and old 2D observations of 9.708/7.737 ms remain in the record. The new paired result does not support treating that old gap as an inherent dimensional penalty.

## What did we learn about the cost?

Instrumented singleton component medians, in milliseconds:

| Source | Map | Root NN | Owner NN/gather | Placement total | Nested solver | Placement other |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| openalex | 2D | 1.728 | 1.936 | 3.076 | 0.057 | 3.018 |
| openalex | 3D | 1.481 | 1.969 | 6.496 | 0.074 | 6.428 |
| monet | 2D | 1.898 | 2.227 | 3.975 | 0.068 | 3.907 |
| monet | 3D | 1.862 | 2.217 | 8.108 | 0.076 | 8.034 |

The solver itself is a small component here. Most of the placement time is outside the solver: weights, initial interpolation, conversion of the full native layout to FP64, argument conversions and checks. That residual is larger for 3D. It does **not** isolate conversion time. Component medians do not add to the median total, and the nested solver must not be counted twice. Extra synchronization and timing dispatch make instrumented totals distinct from the uninstrumented anchor.

The instrumented singleton solver accepts about 22.8–25.6 steps on average across cells. Full per-point nine-column solver records, backtracks and stopping codes are retained for every batch. Different native geometries remain part of the dimension comparison. Caching immutable conversions is a plausible computational follow-up, not a demonstrated optimization or explanation of the historical discrepancy.

The native representation is still large: each map retains a 6,370,113,024-byte lookup payload. The pair retains 12,740,226,048 bytes, with a deduplicated constructor file union of about 6.255 GB, roughly 19.6 GB host peak RSS and 13.3–13.4 GB peak allocated device memory. These measure different objects. Both maps reside together in this diagnostic, so paired peak memory is not a single-map deployment estimate. Encoder/PCA inference, controlled disk-cold construction and parent-process startup are excluded from the canonical 768-dimensional request API.

## How certain are we, and what remains unanswered?

Implementation validity is supported by unchanged numerical actors and exact outputs throughout the full roster. The component evidence supports a narrower mechanism claim: non-solver placement work and lookup dominate these singleton requests. It does not establish which component caused the earlier 100+ ms measurements. Cache state, simultaneous residency, shared host load, allocator behavior, constructor order and fixed phase order remain possible contributors.

Application utility is unchanged by this timing-only study. The source-quality, coverage, density, movement and severe-tail profiles remain those of F5S/F5V. Promotion readiness is unassessed: these repeated calibration requests are not a production workload or reliability study. No seed or task robustness follows from exact replay.

The next distinguishing observation for a cost investment would be a paired unchanged-output implementation that caches the immutable conversion, with full dependency/startup accounting and a representative request workload. To explain historical variance, a separately registered process/load/cache comparison would be needed. Neither is required to accept the present computational result, and neither takes priority over unresolved map utility merely because it is easy to optimize.

## Artifacts and spending

[Frozen card](../registrations/F5COST-v1.json), [independent source/cost review](../reviews/F5COST-manager-source-cost-review-v1.json), [complete timing/component results](/data2/latent-basemap-research/seams-20261105/coarse-serving-cost/complete/result.json), [independent manager adoption](../reviews/F5COST-manager-scientific-adoption-v1.json). Artifact root: `gsv:/data2/latent-basemap-research/seams-20261105/coarse-serving-cost/`.

All three producers completed: **82.034200 CPU seconds and 84.038774 aggregate GPU-stage seconds**. Preparation, independent review and this publication are separately charged once. Inherited fits and prior serving measurements remain separately attributed and are not charged again.
