# Actual corridor points: encoder support and matched controls

**Machine:** GSV  
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/support-v2/`; [gallery](http://gsv.local:5194/band-review.html#support-v2).

## Findings

The follow-up separates three cases. The gym corridor preserves nearly all encoder-k15 neighbors within B250, and almost all of its encoder-k60 neighborhood mass lies in the union of the two endpoint supports. This supports a coherent connection around those seeds. Fine ordering remains imperfect: at the 200K reference, gym B15 is only about .30–.36 across these heads despite B250 near 1.

In the mixed region and clothing corridor, 98.85% and 99.97% of encoder-k60 neighbor mass respectively belongs to neither endpoint support. Their apparent position between the probes therefore does not establish semantic indecision between those probes. The spatial endpoints may simply be poor descriptions of the intervening content.

The clothing cohort's 12M PCA B250 is .8792 versus .9056 for controls, a descriptive deficit of 2.64 percentage points. Its saved 3D twin reaches .9181, up 3.89 points; the 6M twin also improves. This is an operational comparison, not an isolated dimensionality effect. The mixed-region cohort has B250 .8389 on its selecting 6M head, above controls .7764. The earlier handpicked center examples were different rows, so their lower recall cannot be generalized to the whole extracted corridor.

Four axial representatives per case were inspected without selecting by quality. Gym samples show gym interiors/equipment; clothing samples show outerwear modeled or photographed against simple backgrounds. The mixed corridor includes horses, a carriage/street scene and a decorated toy. This small panel illustrates heterogeneity but does not certify semantics for every corridor image. Controls include unrelated visual content, as expected from source/density rather than semantic matching.

Local edge thresholds are reference-sensitive. For the gym case on its selecting2M head, the directed>1.25-distance fraction changes from 0/720 map edges at 50K to 76/720 at 200K, while B250 stays near 1. The relative radius shrinks as reference density increases. That threshold must not be treated as a universal artifact detector; support, fine ordering, distance distortion and dimensional comparisons need to be read together.


Three purposive regions were fixed before this follow-up: cases 3, 4 and 10. A thin rectangle extends ±3 original survey r32 along the principal axis and ±.5 r32 perpendicular. Every corridor ID is retained; 48 rows/case are sampled uniformly after excluding the original survey. These counts are window occupancies, not numbers of bands or comparable prevalence estimates.

Each sampled row is paired to a unique ordinary survey row (linearity32<.8, outside 8 original radii), matched exactly on provenance source and selecting-head training membership, then nearest log map-r32. Matching does not control image semantics or encoder density. Matching is only for the selecting head; other heads can retain membership imbalance. Query self IDs are excluded from reference neighbors.

| Case | Selecting head | Corridor rows | B250 corridor | B250 controls | Difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 | dino2m | 57,459 | 0.995833 | 0.838889 | +0.156944 |
| 4 | dino6m | 452,786 | 0.838889 | 0.776389 | +0.062500 |
| 10 | dino12m_pca | 72,179 | 0.879167 | 0.905556 | -0.026389 |

## Endpoint-seeded encoder support

Endpoint seeds are encoder medoids of the original map-probe groups; top256 reference neighbors define their support. Seeds remain map-selected in origin. Shared support means overlap of these neighborhoods, not a semantic probability. Similar affinity to A/B when neither is close is not evidence of ambiguity.

| Case | A-only k60 mass | B-only | Shared | Neither | Endpoint Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.265972 | 0.125347 | 0.605903 | 0.002778 | 0.261084 |
| 4 | 0.011458 | 0.000000 | 0.000000 | 0.988542 | 0.000000 |
| 10 | 0.000000 | 0.000347 | 0.000000 | 0.999653 | 0.001957 |

## Measurement limits

- All six heads use the same query IDs and reference IDs. Recall uses exact normalized full 1536-dimensional DINO k15; map budgets are 15/63/250.
- The directed edge diagnostic examines map-k15 edges, their encoder-k60 membership, and Euclidean distance divided by the query encoder d60. No symmetric-neighbor claim is made. Continuous ratios accompany the 1.25 threshold.
- Reference 50K is a seeded uniform subset of 200K. B250 is reference-specific; compare B63/50K with B250/200K for similar reference fractions. Endpoint supports are rebuilt per reference, so this also changes their definition.
- Controls condition on map density and shape. Differences are descriptive associations; none identifies a semantic cause or a head-size causal effect. There are only three purposive regions, no population confidence interval or estimate of band prevalence.
- Raw IDs, per-query neighborhoods/metrics, source/membership matching and exact protocol remain in the asset directory. CPU resource ceiling 8GiB, 2 cores; no GPU training.

## Verification

The CPU job completed in 58.3 seconds with no GPU access. An independent bounded NumPy audit reproduces selected exact encoder neighbors and all six heads’ map neighbors, all 648 aggregate mean/delta values, and support partitions. Metric differences are at most 2.4e-7 from floating-point arithmetic. [Independent audit](2026-09-11_band-support/independent-audit.json). Chromium verified the new section and all 26 new images. [Browser receipt](2026-09-11_band-support/browser-audit.json).

The next discriminating experiment would hold the local image cohort fixed and compare encoder-derived groups, fine ordering and sensitivity across a controlled 2D/3D pair or a bounded local map. These results do not justify repelling every visually thin connection.
