# W3 — positive ranks 100/250 at the fixed self-anchor recipe

Narrowing the positives lowers R0.1% by 0.350–0.527 percentage points in all four source/reference cells, with adverse paired intervals throughout. OpenAlex 4M R1% also worsens; the other three R1% changes and all four tail changes remain unresolved. The experiment does not recover the lost tighter-budget recall.

The two new fits change the active positive source ranks from 100/250/500/1000/2000 to 100/250. They retain the common W2 self-anchor recipe, full 2M bank, fixed negatives, E1 initialization, coordinate labels, coefficient, frame, optimizer and 458,752-update horizon. The narrower recipe has common point utility 0.821856, versus 0.823882 for its five-rank control and 0.830782 for unchanged E1.

Against five-rank self anchoring, the four paired source/reference comparisons are: R0.1%: 4 adverse; R1%: 1 adverse, 3 unresolved; tail10%: 4 unresolved.
Against unchanged E1, the four paired source/reference comparisons are: R0.1%: 4 adverse; R1%: 2 beneficial, 2 unresolved; tail10%: 4 beneficial.
Against fixed M1, the four paired source/reference comparisons are: R0.1%: 4 adverse; R1%: 4 unresolved; tail10%: 1 beneficial, 3 unresolved.

The strict all-four-cell M1 criterion is not met. These are pointwise intervals on the original exposed development families, conditional on one fit. They do not establish equivalence for unresolved differences or a general plateau. The contrast changes positive-scale sampling at a held numerical coefficient; it can also change gradient strength. Same generator seeds and call shapes do not establish identical complete realized streams across categorical ranges.

| Narrow scale minus control / source / references | R0.1% pp [95%] | R1% pp [95%] | Tail10% pp [95%] |
| --- | ---: | ---: | ---: |
| Five-rank self / openalex / 2M | -0.4150 [-0.7129, -0.1237] | -0.1953 [-0.4313, 0.0407] | 0.0700 [-0.0879, 0.2376] |
| Five-rank self / openalex / 4M | -0.5273 [-0.8382, -0.2181] | -0.2799 [-0.5241, -0.0358] | 0.0928 [-0.0830, 0.2669] |
| Five-rank self / monet / 2M | -0.4134 [-0.7536, -0.0700] | 0.0326 [-0.1888, 0.2604] | 0.1286 [-0.0407, 0.2913] |
| Five-rank self / monet / 4M | -0.3499 [-0.6917, -0.0065] | 0.1042 [-0.1188, 0.3369] | 0.0960 [-0.0618, 0.2507] |
| Unchanged E1 / openalex / 2M | -3.7142 [-4.0853, -3.3496] | 0.6527 [0.3825, 0.9245] | -0.9049 [-1.1068, -0.7031] |
| Unchanged E1 / openalex / 4M | -3.6621 [-4.0430, -3.2747] | 0.4264 [0.1400, 0.7113] | -0.7585 [-0.9505, -0.5648] |
| Unchanged E1 / monet / 2M | -3.6670 [-4.0706, -3.2601] | 0.2051 [-0.0407, 0.4541] | -0.3548 [-0.5160, -0.1937] |
| Unchanged E1 / monet / 4M | -3.5221 [-3.9258, -3.1217] | 0.1986 [-0.0521, 0.4525] | -0.3532 [-0.5241, -0.1904] |
| M1 / openalex / 2M | -5.4850 [-6.0563, -4.9007] | 0.1953 [-0.2946, 0.6738] | -0.4785 [-0.8561, -0.0977] |
| M1 / openalex / 4M | -5.5436 [-6.1572, -4.9137] | -0.0228 [-0.5290, 0.4704] | -0.3809 [-0.7715, 0.0065] |
| M1 / monet / 2M | -4.3913 [-4.9137, -3.8770] | -0.0505 [-0.4492, 0.3451] | -0.0781 [-0.3857, 0.2246] |
| M1 / monet / 4M | -4.3001 [-4.8210, -3.7907] | 0.0456 [-0.3532, 0.4541] | -0.1530 [-0.4622, 0.1497] |

Request packages are 14,189,695 bytes for OpenAlex and 14,189,695 for MONET. Warm CUDA singleton medians are 4.914 and 5.119 ms. Canonical-input placement needs weights/frame only, with no router, fine head or source-neighbor lookup. Encoder/PCA/runtime are excluded. All primary estimates, other budgets, tail intervals and request metadata are in [the learning page](pair-scale-learning.md) and linked CSV.

All 14 W3 tasks passed. Post-run checks verified the selected ranks, all 16 saved first-event endpoint witnesses per source, exact control-bank identity, same-source initialization/coefficient/zero-warmup state, anchor/frame bindings and saved request artifacts. These first-event witnesses are not an exhaustive sampling or uniformity audit. The saved fit records report these clipped-update counts (OpenAlex, MONET): [0, 0]. W3 used 0.829212 GPU-stage hours, including 0.818064 fitting hours. Cumulative completion totals are 7.146493 GPU-stage, 6.431774 fitting and 10.991755 CPU-core hours. There were no W3 failures; earlier failures remain charged.

Both sources, 2M direct support, 2M/4M references, all 6,656 panel rows and six budgets remain fixed. Warm models inherit E1’s 4M support and 650,874 historical updates; M1 teacher exposure is separate from new fitting. Sealed rows 255000+, confirmation sets and predecessor reserves remain closed. Independent scalar claims review passed; root adopts these bounded claims. Numerical verification remains root-owned.
