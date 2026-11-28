# Overnight basemap research — November 4–5, 2026

Updated **November 05, 2026, 04:24 AM EST**. Due November 5, 11 am EST.

All **95 queued stages and 14 full fits** are complete: six E2 heads reached 59,626 successful updates each, and eight E1 configurations reached 16,384 updates in each of 16 windows. All arms, both sources and both reference sizes were retained. Models, native resume state, heads and coordinates are saved. Both completion audits and independent scientific claim reviews passed. [Resource closure](/data2/latent-basemap-research/next-20261105/reports/closure.json).

Settled spending: **4.534/11 GPU-stage hours**, **7.459/60 CPU-core hours**. Active tasks not yet settled: none. Inherited training/PCA/graphs are separately attributed and not recharged as new work. No commits or pushes.

## E1: local ordering in fixed windows

E1 completed all eight full fits at 16,384 successful updates per window, with matched events, fixed membership and passing saved-model witnesses. The primary 2D benefit was not established: fuzzy L1 was near L0 and ranking L2 reduced B15 on both sources. Secondary L1/3D improved 2M B15 by 1.864 pp [1.668, 2.064] on OpenAlex and 5.195 pp [4.834, 5.565] on MONET, meeting the registered two-source benefit screen and broader utility guards. Ranking trades tight-budget performance for broader recovery: L2/3D exceeds L1/3D at the 1% budget by 4.110 and 2.428 pp. Large alternate-chart disagreements remain in the seam band; exact-boundary continuity was not measured, and gauge drift and off-window extrapolation remain unresolved. These conditional, pointwise results neither establish a universal 2D limit nor promotion readiness.

[Question-level learning record](../experiments/E1-learning.md) · [Independent scientific review](../reviews/E1-scientific-claims-review-v1.md).

| Source | Contrast | Output role | 2M B15 (pp; 95% CI) | 4M B15 (pp; 95% CI) | Per-source 2M B15 screen |
| --- | --- | --- | --- | --- | --- |
| openalex | L1-L0-d2 | 2D primary | -0.133 [-0.272, 0.005] | 0.013 [-0.099, 0.124] | benefit margin not met in this comparison |
| openalex | L1-L0-d3 | 3D secondary | 1.864 [1.668, 2.064] | 1.414 [1.255, 1.577] | benefit margin met |
| openalex | L2-L0-d2 | 2D primary | -0.882 [-1.016, -0.750] | -0.547 [-0.648, -0.448] | benefit margin not met in this comparison |
| openalex | L2-L0-d3 | 3D secondary | 0.257 [0.103, 0.413] | 0.272 [0.148, 0.397] | benefit margin not met in this comparison |
| openalex | L2-L1-d2 | 2D primary | -0.749 [-0.876, -0.625] | -0.560 [-0.656, -0.467] | benefit margin not met in this comparison |
| openalex | L2-L1-d3 | 3D secondary | -1.606 [-1.810, -1.406] | -1.143 [-1.305, -0.985] | benefit margin not met in this comparison |
| monet | L1-L0-d2 | 2D primary | 0.103 [-0.184, 0.392] | 0.208 [-0.016, 0.436] | benefit margin not met in this comparison |
| monet | L1-L0-d3 | 3D secondary | 5.195 [4.834, 5.565] | 4.080 [3.783, 4.380] | benefit margin met |
| monet | L2-L0-d2 | 2D primary | -2.549 [-2.834, -2.267] | -1.546 [-1.755, -1.341] | benefit margin not met in this comparison |
| monet | L2-L0-d3 | 3D secondary | 1.465 [1.136, 1.792] | 1.392 [1.130, 1.654] | benefit margin met |
| monet | L2-L1-d2 | 2D primary | -2.651 [-2.923, -2.380] | -1.755 [-1.965, -1.548] | benefit margin not met in this comparison |
| monet | L2-L1-d3 | 3D secondary | -3.730 [-4.090, -3.377] | -2.689 [-2.993, -2.384] | benefit margin not met in this comparison |

The primary 2D question requires a benefit on both datasets in the same arm, with identical coverage. The 3D comparison is registered secondary evidence. See the [E1 report](../experiments/E1-local-ordering.md) for the full roster, all six budgets, both densities, arrivals, seams and validity review. Unavailable paired results are unresolved.

## E2: matched heads on a shared frozen trunk

All six frozen-trunk fits completed 59,626 updates on 2M support. MONET O6−M256 gains 0.994 pp B15 (95% [0.762, 1.227]) and passes the broad-budget and zero-recovery guards; OpenAlex gains 0.368 pp [0.220, 0.518], below the unchanged 0.5 pp point margin. O6 does not meet that margin against A2 on either source. Broad-budget gains coexist with substantial zero recovery, and 4M fixed-budget losses reverse at proportional budgets. This supports the complete O6 head allocation on fixed inputs, not an isolated operator effect or a causal explanation of historical joint training. The next discriminators are mixer-by-decoder allocation and matched frozen/joint contrasts at the same 2M support, with measured cost: O6 updates cost roughly 2.1–2.25× M256. Promotion and deployment performance remain unassessed.

[Question-level learning record](../experiments/E2-learning.md) · [Independent scientific review](../reviews/E2-scientific-claims-review-v1.md).

| Source | Contrast | 2M B15 (pp; 95% CI) | 4M B15 (pp; 95% CI) | Per-source 2M B15 screen |
| --- | --- | --- | --- | --- |
| openalex | O6-A2 | -0.090 [-0.249, 0.070] | -0.033 [-0.166, 0.101] | benefit margin not met in this comparison |
| openalex | O6-M256 | 0.368 [0.220, 0.518] | 0.225 [0.101, 0.352] | benefit margin not met in this comparison |
| monet | O6-A2 | 0.291 [0.054, 0.531] | 0.090 [-0.114, 0.295] | benefit margin not met in this comparison |
| monet | O6-M256 | 0.994 [0.762, 1.227] | 0.757 [0.560, 0.955] | benefit margin met |

The [E2 report](../experiments/E2-frozen-trunk.md) separates complete head-design evidence from the historical joint-training question. A vanished old gain cannot by itself establish a joint-training mechanism.

## What did not run

P2's condition did not occur: E1 assets, code and registration were ready during E2 training. P2 remains untested in this batch. M4's requested decomposition already exists and is [reconciled as inherited evidence](../experiments/M4-inherited-decomposition.md), not counted as a new matched 2M experiment. No new selector, dataset, confirmation or sealed reserve was opened.

## Next investigations

The [proposed next experiments](../next-investments.md) distinguish three open mechanisms: removable chart-frame disagreement versus incompatible local geometry; neighborhood-scale mismatch in the ranking objective versus a 2D capacity limit; and mixer behavior versus decoder allocation in E2. They use both datasets and preserve the 2M minimum. No additional batch is admitted here.

## Measured spending

| Settled work | GPU-stage h | CPU-core h |
| --- | --- | --- |
| E1: local maps and evaluation | 1.008 | 2.109 |
| E2: heads, shared preparation and evaluation | 3.526 | 5.339 |
| Other bounded stages | 0.000 | 0.000 |
| Supervisors, reports and independent review | 0.000 | 0.010 |

Shared roles, frozen-feature caches and source truth are charged once under E2 and reused by E1. E1's total is therefore its incremental overnight cost, not the cost of reproducing its inherited dependencies from scratch. Failed attempts, probes, exports and evaluation are included when present.

GPU stages ran from **November 4, 11:15 pm EST to November 5, 3:49 am EST**. Stage occupancy was 99.3% of that interval; it includes loading and export, not just GPU computation. CPU analysis ran concurrently. The complete studies cost less than the prospective 4.78-hour E2 and 1.64-hour E1 forecasts; no arm or training horizon was shortened. Remaining ceilings are not spending targets.

Free space is 327.5 GiB on `/data` and 505.6 GiB on `/data2`, above both 60 GiB floors. The largest settled task retains 0.930 GiB of evidence against the 2 GiB limit; the largest settled scratch allocation is 13.351 GiB against 20 GiB. These are per-task settlement measurements, not continuously measured peaks.

## Failures and limitations

No settled numerical task failure is currently recorded. An early controller dependency-status mismatch was repaired before GPU admission; it produced no scientific outcome or wasted GPU fit.


All intervals are conditional, pointwise development-family intervals for one fitted realization. Promotion is unassessed. MONET inherits 6M PCA information in addition to its 2M control support. Fixed local windows do not establish a continuous global map; their seams and coverage limits are reported separately.

The OpenAlex row boundary was reconciled before execution: `[255000,260000)` is the sealed interval in the legacy pool, while the authenticated 2M training role comes from the larger candidate store and excludes that entire legacy evaluation pool plus protected family closure. The [registration review](../reviews/E2-scientific-registration-review-v1.md) records the namespace evidence. Sealed and confirmation roles stayed closed.

[Stable entry](../README.md) · [journal](../journal.md) · [accounting](/data2/latent-basemap-research/next-20261105/reports/resource-accounting.json) · [durable queue](/data2/latent-basemap-research/next-20261105/queue) · [job receipts](/data2/latent-basemap-research/next-20261105/jobs).
