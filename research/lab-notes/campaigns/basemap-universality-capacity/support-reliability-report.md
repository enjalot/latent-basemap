# Does exact support distance improve failure warnings?

Updated 2026-10-29T13:03:21.506824+00:00. [Campaign](README.md) · [Original reliability](reliability-report.md) · [Support-distance associations](support-distance-report.md)

Completed cells: **8/8**. This fixed-recipe continuation addresses the plan's exact support-distance indicator. Original MONET development associations were already exposed when it was registered. The new outcomes are exploratory; no confirmation panel, promotion or fitted-map replication is involved.

Each model uses distance to its actual A1M or A4M training support. Both new predictors use the same512 calibration labels and ridge(alpha1) recipe as the original screen; a separate512-query check and all4096 development queries remain distinct. The existing combined predictor is reused without refitting, and its profiles must reproduce exactly. No feature or parameter sweep is admitted.

| Space / support / width | Predictor | Check zero-recovery AUC | Dev AUC | Dev AUC change from existing | Retained-half B15 % [95% CI] | Retained-half zero % |
|---|---|---:|---:|---:|---|---:|
| monet / 1M / 1024 | existing_combined | 0.707 | 0.688 | 0.000 | 11.992 [11.419, 12.546] | 31.006 |
| monet / 1M / 1024 | nearest_support_only | 0.753 | 0.754 | 0.066 | 13.239 [12.666, 13.805] | 25.879 |
| monet / 1M / 1024 | combined_plus_support | 0.785 | 0.769 | 0.081 | 13.691 [13.118, 14.297] | 24.219 |
| monet / 1M / 2048 | existing_combined | 0.753 | 0.729 | 0.000 | 14.053 [13.434, 14.674] | 27.002 |
| monet / 1M / 2048 | nearest_support_only | 0.784 | 0.762 | 0.033 | 14.772 [14.121, 15.378] | 24.170 |
| monet / 1M / 2048 | combined_plus_support | 0.816 | 0.788 | 0.059 | 15.654 [15.045, 16.302] | 21.387 |
| monet / 4M / 1024 | existing_combined | 0.638 | 0.647 | 0.000 | 11.924 [11.357, 12.523] | 34.082 |
| monet / 4M / 1024 | nearest_support_only | 0.737 | 0.726 | 0.079 | 12.972 [12.376, 13.548] | 28.076 |
| monet / 4M / 1024 | combined_plus_support | 0.747 | 0.744 | 0.097 | 13.551 [12.946, 14.167] | 26.221 |
| monet / 4M / 2048 | existing_combined | 0.704 | 0.645 | 0.000 | 13.838 [13.193, 14.515] | 30.518 |
| monet / 4M / 2048 | nearest_support_only | 0.719 | 0.716 | 0.072 | 14.958 [14.300, 15.625] | 24.805 |
| monet / 4M / 2048 | combined_plus_support | 0.751 | 0.735 | 0.090 | 15.645 [14.977, 16.299] | 23.438 |
| openalex / 1M / 1024 | existing_combined | 0.626 | 0.600 | 0.000 | 2.718 [2.493, 2.952] | 71.777 |
| openalex / 1M / 1024 | nearest_support_only | 0.625 | 0.667 | 0.066 | 3.288 [3.040, 3.561] | 68.311 |
| openalex / 1M / 1024 | combined_plus_support | 0.645 | 0.689 | 0.089 | 3.389 [3.141, 3.662] | 67.090 |
| openalex / 1M / 2048 | existing_combined | 0.635 | 0.619 | 0.000 | 3.535 [3.265, 3.818] | 66.309 |
| openalex / 1M / 2048 | nearest_support_only | 0.675 | 0.681 | 0.061 | 4.245 [3.939, 4.567] | 62.939 |
| openalex / 1M / 2048 | combined_plus_support | 0.672 | 0.688 | 0.069 | 4.261 [3.948, 4.587] | 62.695 |
| openalex / 4M / 1024 | existing_combined | 0.597 | 0.587 | 0.000 | 3.288 [3.031, 3.555] | 67.285 |
| openalex / 4M / 1024 | nearest_support_only | 0.613 | 0.648 | 0.061 | 3.776 [3.480, 4.066] | 64.258 |
| openalex / 4M / 1024 | combined_plus_support | 0.620 | 0.651 | 0.064 | 3.773 [3.486, 4.059] | 64.404 |
| openalex / 4M / 2048 | existing_combined | 0.630 | 0.584 | 0.000 | 3.988 [3.704, 4.288] | 63.525 |
| openalex / 4M / 2048 | nearest_support_only | 0.659 | 0.645 | 0.061 | 4.775 [4.443, 5.124] | 59.424 |
| openalex / 4M / 2048 | combined_plus_support | 0.678 | 0.660 | 0.077 | 4.835 [4.502, 5.170] | 58.496 |

AUC and its change are descriptive point estimates. Retained-subset intervals resample query families conditional on the fixed predictor and selection; they do not include predictor fitting or neural draw/seed variability, and are not simultaneous. Different predictors can retain different queries: their conditional means are not a paired policy-effect estimate. No fallback has supplied answers for rejected queries.


![Exact support-distance risk/coverage: monet](figures/support-reliability-monet.svg)

![Exact support-distance risk/coverage: openalex](figures/support-reliability-openalex.svg)

The immutable results retain all10/25/50/75/90/100-percent retention points, six retrieval budgets, zero fractions, tails, distance severity, coverage and inverse-budget requirements. Curves above show point means; the full conditional intervals remain in the result.

## Information has a source-search cost

The exact support distances come from already charged exhaustive scans over4M source vectors and5120 calibration/development queries, including the nested1M subset. Reuse here adds only predictor fitting and evaluation, not another source scan. These are batched offline measurements, not per-request latency. A deployed warning would need the corresponding source support/index or exact scan; substituting approximate distance needs its own qualification. RAM serialization timings from the native baseline do not measure disk access or a cold service.

| Space | Existing full-distance scan wall time (s) | Measured support rows | Evidence |
|---|---:|---:|---|
| monet | 408.6 | 4,000,000 | [Scan, witnesses and dependencies](/data2/latent-basemap-research/universality-capacity-20261028/reports/support-distance-monet-v1.json) |
| openalex | 290.5 | 4,000,000 | [Scan, witnesses and dependencies](/data2/latent-basemap-research/universality-capacity-20261028/reports/support-distance-openalex-v1.json) |

[Measured CPU, conservative charges and inherited dependencies](resource-accounting.md). No full-service cost or successful fallback claim follows from a better risk ranking.

## Exact cell results

- [monet / 1M / width1024](/data2/latent-basemap-research/universality-capacity-20261028/support-reliability/monet-n1000000-w1024.json) (gsv)
- [monet / 1M / width2048](/data2/latent-basemap-research/universality-capacity-20261028/support-reliability/monet-n1000000-w2048.json) (gsv)
- [monet / 4M / width1024](/data2/latent-basemap-research/universality-capacity-20261028/support-reliability/monet-n4000000-w1024.json) (gsv)
- [monet / 4M / width2048](/data2/latent-basemap-research/universality-capacity-20261028/support-reliability/monet-n4000000-w2048.json) (gsv)
- [openalex / 1M / width1024](/data2/latent-basemap-research/universality-capacity-20261028/support-reliability/openalex-n1000000-w1024.json) (gsv)
- [openalex / 1M / width2048](/data2/latent-basemap-research/universality-capacity-20261028/support-reliability/openalex-n1000000-w2048.json) (gsv)
- [openalex / 4M / width1024](/data2/latent-basemap-research/universality-capacity-20261028/support-reliability/openalex-n4000000-w1024.json) (gsv)
- [openalex / 4M / width2048](/data2/latent-basemap-research/universality-capacity-20261028/support-reliability/openalex-n4000000-w2048.json) (gsv)
