# Window boundaries and the loading tradeoff

These are new window measurements on retained frozen A4M small 2D maps. Each dataset uses 4,096 exposed development queries and 1M clean references. One hierarchy is constructed from 16,384 independent alignment-fit coordinates. Coordinates never change. Coverage is the fraction of global source15 mass inside the loaded window; it is a ceiling on retrieval, not achieved recall.

| Space / window | Mean source coverage [95% CI] | Mean loaded rows | p95 loaded rows | Zero coverage |
|---|---:|---:|---:|---:|
| monet / 1 windows | 100.00% [100.00, 100.00] | 1,000,000 | 1,000,000 | 0.00% |
| monet / 4 windows | 95.35% [94.93, 95.75] | 250,083 | 252,258 | 0.20% |
| monet / 16 windows | 91.16% [90.56, 91.74] | 62,540 | 66,048 | 0.49% |
| monet / 16 windows + overlap | 94.41% [93.95, 94.87] | 108,113 | 137,554 | 0.24% |
| monet / 64 windows | 86.65% [85.88, 87.36] | 15,699 | 17,290 | 1.15% |
| monet / 64 windows + overlap | 91.58% [90.97, 92.15] | 28,982 | 43,000 | 0.59% |
| monet / 256 windows | 79.61% [78.77, 80.47] | 3,981 | 4,792 | 2.54% |
| monet / 256 windows + overlap | 87.38% [86.66, 88.06] | 8,094 | 17,297 | 1.29% |

At 256 windows, monet retains 79.61% of source15 mass with 3,981 mean loaded rows. Fixed overlap raises coverage to 87.38% with 8,094 rows. The overlap p95 payload is 17,297 rows.

[Full results, boundary cohorts and truth-selected ancestor costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-ceilings-v1.json) · [Unchanged map quality/geometry profile](/data2/latent-basemap-research/universality-capacity-20261028/scores/monet-n4000000-w1024-u650874-clean-r1000000.json).
| openalex / 1 windows | 100.00% [100.00, 100.00] | 1,000,000 | 1,000,000 | 0.00% |
| openalex / 4 windows | 89.98% [89.45, 90.47] | 250,026 | 252,353 | 0.05% |
| openalex / 16 windows | 79.60% [78.86, 80.27] | 62,515 | 65,269 | 0.49% |
| openalex / 16 windows + overlap | 85.94% [85.33, 86.52] | 110,643 | 240,930 | 0.15% |
| openalex / 64 windows | 68.90% [68.04, 69.75] | 15,666 | 17,041 | 1.66% |
| openalex / 64 windows + overlap | 77.68% [76.95, 78.41] | 28,984 | 51,038 | 0.51% |
| openalex / 256 windows | 56.11% [55.20, 57.02] | 3,963 | 4,869 | 4.66% |
| openalex / 256 windows + overlap | 67.71% [66.87, 68.54] | 7,880 | 14,706 | 2.25% |

At 256 windows, openalex retains 56.11% of source15 mass with 3,963 mean loaded rows. Fixed overlap raises coverage to 67.71% with 7,880 rows. The overlap p95 payload is 14,706 rows.

[Full results, boundary cohorts and truth-selected ancestor costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-ceilings-v1.json) · [Unchanged map quality/geometry profile](/data2/latent-basemap-research/universality-capacity-20261028/scores/openalex-n4000000-w1024-u650874-clean-r1000000.json).

![Window coverage and loading](figures/hierarchy-window-ceilings.svg)

## What this changes

The two spaces have different boundary losses at the same nominal window count. Overlap buys coverage with roughly twice the average loading at the finest level, and a larger loading tail. This supports keeping seam/coverage measurements alongside local-detail scores. It does not establish that overlap repairs chart-coordinate discontinuities or improves ranking.

Validity: frozen identities, root coverage, ancestor nesting and overlap inclusion pass. Mechanism: window exclusion is isolated from coordinate changes. Utility: coverage/loading tradeoffs and boundary/interior distributions are measured. Promotion: not assessed.

The first two execution attempts stopped at a shape assertion: the inherited array contains a larger reference prefix. A prospectively registered adapter selects the declared first 1M rows; no window outcomes had been produced, and all parameters and gates stayed fixed. Both failures remain charged.

Warm routing timers exclude map inference, source lookup and loading, so they are not end-to-end placement timings. Truth-selected ancestors are oracle diagnostics. Global quality, density and movement remain those of the bound retained map; there is no new geometry claim.

[Complete per-cohort table](hierarchy-window-ceilings.csv) · [Plan and next investigations](hierarchy-plan.md)
