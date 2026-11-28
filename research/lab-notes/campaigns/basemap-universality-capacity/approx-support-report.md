# Can approximate source distance preserve the warning signal?

Updated 2026-10-29T13:03:21.554296+00:00. [Campaign](README.md) · [Exact-distance predictors](support-reliability-report.md) · [Register](register.md)

**4/4 predictor cells and 2/2 source-feature audits complete.** The continuation reuses the already planned native baseline source index. It covers the two widths at A1M support in both spaces. The index does not contain A4M, so these results do not substitute for the four larger-support models.

All exact-feature development results were exposed before registration. The source-search outcomes were still pending. Two approximate features are fixed: distance from the saved FP32 similarity, and FP64 reranking of the same returned 15 source candidates. This distinguishes candidate misses from numerical distance differences. No new GPU search, index setting, feature selection or predictor tuning is introduced.

## Does the approximate feature recover nearest-support distance?

The native search must first pass its original exact-search recall and index-reload controls. The new audit verifies every candidate identity and recomputes its source distance. A stable-minimum nearest-ID hit and a distance match within the inherited 1e−12 arithmetic tolerance are reported separately; tied nearest neighbors can make those rates differ.

| Space / role | Exact nearest ID in returned 15 (%) | Nearest distance within tolerance (%) | Reranked minus exact distance: median / p95 / max | Reported distance rank correlation |
|---|---:|---:|---|---:|
| monet / calibration_check | 100.000 | 100.000 | 0 / 6.66e-16 / 1.78e-15 | 1.000000 |
| monet / calibration_fit | 100.000 | 100.000 | 0 / 7.77e-16 / 1.55e-15 | 1.000000 |
| monet / dev | 99.951 | 99.951 | 0 / 7.77e-16 / 0.169 | 0.999997 |
| openalex / calibration_check | 100.000 | 100.000 | 0 / 4.44e-16 / 1.33e-15 | 1.000000 |
| openalex / calibration_fit | 100.000 | 100.000 | 0 / 3.33e-16 / 7.77e-16 | 1.000000 |
| openalex / dev | 100.000 | 100.000 | 0 / 4.44e-16 / 7.77e-16 | 1.000000 |

## Does the warning remain useful?

Each approximate predictor uses the original four features plus one log-distance feature. The fixed Ridge(alpha=1) recipe is recalibrated on the original 512 calibration-fit queries; the next 512 remain a check. All 4,096 development queries are retained. This evaluates fixed-recipe recalibration, rather than transporting the exact predictor’s coefficients unchanged. Both inherited baselines must reproduce their original profiles.

AUC values are descriptive fixed-predictor point estimates. The retained-half B15 interval is conditional on that predictor’s selected queries. Different predictors retain different subsets, so their conditional means are not a paired mean comparison. Every coverage level and all six budgets, tails, severity and inverse requirements remain in the linked artifacts.

| Space / width | Predictor | Check AUC | Dev AUC | Half retained: B15 (%) [95% CI] | Half retained: zero B15 (%) |
|---|---|---:|---:|---|---:|
| monet / 1024 | ann_fp64_reranked | 0.7846 | 0.7692 | 13.691 [13.118, 14.297] | 24.219 |
| monet / 1024 | ann_reported | 0.7846 | 0.7692 | 13.691 [13.118, 14.297] | 24.219 |
| monet / 1024 | existing_combined | 0.7068 | 0.6880 | 11.992 [11.419, 12.546] | 31.006 |
| monet / 1024 | existing_exact | 0.7846 | 0.7692 | 13.691 [13.118, 14.297] | 24.219 |
| monet / 2048 | ann_fp64_reranked | 0.8159 | 0.7881 | 15.654 [15.045, 16.302] | 21.387 |
| monet / 2048 | ann_reported | 0.8159 | 0.7881 | 15.654 [15.045, 16.302] | 21.387 |
| monet / 2048 | existing_combined | 0.7532 | 0.7293 | 14.053 [13.434, 14.674] | 27.002 |
| monet / 2048 | existing_exact | 0.8159 | 0.7881 | 15.654 [15.045, 16.302] | 21.387 |
| openalex / 1024 | ann_fp64_reranked | 0.6451 | 0.6892 | 3.389 [3.141, 3.662] | 67.090 |
| openalex / 1024 | ann_reported | 0.6451 | 0.6892 | 3.389 [3.141, 3.662] | 67.090 |
| openalex / 1024 | existing_combined | 0.6257 | 0.6004 | 2.718 [2.493, 2.952] | 71.777 |
| openalex / 1024 | existing_exact | 0.6451 | 0.6892 | 3.389 [3.141, 3.662] | 67.090 |
| openalex / 2048 | ann_fp64_reranked | 0.6723 | 0.6879 | 4.261 [3.948, 4.587] | 62.695 |
| openalex / 2048 | ann_reported | 0.6723 | 0.6879 | 4.261 [3.948, 4.587] | 62.695 |
| openalex / 2048 | existing_combined | 0.6346 | 0.6193 | 3.535 [3.265, 3.818] | 66.309 |
| openalex / 2048 | existing_exact | 0.6723 | 0.6879 | 4.261 [3.948, 4.587] | 62.695 |

## What does the source dependency cost?

| Space | Full source index incl. vectors (GiB) | Index build (s) | Search of complete query pack (rows / s) | New candidate gather / FP64 rerank (s) |
|---|---:|---:|---|---|
| monet | 3.099 | 10.5 | 6,656 / 0.265 | 14.820 / 0.086 |
| openalex | 3.099 | 13.3 | 6,656 / 0.930 | 16.804 / 0.119 |

These source-search costs were already charged to the native baseline and are not charged twice. New gathering, reranking and predictor evaluation have separate CPU receipts. The full index already includes its source vectors. A future service still needs model, PCA where applicable, index and other feature-search state. The serialized index was verified in RAM and retired; reconstruction is required.

The search measurement is an offline batch over the complete query pack. Dividing by the query count does not establish single-request latency. RAM reload is not a cold disk-service measurement. No routed fallback, calibration-shift robustness or promotion is demonstrated. A remaining useful test would measure a fully specified warning/fallback policy with all state and latency charged.

All uncertainty remains conditional on the fixed neural fits, calibration recipe and finite evaluation populations. No draw/fit or simultaneous coverage is estimated. A failed source-search gate or missing outcome leaves this continuation unresolved, without rejecting exact-distance predictors or approximate search as families.

- [approx-support-feature-monet-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/approx-support-feature-monet-v1.json) (gsv): complete identities, arrays, profiles and costs.
- [approx-support-feature-openalex-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/approx-support-feature-openalex-v1.json) (gsv): complete identities, arrays, profiles and costs.
- [approx-support-reliability-monet-n1000000-w1024-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/approx-support-reliability-monet-n1000000-w1024-v1.json) (gsv): complete identities, arrays, profiles and costs.
- [approx-support-reliability-monet-n1000000-w2048-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/approx-support-reliability-monet-n1000000-w2048-v1.json) (gsv): complete identities, arrays, profiles and costs.
- [approx-support-reliability-openalex-n1000000-w1024-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/approx-support-reliability-openalex-n1000000-w1024-v1.json) (gsv): complete identities, arrays, profiles and costs.
- [approx-support-reliability-openalex-n1000000-w2048-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/approx-support-reliability-openalex-n1000000-w2048-v1.json) (gsv): complete identities, arrays, profiles and costs.
