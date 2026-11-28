# Does native16D change the density limitation?

Updated 2026-10-29T13:03:21.540642+00:00. [Campaign](README.md) · [Register](register.md) · [2D density profiles](density-report.md)

This exploratory continuation was registered after the2D results and before native16D fit outcomes. It adds no fit. It compares the small-body4M full-schedule16D model with its matching2D CPU-path density profiles on the same1,024 development queries. Current source neighbors and original1M targets are kept separate.

Reference coordinates are held in RAM and released after evaluation. They retain FP32 precision. Exact FP64 ranks, full boundary ties, source-distance severity and exact full-coordinate collision counts use the registered controls. Saved per-query evidence and source/model identities permit reconstruction; the temporary coordinate matrix is identified by its complete byte digest.

## Cost admission and scope

A256-calibration-query pilot measures source/projection, rank and collision-profile costs at1M references. It admits the largest prespecified complete group (1M,4M,16M,full) within the stage bound and remaining clock, using time only. The clean prefix can require a larger serving projection prefix; its actual mapping is included in the forecast. The queue independently enforces aggregate resources. No reduced query count or lower precision is used to obtain a result.

| Space | Calibration pilot | Admitted reference ceiling | Completion |
|---|---|---:|---|
| monet | 199.0s projection;13.3s rank;0.3s collision profile | None: forecast exceeds bound | 0 complete tier profiles |
| openalex | 45.5s projection;18.0s rank;0.3s collision profile | 4,000,000 | 4 complete tier profiles; admitted suite complete |

A missing or resource-limited tier is unresolved. An admitted group is not a completed group. Each complete profile is saved independently; partial suites remain visible after a failure or timeout. The primary GPU-coordinate16D evaluation remains a separate arithmetic/population contract.

## Matched dimension effects

Entries are16D minus2D, in percentage points with conditional paired95% family intervals. The last column is the change of the same B250 dimension effect from1M references. Endpoint tails, zero fractions, coverage, inverse budgets, severity, coordinate collisions and costs remain in each immutable profile.

| Space / population / references | Targets | B15 change [CI] | B250 change [CI] | B2000 change [CI] | Change of B250 effect from1M [CI] |
|---|---|---|---|---|---|
| openalex / clean / 1,000,000 | current | +4.355 [+3.815, +4.902] | +10.605 [+9.421, +11.738] | +3.789 [+2.682, +4.870] | +0.000 [+0.000, +0.000] |
| openalex / clean / 1,000,000 | fixed_1m_targets | +4.355 [+3.815, +4.902] | +10.605 [+9.421, +11.738] | +3.789 [+2.682, +4.870] | +0.000 [+0.000, +0.000] |
| openalex / clean / 4,000,000 | current | +3.086 [+2.682, +3.503] | +12.181 [+10.983, +13.386] | +8.965 [+7.669, +10.287] | +1.576 [+0.443, +2.695] |
| openalex / clean / 4,000,000 | fixed_1m_targets | +1.725 [+1.419, +2.031] | +9.017 [+8.073, +10.007] | +8.815 [+7.682, +10.039] | -1.589 [-2.493, -0.690] |
| openalex / serving / 1,000,000 | current | +4.473 [+3.861, +5.111] | +10.729 [+9.603, +11.927] | +3.770 [+2.702, +4.831] | +0.000 [+0.000, +0.000] |
| openalex / serving / 1,000,000 | fixed_1m_targets | +4.473 [+3.861, +5.111] | +10.729 [+9.603, +11.927] | +3.770 [+2.702, +4.831] | +0.000 [+0.000, +0.000] |
| openalex / serving / 4,000,000 | current | +3.177 [+2.721, +3.633] | +11.986 [+10.807, +13.171] | +9.525 [+8.209, +10.853] | +1.257 [+0.084, +2.467] |
| openalex / serving / 4,000,000 | fixed_1m_targets | +1.784 [+1.484, +2.083] | +9.082 [+8.132, +10.091] | +9.499 [+8.366, +10.671] | -1.647 [-2.546, -0.736] |

![openalex dimension density profiles](figures/d16-density-openalex.svg)

## Evidence and limits

The head changes by14,350 parameters (0.405% of the small2D model), with the body, support, work schedule and graph held fixed. These are native retrieval coordinates, with no2D display or equal-serving-cost claim. The density intervention changes competitor counts and, for current targets, the source-neighbor identities. The fixed-target profiles isolate competition for the original targets.

Intervals resample the same query families jointly across dimension and density. They condition on fixed fits, queries and finite reference roles; they do not estimate fit/draw variance or simultaneous coverage. RAM projection and rank construction are offline experimental costs, not cold start or per-request latency. Registered scientific margins remain unchanged; promotion is not assessed.

- [openalex / clean / 1,000,000: full profiles, paired effects, per-query arrays and reconstruction identities](/data2/latent-basemap-research/universality-capacity-20261028/reports/d16-density-openalex-clean-r1000000-v1.json) (gsv).
- [openalex / clean / 4,000,000: full profiles, paired effects, per-query arrays and reconstruction identities](/data2/latent-basemap-research/universality-capacity-20261028/reports/d16-density-openalex-clean-r4000000-v1.json) (gsv).
- [openalex / serving / 1,000,000: full profiles, paired effects, per-query arrays and reconstruction identities](/data2/latent-basemap-research/universality-capacity-20261028/reports/d16-density-openalex-serving-r1000000-v1.json) (gsv).
- [openalex / serving / 4,000,000: full profiles, paired effects, per-query arrays and reconstruction identities](/data2/latent-basemap-research/universality-capacity-20261028/reports/d16-density-openalex-serving-r4000000-v1.json) (gsv).
- [d16-density-admission-monet-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/d16-density-admission-monet-v1.json) (gsv).
- [d16-density-admission-openalex-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/d16-density-admission-openalex-v1.json) (gsv).
- [d16-density-cost-monet-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/d16-density-cost-monet-v1.json) (gsv).
- [d16-density-cost-openalex-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/d16-density-cost-openalex-v1.json) (gsv).
