# A2 — residual horizon and ranking interpretation

Completed November 08, 2026, 11:53 PM EST.

Fourfold longer residual MSE improves R0.1% in all four source/reference cells, with beneficial paired intervals. Its R1% and Tail10% changes are unresolved throughout. This is a useful but limited training-recipe gain; the cosine horizon changes along with update count. The common point utility rises from0.812854 to0.818762, still below the existing14.19MB export at0.830782. No new arm meets the strict practical-win criterion against M1.

At matched short horizon and architecture, RANK loses both proportional recalls in all four cells. Its OpenAlex tails improve with resolved intervals; MONET tail differences are unresolved. Moving to the more successful residual body did not remove this objective tradeoff. The fixed65,536-anchor bank versus broader anchor coverage remains untested; A3 will change that bank while preserving initialization, warmup and the numerical loss coefficient. No claim uniquely attributes the loss to bank coverage.

All four root post-run model/head/coordinate/package/request audits passed. Initial tensors exactly match A1 RES34_MSE_PB, and package sizes stay within1%. There were no failed A2 numerical tasks or clipped optimization updates. Independent scalar claims review passed; root adopts those bounded claims. Numerical verification remains root-owned.

| Paired difference | R0.1% pp [95%] | R1% pp [95%] | Tail10% pp [95%] |
| --- | ---: | ---: | ---: |
| openalex/RES34_MSE_U131__none/2000000--minus--openalex/RES34_MSE_PB__none/2000000 | 1.5690 [1.0319, 2.0931] | 0.1693 [-0.2311, 0.5729] | 0.0488 [-0.2262, 0.3239] |
| openalex/RES34_MSE_U131__none/4000000--minus--openalex/RES34_MSE_PB__none/4000000 | 1.4941 [0.9408, 2.0394] | 0.1888 [-0.2295, 0.6087] | 0.0553 [-0.2262, 0.3418] |
| monet/RES34_MSE_U131__none/2000000--minus--monet/RES34_MSE_PB__none/2000000 | 1.9466 [1.4714, 2.4349] | 0.1514 [-0.2100, 0.5160] | 0.1644 [-0.0960, 0.4248] |
| monet/RES34_MSE_U131__none/4000000--minus--monet/RES34_MSE_PB__none/4000000 | 1.8327 [1.3558, 2.3128] | 0.1953 [-0.1611, 0.5615] | 0.1888 [-0.0716, 0.4492] |
| openalex/RES34_RANK_PB__none/2000000--minus--openalex/RES34_MSE_PB__none/2000000 | -23.3936 [-24.1374, -22.6595] | -2.9508 [-3.3870, -2.5098] | -0.5908 [-0.8675, -0.3320] |
| openalex/RES34_RANK_PB__none/4000000--minus--openalex/RES34_MSE_PB__none/4000000 | -24.5264 [-25.3109, -23.7695] | -2.9899 [-3.4424, -2.5423] | -0.7178 [-1.0059, -0.4427] |
| monet/RES34_RANK_PB__none/2000000--minus--monet/RES34_MSE_PB__none/2000000 | -26.5104 [-27.3861, -25.6543] | -2.6790 [-3.1266, -2.2380] | -0.1872 [-0.4395, 0.0700] |
| monet/RES34_RANK_PB__none/4000000--minus--monet/RES34_MSE_PB__none/4000000 | -26.5430 [-27.4251, -25.6885] | -2.6156 [-3.0680, -2.1794] | -0.1025 [-0.3483, 0.1400] |

Intervals are unadjusted pointwise95% paired-family intervals from4096 exposed development families, conditional on one fitted instance. Both sources,2M direct A support plus inherited4Mteacher exposure,2M/4Mreferences and all6656panels/sixbudgets are retained. No confirmation, navigation or seed-robustness claim. Placement remains a canonical-vector/weights-only global map.

[All point estimates, package bytes and CUDA request latency](residual-followup-learning.md). Source graph and labels are absent from requests.
