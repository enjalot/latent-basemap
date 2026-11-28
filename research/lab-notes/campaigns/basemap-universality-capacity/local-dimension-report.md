# Does local source geometry describe difficult queries?

Updated 2026-10-29T13:03:21.584677+00:00. [Campaign](README.md) · [Register](register.md) · [Exact support distance](support-distance-report.md)

**2/2 source diagnostics and 2/2 quality analyses complete.** Both spaces use the same 1,024 calibration and 4,096 development queries. Reference panels are the first 8,192 and all 16,384 frozen calibration vectors. Stable-ID self matches are excluded; development families are disjoint from this panel.

## Measurement and scope

We use the original local estimator in equation 8 of [Levina and Bickel (2004)](https://www.stat.berkeley.edu/~bickel/mldim.pdf): `(k−1) / sum(log(T_k / T_j), j=1…k−1)`. Distances are Euclidean chord lengths between FP64-renormalized canonical source vectors. The estimates are reported separately at k=15, 64 and 256; no scale is selected from quality outcomes.

The estimator assumes approximately constant local density. Finite sample, curvature, boundaries, noise and neighborhood size can bias it. These panel estimates are explanatory covariates, with no claim to recover a true corpus dimension, required training size or minimum output dimension. The original k−1 normalization is retained; finite-sample unbiasedness is not assumed.

Zero radii or nonpositive log-ratio sums make a query/scale undefined. Those cases remain visible; neighbors are never removed to redefine k. Exact kth-radius ties, defined coverage and numerical witnesses are retained. The radius-squaring control detects the factor-of-two error that would arise from using squared distances in this formula.

## Scale and reference-panel sensitivity

| Space | Source references | k | Defined dev (%) | Estimate: p10 / median / p90 | Calibration quartile cuts |
|---|---:|---:|---:|---|---|
| monet | 8,192 | 15 | 100.000 | 4.09 / 11.55 / 28.24 | 6.79 / 11.80 / 19.08 |
| monet | 8,192 | 64 | 100.000 | 5.36 / 13.85 / 28.97 | 8.68 / 13.89 / 20.56 |
| monet | 8,192 | 256 | 100.000 | 9.21 / 20.35 / 41.36 | 14.33 / 20.64 / 29.53 |
| monet | 16,384 | 15 | 100.000 | 4.09 / 11.61 / 27.64 | 6.82 / 11.86 / 19.75 |
| monet | 16,384 | 64 | 100.000 | 4.69 / 12.13 / 26.21 | 7.63 / 12.04 / 18.47 |
| monet | 16,384 | 256 | 100.000 | 6.88 / 16.65 / 32.63 | 10.88 / 16.89 / 23.34 |
| openalex | 8,192 | 15 | 100.000 | 21.09 / 36.13 / 62.40 | 27.41 / 36.11 / 47.01 |
| openalex | 8,192 | 64 | 100.000 | 24.91 / 36.70 / 52.91 | 29.28 / 36.46 / 44.54 |
| openalex | 8,192 | 256 | 100.000 | 27.55 / 37.34 / 50.12 | 31.62 / 37.12 / 44.06 |
| openalex | 16,384 | 15 | 100.000 | 20.69 / 35.70 / 61.82 | 26.89 / 35.28 / 47.72 |
| openalex | 16,384 | 64 | 100.000 | 23.53 / 35.93 / 52.80 | 28.47 / 36.06 / 44.12 |
| openalex | 16,384 | 256 | 100.000 | 26.29 / 37.03 / 50.82 | 30.79 / 36.66 / 44.01 |

![monet local dimension scale sensitivity](figures/local-dimension-monet.svg)

![openalex local dimension scale sensitivity](figures/local-dimension-openalex.svg)

## Association with support distance and recovery

Correlations below are descriptive Spearman coefficients on the defined development subset. The source references are much smaller than the 1M clean population used to measure map quality. The geometry and retrieval populations therefore have different roles and scales.

| Space | Source references / k | With exact A1M support distance | With B15: 1M small / medium / 4M small / medium |
|---|---|---:|---|
| monet | n16384-k15 | +0.747 | -0.403 / -0.421 / -0.386 / -0.370 |
| monet | n16384-k256 | +0.441 | -0.001 / +0.017 / +0.044 / +0.080 |
| monet | n16384-k64 | +0.713 | -0.230 / -0.232 / -0.191 / -0.158 |
| monet | n8192-k15 | +0.712 | -0.305 / -0.324 / -0.287 / -0.257 |
| monet | n8192-k256 | +0.263 | +0.108 / +0.128 / +0.148 / +0.182 |
| monet | n8192-k64 | +0.586 | -0.108 / -0.106 / -0.075 / -0.036 |
| openalex | n16384-k15 | +0.596 | -0.227 / -0.250 / -0.223 / -0.212 |
| openalex | n16384-k256 | +0.682 | -0.174 / -0.188 / -0.147 / -0.139 |
| openalex | n16384-k64 | +0.694 | -0.223 / -0.233 / -0.211 / -0.195 |
| openalex | n8192-k15 | +0.575 | -0.211 / -0.205 / -0.188 / -0.173 |
| openalex | n8192-k256 | +0.651 | -0.141 / -0.155 / -0.113 / -0.099 |
| openalex | n8192-k64 | +0.656 | -0.187 / -0.200 / -0.167 / -0.159 |

![monet map quality by local dimension strata](figures/local-dimension-quality-monet.svg)

![openalex map quality by local dimension strata](figures/local-dimension-quality-openalex.svg)

The plots use source-only calibration quartiles, fixed before the development-stratum analysis. All four full 2D support/width cells appear. Shading shows conditional family intervals for each mean. Different strata contain different queries; changes across models within each stratum are paired. Groups below 30 queries and undefined estimates retain counts but no quality interval.

The complete artifacts retain every stratum’s query coverage, all six budgets, tails, zero/coverage/loss profiles, severity, inverse-budget distributions and paired support/width/interaction changes. These observational associations cannot distinguish intrinsic complexity from density, coverage, representation artifacts or changed training targets. A controlled intervention or a matched dimension-effect analysis would be needed for that explanation.

This continuation follows exposed core development results and is exploratory. Intervals condition on fixed fitted models, fixed reference panels and source-defined strata; they omit fit/reference-draw variation and simultaneous coverage. Full-population dimension, semantic rarity and causal coverage remain unresolved. Promotion is not assessed.

- [local-dimension-monet-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/local-dimension-monet-v1.json) (gsv): identities, controls, arrays, estimator coverage, full profiles and costs.
- [local-dimension-openalex-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/local-dimension-openalex-v1.json) (gsv): identities, controls, arrays, estimator coverage, full profiles and costs.
- [local-dimension-profiles-monet-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/local-dimension-profiles-monet-v1.json) (gsv): identities, controls, arrays, estimator coverage, full profiles and costs.
- [local-dimension-profiles-openalex-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/local-dimension-profiles-openalex-v1.json) (gsv): identities, controls, arrays, estimator coverage, full profiles and costs.
