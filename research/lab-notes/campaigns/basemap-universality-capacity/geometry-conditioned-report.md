# Do width and native dimension help the same source groups?

Updated 2026-10-29T13:03:21.708725+00:00. [Campaign](README.md) · [Source geometry](local-dimension-report.md) · [Nearest support](support-distance-report.md) · [Plan coverage](plan-coverage.md)

**4/4 registered blocks complete.** All source labelings were fixed before the new large-width and native16D endpoint quality outcomes. Earlier 2D and source-covariate results were already exposed; this is exploratory analysis, not confirmation.

The native-dimension comparison holds the width-1024 body, A4M support and 650,874-update policy fixed, with 14,350 additional output parameters. The width comparison is 4096 versus 2048 at A1M and the common 323,102-update prefix. Their support and work differ, so they are separate interventions; their effects are not pooled into a shared width-versus-dimension estimate. Actual adaptive sample paths can also differ under the same policy.

Every block uses the same 4,096 development queries and clean1M reference/target frame. Stratification reuses six local-dimension labelings (two source panels × three neighbor counts), both A1M/A4M nearest-support quartiles, and all64 source regions. All cutpoints came from source-only calibration. Undefined and small groups remain counted. No favorable scale or stratum is selected.

## Paired effect on the complete development population

| Space | Intervention | B15 change (pp; conditional 95% CI) | B250 change | B2000 change |
|---|---|---|---|---|
| monet | dimension | +4.722 [+4.318, +5.120] | +6.007 [+5.365, +6.644] | +1.151 [+0.680, +1.642] |
| monet | large | +0.810 [+0.456, +1.167] | +1.559 [+0.840, +2.239] | +0.205 [-0.339, +0.758] |
| openalex | dimension | +4.224 [+3.945, +4.491] | +10.526 [+9.950, +11.097] | +3.275 [+2.723, +3.830] |
| openalex | large | +0.080 [-0.101, +0.260] | +0.046 [-0.529, +0.591] | -1.242 [-1.885, -0.640] |

## Does the model effect differ between source quartiles?

Each row subtracts the paired model effect in the lowest source quartile from the effect in the highest. Positive values mean a larger gain (or smaller loss) in the highest group. This does not mean the highest group has better absolute quality. The family bootstrap jointly resamples the whole development population, retaining any family shared across strata and both model outcomes.

| Space / intervention | Source labeling | High-minus-low B15 effect (pp; conditional 95% CI) | B250 | B2000 |
|---|---|---|---|---|
| monet / dimension | n16384-k15 | -1.957 [-3.123, -0.818] | +4.018 [+2.295, +5.849] | +2.253 [+0.678, +3.834] |
| monet / dimension | n16384-k256 | -0.435 [-1.502, +0.671] | -2.512 [-4.211, -0.807] | +0.408 [-0.900, +1.739] |
| monet / dimension | n16384-k64 | -0.284 [-1.290, +0.807] | +2.005 [+0.231, +3.754] | +2.174 [+0.726, +3.655] |
| monet / dimension | n8192-k15 | -1.173 [-2.268, +0.001] | +3.470 [+1.697, +5.235] | +2.437 [+0.928, +3.955] |
| monet / dimension | n8192-k256 | -0.454 [-1.561, +0.716] | -5.698 [-7.534, -4.003] | -0.792 [-2.130, +0.491] |
| monet / dimension | n8192-k64 | -0.457 [-1.482, +0.622] | -0.143 [-1.943, +1.652] | +1.729 [+0.290, +3.144] |
| monet / dimension | support1000000 | -3.775 [-4.834, -2.787] | +4.185 [+2.483, +5.993] | +2.406 [+0.819, +3.993] |
| monet / dimension | support4000000 | -3.450 [-4.485, -2.468] | +4.432 [+2.813, +6.241] | +2.340 [+0.841, +3.879] |
| monet / large | n16384-k15 | -0.555 [-1.628, +0.535] | +0.301 [-1.510, +2.104] | +0.558 [-1.014, +2.175] |
| monet / large | n16384-k256 | +0.670 [-0.369, +1.753] | +0.035 [-1.695, +1.786] | +0.657 [-0.668, +2.017] |
| monet / large | n16384-k64 | +0.522 [-0.447, +1.570] | +0.750 [-1.041, +2.501] | +0.981 [-0.549, +2.542] |
| monet / large | n8192-k15 | -0.056 [-1.082, +1.035] | +0.981 [-0.787, +2.775] | +0.511 [-0.991, +2.061] |
| monet / large | n8192-k256 | +0.715 [-0.382, +1.764] | -0.407 [-2.172, +1.416] | +0.488 [-0.916, +1.894] |
| monet / large | n8192-k64 | +0.390 [-0.644, +1.411] | +0.250 [-1.554, +2.009] | +1.159 [-0.269, +2.596] |
| monet / large | support1000000 | -0.421 [-1.433, +0.570] | +1.084 [-0.626, +2.889] | -0.198 [-1.786, +1.367] |
| monet / large | support4000000 | -0.578 [-1.587, +0.385] | +0.997 [-0.786, +2.813] | +0.141 [-1.420, +1.738] |
| openalex / dimension | n16384-k15 | -3.258 [-4.015, -2.511] | -2.722 [-4.366, -1.203] | +2.893 [+1.288, +4.338] |
| openalex / dimension | n16384-k256 | -3.434 [-4.237, -2.637] | -4.169 [-5.870, -2.516] | +0.808 [-0.875, +2.402] |
| openalex / dimension | n16384-k64 | -3.210 [-4.042, -2.406] | -2.878 [-4.579, -1.168] | +1.713 [+0.079, +3.296] |
| openalex / dimension | n8192-k15 | -2.870 [-3.635, -2.122] | -2.932 [-4.560, -1.412] | +1.781 [+0.251, +3.246] |
| openalex / dimension | n8192-k256 | -2.772 [-3.575, -1.945] | -3.977 [-5.586, -2.298] | +0.143 [-1.499, +1.661] |
| openalex / dimension | n8192-k64 | -3.184 [-3.978, -2.358] | -3.414 [-5.087, -1.705] | +1.992 [+0.381, +3.538] |
| openalex / dimension | support1000000 | -5.577 [-6.396, -4.788] | -5.600 [-7.182, -3.991] | +1.559 [-0.059, +3.065] |
| openalex / dimension | support4000000 | -5.231 [-6.062, -4.455] | -4.484 [-6.231, -2.885] | +1.916 [+0.281, +3.528] |
| openalex / large | n16384-k15 | -0.269 [-0.821, +0.304] | -0.780 [-2.295, +0.834] | -1.498 [-3.215, +0.182] |
| openalex / large | n16384-k256 | +0.024 [-0.516, +0.554] | +0.808 [-0.824, +2.355] | +0.240 [-1.505, +1.959] |
| openalex / large | n16384-k64 | -0.238 [-0.780, +0.291] | +0.890 [-0.711, +2.468] | -0.149 [-1.874, +1.623] |
| openalex / large | n8192-k15 | -0.035 [-0.566, +0.469] | +0.136 [-1.380, +1.644] | -1.043 [-2.701, +0.566] |
| openalex / large | n8192-k256 | -0.046 [-0.572, +0.468] | +0.721 [-0.832, +2.245] | -0.487 [-2.203, +1.223] |
| openalex / large | n8192-k64 | -0.154 [-0.685, +0.372] | +0.279 [-1.346, +1.741] | -0.379 [-2.151, +1.321] |
| openalex / large | support1000000 | -0.607 [-1.180, -0.069] | -0.159 [-1.816, +1.536] | -0.634 [-2.349, +1.113] |
| openalex / large | support4000000 | -0.503 [-1.082, +0.072] | -1.004 [-2.658, +0.801] | -1.234 [-3.036, +0.539] |

![monet-dimension source-stratified endpoints](figures/geometry-conditioned-monet-dimension.svg)

![monet-large source-stratified endpoints](figures/geometry-conditioned-monet-large.svg)

![openalex-dimension source-stratified endpoints](figures/geometry-conditioned-openalex-dimension.svg)

![openalex-large source-stratified endpoints](figures/geometry-conditioned-openalex-large.svg)

[All paired source-region/quartile effects and coverage](geometry-conditioned-effects.csv) include six recovery and zero axes, five mean inverse budgets and mean source-distance excess. The source artifacts retain both endpoints’ complete tails, coverage, severity and inverse-budget distributions, plus per-query arrays.

## Interpretation limits

A larger native16D benefit in a high-estimate group is compatible with a local-complexity explanation, but source density, support distance, representation effects and estimator scale remain competing explanations. A width effect can also vary by these covariates. No interaction identifies true corpus dimension, an irreducible 2D limit or causal coverage.

Intervals condition on the fitted models, fixed reference population and source labels. They omit fit/draw, calibration-cut, source-panel and simultaneous uncertainty. All registered labelings and all groups remain visible; regional extrema are descriptive. No acceptance gate changes and **promotion is not assessed**. Pending or cost-limited producer comparisons remain unresolved.

- [geometry-conditioned-effect-monet-dimension-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/geometry-conditioned-effect-monet-dimension-v1.json) (gsv): inputs, source labels, controls, full profiles, paired changes, arrays and actual CPU time.
- [geometry-conditioned-effect-monet-large-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/geometry-conditioned-effect-monet-large-v1.json) (gsv): inputs, source labels, controls, full profiles, paired changes, arrays and actual CPU time.
- [geometry-conditioned-effect-openalex-dimension-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/geometry-conditioned-effect-openalex-dimension-v1.json) (gsv): inputs, source labels, controls, full profiles, paired changes, arrays and actual CPU time.
- [geometry-conditioned-effect-openalex-large-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/geometry-conditioned-effect-openalex-large-v1.json) (gsv): inputs, source labels, controls, full profiles, paired changes, arrays and actual CPU time.
