# Coverage selection: representation and actual exposure

[Frozen diagnostic registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/coverage-regional-exposure-diagnostic-v1.json) · [Primary comparisons](report.md) · [Hypothesis register](register.md)

This analysis was registered after MONET’s full development comparison showed a population-weighted loss and a near-zero equal-region mean. It tests an exposure-redistribution explanation using existing fits and outcomes. It is exploratory follow-up, with no new fit, dataset or confirmation outcome.

Capped equal allocation changes both the selected training points and their graph. We compare row shares with actual successful positive/negative endpoint-event shares. Associations with regional quality changes can support a redistribution pattern; they do not identify exposure as the unique cause. Equal successful-update counts need not give identical positive-pair totals.

## monet

| Estimand | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| Population-weighted | -1.255 [-1.605, -0.905] | -4.351 [-5.181, -3.512] | -1.597 [-2.277, -0.874] |
| Equal eligible region | +0.082 [-0.294, +0.446] | +0.235 [-0.542, +1.020] | -0.274 [-0.994, +0.436] |

The equal-region estimate covers 57 fixed regions and 3,943 queries; 153 queries fall in regions below the original 30-query threshold. Its intervals resample query families within those fixed regions. They are conditional on these fits and do not measure fit/draw or region-population uncertainty.

| Change in training representation | Queries | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|---|
| overrepresented | 228 | +3.275 [+1.725, +4.854] | +5.088 [+2.485, +7.573] | -0.322 [-1.959, +1.345] |
| similar | 2930 | -0.020 [-0.389, +0.339] | -0.268 [-1.110, +0.592] | -0.164 [-0.992, +0.605] |
| underrepresented | 938 | -6.212 [-7.157, -5.281] | -19.396 [-21.535, -17.256] | -6.382 [-7.946, -4.741] |

Underrepresented means selected/random row share at most one half; overrepresented means at least twice. Thresholds were fixed in this diagnostic before its outcomes. The middle cohort is between those ratios.

| Exposure share change | Spearman with regional B15 change | B250 | B2000 |
|---|---|---|---|
| negative_anchor | +0.380 | +0.697 | +0.253 |
| negative_target | +0.383 | +0.697 | +0.255 |
| positive_anchor | +0.383 | +0.695 | +0.251 |
| positive_target | +0.383 | +0.695 | +0.251 |
| rows | +0.383 | +0.697 | +0.255 |

These are descriptive associations across eligible geometric regions, without p-values or a causal interpretation. Graph targets, regional density, and optimization are not held constant. The full artifact retains event totals, per-row exposure, region identities, eligibility and all original paired features.

[Full diagnostic and identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/coverage-regional-exposure-monet-v1.json).

## openalex

| Estimand | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| Population-weighted | +0.197 [+0.023, +0.378] | +0.322 [-0.259, +0.908] | -1.048 [-1.701, -0.394] |
| Equal eligible region | +0.218 [+0.029, +0.414] | +0.797 [+0.217, +1.399] | -0.562 [-1.272, +0.123] |

The equal-region estimate covers 62 fixed regions and 4,046 queries; 50 queries fall in regions below the original 30-query threshold. Its intervals resample query families within those fixed regions. They are conditional on these fits and do not measure fit/draw or region-population uncertainty.

| Change in training representation | Queries | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|---|
| overrepresented | 113 | +1.770 [+0.177, +3.540] | +8.024 [+4.130, +12.155] | +3.304 [-0.708, +7.375] |
| similar | 3983 | +0.152 [-0.033, +0.321] | +0.104 [-0.519, +0.698] | -1.172 [-1.852, -0.497] |
| underrepresented | 0 | Insufficient queries | — | — |

Underrepresented means selected/random row share at most one half; overrepresented means at least twice. Thresholds were fixed in this diagnostic before its outcomes. The middle cohort is between those ratios.

| Exposure share change | Spearman with regional B15 change | B250 | B2000 |
|---|---|---|---|
| negative_anchor | +0.326 | +0.631 | +0.619 |
| negative_target | +0.327 | +0.631 | +0.619 |
| positive_anchor | +0.310 | +0.626 | +0.616 |
| positive_target | +0.310 | +0.626 | +0.616 |
| rows | +0.326 | +0.631 | +0.619 |

These are descriptive associations across eligible geometric regions, without p-values or a causal interpretation. Graph targets, regional density, and optimization are not held constant. The full artifact retains event totals, per-row exposure, region identities, eligibility and all original paired features.

[Full diagnostic and identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/coverage-regional-exposure-openalex-v1.json).

## Decision scope

The diagnostic can distinguish a broad population loss from a redistribution tradeoff. It cannot establish that all coverage selection fails, promote an alternative, or choose a new weight schedule using confirmation outcomes. Any changed training intervention needs a new experiment identity and forecast.
