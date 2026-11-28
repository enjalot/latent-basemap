# Source-region coverage and conditional failures

Updated 2026-10-29T13:03:21.450221+00:00. [Campaign](README.md) · [Question report](report.md) · [Register](register.md)

The64 regions were fitted on calibration source vectors before model outcomes. This analysis uses the four full-horizon support/width models in each space, identical4096 development queries, and clean1M references. It is an exposed observational analysis. No fixed-size coverage-policy or withheld-group intervention has been executed. Geometric regions do not certify rare semantic classes.

Natural means weight observed queries equally. Equal-region means give each region with at least30 development queries equal weight. Smaller-region counts remain visible and unresolved. The shared global family bootstrap preserves family dependence across regions, recomputes each region mean, and then recomputes its equal-region average. Intervals are conditional on these fitted models and this fixed supported-region set, and are not simultaneous.

| Space / support / width | Natural B15 % [95% CI] | Equal-region B15 % [95% CI] | Natural B250 % [95% CI] | Equal-region B250 % [95% CI] |
|---|---|---|---|---|
| monet / 1M / 1024 | 8.757 [8.420, 9.106] | 7.755 [7.387, 8.127] | 57.645 [56.562, 58.761] | 54.567 [53.412, 55.802] |
| monet / 1M / 2048 | 9.915 [9.521, 10.316] | 8.593 [8.193, 9.001] | 59.985 [58.906, 61.052] | 57.034 [55.887, 58.279] |
| monet / 4M / 1024 | 8.817 [8.460, 9.186] | 7.514 [7.155, 7.878] | 58.706 [57.669, 59.738] | 55.220 [54.138, 56.353] |
| monet / 4M / 2048 | 10.405 [9.995, 10.804] | 8.826 [8.420, 9.246] | 61.683 [60.692, 62.718] | 58.553 [57.460, 59.652] |
| openalex / 1M / 1024 | 2.256 [2.106, 2.407] | 2.345 [2.183, 2.507] | 24.613 [23.859, 25.313] | 25.231 [24.432, 25.958] |
| openalex / 1M / 2048 | 2.813 [2.640, 2.996] | 2.897 [2.712, 3.092] | 26.502 [25.701, 27.290] | 27.172 [26.355, 28.006] |
| openalex / 4M / 1024 | 2.682 [2.513, 2.853] | 2.765 [2.581, 2.949] | 26.916 [26.157, 27.676] | 27.490 [26.691, 28.306] |
| openalex / 4M / 2048 | 3.433 [3.229, 3.629] | 3.498 [3.281, 3.713] | 30.755 [29.908, 31.553] | 31.364 [30.505, 32.232] |

## Conditional capacity/support changes

| Space / contrast | Natural B15 change (pp) [95% CI] | Equal-region B15 change (pp) [95% CI] |
|---|---|---|
| monet / support_at_1024 | 0.060 [-0.272, 0.409] | -0.241 [-0.624, 0.156] |
| monet / support_at_2048 | 0.490 [0.142, 0.848] | 0.233 [-0.174, 0.636] |
| monet / width_at_1m | 1.159 [0.809, 1.499] | 0.838 [0.473, 1.218] |
| monet / width_at_4m | 1.589 [1.222, 1.934] | 1.312 [0.939, 1.688] |
| monet / width_support_interaction | 0.430 [-0.075, 0.900] | 0.474 [-0.097, 1.012] |
| openalex / support_at_1024 | 0.426 [0.243, 0.596] | 0.420 [0.223, 0.608] |
| openalex / support_at_2048 | 0.620 [0.415, 0.830] | 0.602 [0.369, 0.830] |
| openalex / width_at_1m | 0.557 [0.379, 0.747] | 0.552 [0.363, 0.751] |
| openalex / width_at_4m | 0.751 [0.540, 0.964] | 0.734 [0.508, 0.964] |
| openalex / width_support_interaction | 0.194 [-0.079, 0.448] | 0.182 [-0.120, 0.458] |

Counts, all six budgets, zero-recovery changes, source-distance excess, actual positive endpoint events, family counts and each region’s conditional contrast are retained. Additional common strata use calibration-only quartiles of source-centroid distance and baseline region prevalence. Centroid distance is a coarse proxy and is **not** exact distance to training support.

Monet: 57/64 regions meet the query-count condition, covering 96.26% of the development queries. [Portable region table](cohort-profile-monet.csv) · [Exact results and examples](/data2/latent-basemap-research/universality-capacity-20261028/reports/cohort-profiles-monet-v1.json) (gsv).

![Region prevalence and quality](figures/cohort-quality-monet.svg)

Openalex: 62/64 regions meet the query-count condition, covering 98.78% of the development queries. [Portable region table](cohort-profile-openalex.csv) · [Exact results and examples](/data2/latent-basemap-research/universality-capacity-20261028/reports/cohort-profiles-openalex-v1.json) (gsv).

![Region prevalence and quality](figures/cohort-quality-openalex.svg)

## Fixed failure illustrations

An illustrative adverse region has at least30 queries and baseline1M-small mean B15 below half the baseline’s natural mean. This is an exploratory example-selection rule, not a significance gate. The query nearest that region’s baseline median B15 is shown, with stable-ID tie breaking. The identical query is retained under all four models; examples are not prevalence estimates. Complete weighted source targets, map-neighbor IDs, rank intervals, coordinates and source-excess values are in the exact records.

| Space / region / query ID | 1M small B15 % | 1M medium B15 % | 4M small B15 % | 4M medium B15 % |
|---|---:|---:|---:|---:|
| monet / 6 / 4143767 | 0.000 | 0.000 | 0.000 | 0.000 |
| monet / 15 / 3794501 | 0.000 | 0.000 | 0.000 | 0.000 |
| monet / 18 / 4439990 | 0.000 | 0.000 | 0.000 | 0.000 |
| monet / 21 / 3437554 | 0.000 | 0.000 | 20.000 | 6.667 |
| monet / 34 / 2590427 | 0.000 | 6.667 | 6.667 | 0.000 |
| monet / 38 / 3294975 | 0.000 | 0.000 | 0.000 | 6.667 |
| openalex / 4 / 16101092 | 0.000 | 0.000 | 0.000 | 0.000 |
| openalex / 17 / 3168626 | 0.000 | 0.000 | 0.000 | 0.000 |
| openalex / 25 / 15816812 | 0.000 | 0.000 | 0.000 | 0.000 |
| openalex / 36 / 1228707 | 0.000 | 0.000 | 6.667 | 0.000 |

These measurements can expose a poor region hidden by an average, but cannot attribute it to random sampling or prove that balancing training would help. Fixed-size coverage replacements, withheld-group conditions, exact support-distance measurements and much finer rare-group studies remain separate unrun investigations. No promotion is assessed.
