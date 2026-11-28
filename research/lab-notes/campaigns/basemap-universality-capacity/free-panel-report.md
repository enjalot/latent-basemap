# What geometry can free coordinates attain on a small fixed panel?

Updated 2026-10-29T13:03:21.742254+00:00. [Campaign](README.md) · [Unseen-query scale profiles](multiscale-report.md) · [Native insertion](native-baseline-report.md)

**2/2 source graphs, 4/4 free-coordinate fits, 14/14 endpoint profiles and 12/12 matched contrasts complete.** This exploratory U4 continuation was registered after earlier 2D outcomes were exposed. It does not use confirmation.

The original scorer rejected the unsigned-versus-signed stable-ID hash before producing any endpoint outcome. Twelve failed scoring attempts remain charged. A separately registered v2 repair canonicalizes the same IDs to signed int64 and requires synthetic unsigned-format and real-panel identity/B15-parity controls before scoring. Source graphs, all four fits, query roles, metrics and contrast roster are unchanged.

The free-coordinate layouts fit the existing 16,384-point alignment-fit panel, including all 1,024 queries scored here. The neural maps were trained on their original separate A supports; these panel points were absent from neural gradients, although the alignment-fit role has already served transform fitting and timing diagnostics. A free-versus-neural gap therefore compares fitted panel geometry under different information, targets and optimization budgets. It does not isolate architecture or measure free-layout generalization.

Each space has one exact FP64 cosine source graph with 15 nonself neighbors. Chosen graph distances are cast to FP32 for pinned UMAP0.6.0. Both native dimensions use 200 epochs, spectral initialization, seed42, five negatives, a 1,638-entry rank range and the same graph. The actual optimizer initialization is retained. No layout, seed or parameter sweep selects the reported outcome.

The exact pinned local implementation uses Adam, learning rate1.0, repulsion strength1.0 and adaptive rank-window negative-force scaling (128 audit samples; prior(range/n)^0.75; adaptation through the first half). Graph-neighbor exclusion is disabled. Both dimensions share this policy, while their geometry, actual adaptive negatives and forces can differ. The outcomes therefore concern this complete dimension-dependent recipe, not classic uniform-negative UMAP. [Source-verified defaults](/data2/latent-basemap-research/universality-capacity-20261028/reports/native-layout-pinned-defaults-v1.json) (gsv).

## Complete endpoint roster

| Space | Layout | B15 / B250 / B2000 recovery (%) | Zero B15 (%) | Median budget for 50% / p90 budget for 90% |
|---|---|---|---:|---|
| monet | Free 2D (fitted panel) | 38.503 / 80.540 / 89.824 | 7.32 | 24.0 / 9328.4 |
| monet | Free 16D (fitted panel) | 51.230 / 85.085 / 91.615 | 0.49 | 15.0 / 11284.5 |
| monet | Neural 1M / w1024 / 2D | 41.276 / 74.447 / 85.632 | 8.40 | 22.0 / 10469.3 |
| monet | Neural 1M / w2048 / 2D | 41.556 / 75.085 / 86.432 | 8.79 | 22.0 / 9080.0 |
| monet | Neural 4M / w1024 / 2D | 41.764 / 75.352 / 86.204 | 4.39 | 23.0 / 9748.0 |
| monet | Neural 4M / w2048 / 2D | 41.849 / 75.176 / 86.556 | 5.08 | 22.0 / 9696.3 |
| monet | Neural 4M / w1024 / 16D | 43.639 / 76.185 / 89.648 | 4.00 | 21.0 / 7134.9 |
| openalex | Free 2D (fitted panel) | 11.452 / 55.944 / 87.513 | 31.84 | 190.0 / 9140.9 |
| openalex | Free 16D (fitted panel) | 29.896 / 72.090 / 91.868 | 1.95 | 56.0 / 7416.5 |
| openalex | Neural 1M / w1024 / 2D | 19.069 / 55.306 / 79.479 | 17.58 | 167.5 / 11454.5 |
| openalex | Neural 1M / w2048 / 2D | 18.561 / 55.020 / 80.039 | 19.24 | 167.0 / 10150.1 |
| openalex | Neural 4M / w1024 / 2D | 19.928 / 54.980 / 79.154 | 15.14 | 166.5 / 10467.5 |
| openalex | Neural 4M / w2048 / 2D | 20.391 / 55.169 / 79.219 | 13.87 | 158.5 / 10671.9 |
| openalex | Neural 4M / w1024 / 16D | 22.591 / 58.073 / 84.421 | 8.89 | 135.5 / 7014.5 |

Every source artifact retains all six fixed/fractional candidate budgets, lower/median/upper recovery tails, zero fractions, source coverage/excluded mass, false-neighbor distance excess and five inverse-budget distributions. All queries have 16,383 eligible references after stable-identity self exclusion. Complete source and map boundary ties receive fractional credit. B15 is checked against the independent panel QNX15 calculation.

| Space | Layout | QNX15 / T15 / C15 | RNX15 / RNX4096 | Exact coordinate collision fraction | Source/map15-radius Spearman |
|---|---|---|---|---:|---:|
| monet | Free 16D (fitted panel) | 0.5123 / 0.9815 / 0.9516 | 0.5119 / 0.1606 | 0.000000 | 0.5673 |
| monet | Free 2D (fitted panel) | 0.3850 / 0.9130 / 0.9483 | 0.3845 / 0.1456 | 0.000000 | 0.2905 |
| monet | Neural 1M / w1024 / 2D | 0.4128 / 0.9480 / 0.9304 | 0.4122 / 0.1338 | 0.000000 | 0.6394 |
| monet | Neural 1M / w2048 / 2D | 0.4156 / 0.9499 / 0.9374 | 0.4150 / 0.1407 | 0.000000 | 0.6740 |
| monet | Neural 4M / w1024 / 16D | 0.4364 / 0.9763 / 0.9509 | 0.4359 / 0.1744 | 0.000000 | 0.5606 |
| monet | Neural 4M / w1024 / 2D | 0.4176 / 0.9665 / 0.9366 | 0.4171 / 0.1404 | 0.000000 | 0.5125 |
| monet | Neural 4M / w2048 / 2D | 0.4185 / 0.9657 / 0.9360 | 0.4180 / 0.1495 | 0.000000 | 0.6130 |
| openalex | Free 16D (fitted panel) | 0.2990 / 0.9733 / 0.9512 | 0.2983 / 0.3499 | 0.000000 | 0.1454 |
| openalex | Free 2D (fitted panel) | 0.1145 / 0.8755 / 0.9357 | 0.1137 / 0.2969 | 0.000000 | -0.0940 |
| openalex | Neural 1M / w1024 / 2D | 0.1907 / 0.9478 / 0.9066 | 0.1899 / 0.2798 | 0.000000 | 0.1446 |
| openalex | Neural 1M / w2048 / 2D | 0.1856 / 0.9415 / 0.9132 | 0.1849 / 0.2805 | 0.000000 | 0.1568 |
| openalex | Neural 4M / w1024 / 16D | 0.2259 / 0.9702 / 0.9369 | 0.2252 / 0.3152 | 0.000000 | 0.1525 |
| openalex | Neural 4M / w1024 / 2D | 0.1993 / 0.9548 / 0.9090 | 0.1986 / 0.2814 | 0.000000 | 0.1161 |
| openalex | Neural 4M / w2048 / 2D | 0.2039 / 0.9565 / 0.9078 | 0.2032 / 0.2770 | 0.000732 | 0.1341 |

The full scale profile retains QNX, RNX, trustworthiness, continuity and per-query distance-rank correlation at K=15/64/256/1024/4096. Source/map radius association and exact coordinate collisions describe panel density only; neither establishes metric-distance preservation or catalog behavior.

![monet fitted-panel profiles](figures/free-panel-monet.svg)

![openalex fitted-panel profiles](figures/free-panel-openalex.svg)

## Frozen paired comparisons

Changes below are after minus before on identical query/family/reference identities. Free16D minus free2D compares output dimension within this transductive recipe. Free minus neural uses different fitted information and is an attainable comparator. Positive recovery change is better; negative zero fractions or inverse budgets are better.

| Comparison | B15 change (percentage points; conditional 95% interval) | B250 | B2000 |
|---|---|---|---|
| monet-free16-minus-free2 | +12.728 [+11.777, +13.704] | +4.544 [+3.750, +5.326] | +1.790 [+1.087, +2.487] |
| monet-neural-n1000000-w1024-d2-free-minus-neural | -2.773 [-3.881, -1.530] | +6.094 [+4.798, +7.403] | +4.193 [+3.138, +5.306] |
| monet-neural-n1000000-w2048-d2-free-minus-neural | -3.053 [-4.167, -1.862] | +5.456 [+4.219, +6.745] | +3.392 [+2.324, +4.505] |
| monet-neural-n4000000-w1024-d2-free-minus-neural | -3.262 [-4.343, -2.057] | +5.189 [+3.913, +6.563] | +3.620 [+2.604, +4.649] |
| monet-neural-n4000000-w2048-d2-free-minus-neural | -3.346 [-4.434, -2.155] | +5.365 [+4.140, +6.745] | +3.268 [+2.272, +4.375] |
| monet-neural-n4000000-w1024-d16-free-minus-neural | +7.591 [+6.523, +8.659] | +8.900 [+7.702, +10.176] | +1.966 [+1.068, +3.001] |
| openalex-free16-minus-free2 | +18.444 [+17.624, +19.258] | +16.146 [+15.046, +17.240] | +4.355 [+3.561, +5.195] |
| openalex-neural-n1000000-w1024-d2-free-minus-neural | -7.617 [-8.451, -6.771] | +0.638 [-0.489, +1.752] | +8.034 [+7.011, +9.102] |
| openalex-neural-n1000000-w2048-d2-free-minus-neural | -7.109 [-7.949, -6.217] | +0.924 [-0.163, +2.096] | +7.474 [+6.497, +8.451] |
| openalex-neural-n4000000-w1024-d2-free-minus-neural | -8.477 [-9.291, -7.630] | +0.964 [-0.208, +2.201] | +8.359 [+7.292, +9.440] |
| openalex-neural-n4000000-w2048-d2-free-minus-neural | -8.939 [-9.805, -8.092] | +0.775 [-0.371, +2.005] | +8.294 [+7.207, +9.317] |
| openalex-neural-n4000000-w1024-d16-free-minus-neural | +7.305 [+6.458, +8.145] | +14.017 [+12.884, +15.176] | +7.448 [+6.497, +8.424] |

[All registered paired effects](free-panel-effects.csv) include six recovery/zero axes, five mean inverse budgets, source-distance excess and every scale metric.

## Validity, meaning, cost and remaining questions

Validity checks bind exact roles and canonical vectors, test self exclusion, stable source ties and flat-map fractional/inverse behavior, witness source-graph arithmetic independently, capture actual initialization and require finite output. The inherited multiscale qualification tests tie integration, chance correction and trustworthiness/continuity.

Mechanism: a better fitted2D panel layout would show that this neural projection falls below attainable geometry for these points. It would leave target, optimization, network capacity and generalization explanations open. A 16D benefit adds an output-dimension tradeoff within the tested recipe. A weak free layout is a recipe-specific result, not an impossibility theorem.

Utility is limited to this fixed panel. Coordinates are fitted state, not a reusable inference model or a catalog service. Conditional 2,000-query-family intervals omit fitting, panel-draw and simultaneous uncertainty; the fitted queries are not independent generalization tests. **Promotion is not assessed.**

Costs: this continuation reserves at most 22.5 CPU-core hours including controllers, no new GPU hours and about 0.10 GiB retained output. Actual failed and successful stages enter campaign accounting. Graph construction uses a 64-row cost pilot; cost rejection leaves the cell unresolved. The 36-hour deadline and earlier fit/work cutoffs remain unchanged.

| Space / dimension | Native fit seconds | Total fit-stage seconds including preparation |
|---|---:|---:|
| monet / 16D | 3.63 | 15.27 |
| monet / 2D | 3.34 | 15.18 |
| openalex / 16D | 3.54 | 12.91 |
| openalex / 2D | 3.24 | 12.64 |

The distinguishing next observation would be a separately registered teacher/student fit or out-of-sample insertion test that controls the training information more closely. The current experiment does not complete either question.

- [Frozen registration](/data2/latent-basemap-research/universality-capacity-20261028/registrations/U4-free-panel-geometry-v1.json) (gsv).
- [Canonical-ID scorer repair](/data2/latent-basemap-research/universality-capacity-20261028/registrations/U4-free-panel-scoring-v2.json) (gsv).
- [free-panel-graph-monet-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-graph-monet-v1.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-graph-openalex-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-graph-openalex-v1.json) (gsv): source bindings, numerical outcomes and costs.
- [fit](/data2/latent-basemap-research/universality-capacity-20261028/data/monet/free-panel-d16-v1/fit.json) (gsv): source bindings, numerical outcomes and costs.
- [fit](/data2/latent-basemap-research/universality-capacity-20261028/data/monet/free-panel-d2-v1/fit.json) (gsv): source bindings, numerical outcomes and costs.
- [fit](/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/free-panel-d16-v1/fit.json) (gsv): source bindings, numerical outcomes and costs.
- [fit](/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/free-panel-d2-v1/fit.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-monet-free-d16-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-monet-free-d16-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-monet-free-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-monet-free-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-monet-neural-n1000000-w1024-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-monet-neural-n1000000-w1024-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-monet-neural-n1000000-w2048-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-monet-neural-n1000000-w2048-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-monet-neural-n4000000-w1024-d16-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-monet-neural-n4000000-w1024-d16-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-monet-neural-n4000000-w1024-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-monet-neural-n4000000-w1024-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-monet-neural-n4000000-w2048-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-monet-neural-n4000000-w2048-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-openalex-free-d16-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-openalex-free-d16-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-openalex-free-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-openalex-free-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-openalex-neural-n1000000-w1024-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-openalex-neural-n1000000-w1024-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-openalex-neural-n1000000-w2048-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-openalex-neural-n1000000-w2048-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-openalex-neural-n4000000-w1024-d16-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-openalex-neural-n4000000-w1024-d16-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-openalex-neural-n4000000-w1024-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-openalex-neural-n4000000-w1024-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-score-openalex-neural-n4000000-w2048-d2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-score-openalex-neural-n4000000-w2048-d2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-monet-free16-minus-free2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-monet-free16-minus-free2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-monet-neural-n1000000-w1024-d2-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-monet-neural-n1000000-w1024-d2-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-monet-neural-n1000000-w2048-d2-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-monet-neural-n1000000-w2048-d2-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-monet-neural-n4000000-w1024-d16-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-monet-neural-n4000000-w1024-d16-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-monet-neural-n4000000-w1024-d2-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-monet-neural-n4000000-w1024-d2-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-monet-neural-n4000000-w2048-d2-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-monet-neural-n4000000-w2048-d2-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-openalex-free16-minus-free2-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-openalex-free16-minus-free2-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-openalex-neural-n1000000-w1024-d2-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-openalex-neural-n1000000-w1024-d2-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-openalex-neural-n1000000-w2048-d2-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-openalex-neural-n1000000-w2048-d2-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-openalex-neural-n4000000-w1024-d16-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-openalex-neural-n4000000-w1024-d16-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-openalex-neural-n4000000-w1024-d2-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-openalex-neural-n4000000-w1024-d2-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
- [free-panel-contrast-openalex-neural-n4000000-w2048-d2-free-minus-neural-v2](/data2/latent-basemap-research/universality-capacity-20261028/reports/free-panel-contrast-openalex-neural-n4000000-w2048-d2-free-minus-neural-v2.json) (gsv): source bindings, numerical outcomes and costs.
