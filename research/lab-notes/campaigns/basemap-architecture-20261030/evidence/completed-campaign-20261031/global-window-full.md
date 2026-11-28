# Local/global tradeoffs depend on population and dataset

[Prospective design](global-window-full-plan.md) · [One-million comparison](global-window-bridge.md) · [Window synthesis](window-synthesis.md) · [Selected query examples](global-window-full-cases.html)

At the full populations, native windows improve tight recovery over the wide global3D map in both datasets. OpenAlex retains a clear broad-neighborhood penalty for windows. In MONET, the earlier broad penalty no longer appears as a resolved difference at69.7M: native maps improve B250 while B2000 remains unresolved. This does not establish broad-budget equivalence or reliable fine detail.

The comparison uses exactly matched query identities, family labels, CPU-FP64 source targets and full-population budgets at4M and each full clean population. All maps stay fixed. Global coordinates use the qualified CPU-FP32 path in both tiers; H45’s GPU one-million coordinates are not substituted into the population interaction.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-global-window-full-v1.json). New bounds **0.533 CPU-core hours, zero GPU-stage hours and0.024GiB**. No new map, rank or source-vector computation. All constituent absolute outcomes were exposed before this paired exploratory analysis.

![Global and local maps as unseen populations grow](figures/global-window-full-v1.svg)

## OpenAlex

| Population / map | B15, % | B250, % | B2000, % | Zero B15, % | Visible source mass, % |
|---|---:|---:|---:|---:|---:|
| [4,000,000 / global](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/density-scores/openalex-A4000000-w2048-d3-s42-clean-r4000000.json) | 2.669 | 23.424 | 54.264 | 72.656 | 100.000 |
| [4,000,000 / native16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/4000000-d3-current.json) | 3.574 | 22.988 | 45.312 | 67.285 | 68.685 |
| [4,000,000 / native64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/4000000-d3-current.json) | 3.652 | 21.803 | 37.604 | 66.016 | 47.936 |
| [6,275,644 / global](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/density-scores/openalex-A4000000-w2048-d3-s42-clean-r6275644.json) | 2.057 | 19.043 | 49.824 | 77.637 | 100.000 |
| [6,275,644 / native16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/6275644-d3-current.json) | 2.878 | 19.538 | 42.083 | 73.047 | 68.906 |
| [6,275,644 / native64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/6275644-d3-current.json) | 3.014 | 18.932 | 35.690 | 71.387 | 48.392 |

| Full-population map | Queries unable to recover half the target mass, % | Median budget among reachable queries | 90th-percentile budget among reachable queries |
|---|---:|---:|---:|
| global | 0.000 | 1,975.5 | 114,746.6 |
| native16 | 27.246 | 1,659.0 | 40,253.2 |
| native64 | 54.688 | 866.5 | 12,684.9 |

An unreachable query lacks enough source-neighbor mass inside its window, even if every eligible map point is inspected. Required-budget quantiles exclude those queries for native maps; their apparently lower median cannot be read as an unconditional advantage. These are retained empirical summaries on1,024 queries, with no new confidence interval or adequacy threshold.

| Full-population map | Mean clipped source-distance excess | Median | 95th percentile | 99th percentile |
|---|---:|---:|---:|---:|
| global | 0.2099 | 0.2064 | 0.3898 | 0.4826 |
| native16 | 0.2032 | 0.1987 | 0.3925 | 0.4732 |
| native64 | 0.1954 | 0.1890 | 0.3830 | 0.4717 |

Source-distance excess is max(0, returned point’s source cosine distance minus the query’s source15 cutoff), pooled across the15 returned map neighbors per query. Zeros remain in every summary. Its units are cosine distance, not a fraction of mistakes or a semantic label. Global excess uses FP64 arithmetic; native excess uses FP32, so these original descriptive summaries remain separate and are excluded from paired effects. Tail percentiles describe the15,360 returned pairs, which are not independent observations.


| Full native minus global | B15, pp [95% CI] | B250 | B2000 | Original guards |
|---|---|---|---|---|
| native16 | +0.820 [+0.436, +1.198] | +0.495 [-0.866, +1.875] | -7.741 [-9.661, -5.879] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: passed |
| native64 | +0.957 [+0.534, +1.387] | -0.111 [-1.569, +1.380] | -14.134 [-16.192, -12.064] | B2000_guard: not passed, useful_B15: passed, zero_B15_guard: passed |

| Change in native/global advantage,4M→full | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| native16 | -0.085 [-0.430, +0.267] | +0.931 [+0.254, +1.660] | +1.211 [+0.371, +2.123] |
| native64 | -0.026 [-0.378, +0.339] | +1.510 [+0.775, +2.272] | +2.526 [+1.706, +3.379] |

[Every paired budget, zero-tail, coverage, inverse-reachability, eligible-count and source/overview cohort contrast](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/global-window-full-v1/contrasts.json). Original linked profiles preserve absolute tails and density/collisions.

A positive population interaction means the local/global difference improves; it does not mean either map’s absolute recovery improves. Current nearest source neighbors change with population. Added competition and neighbor replacement are not separated by this cross-system interaction.

[Ten fixed-rule illustrative selections](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/global-window-full-v1/cases.json) include target IDs/weights, exact rank intervals, source cutoff and both map-neighbor lists. Largest-effect/coverage examples are not prevalence estimates; duplicate selections remain explicit and no semantic labels are invented.

## MONET

| Population / map | B15, % | B250, % | B2000, % | Zero B15, % | Visible source mass, % |
|---|---:|---:|---:|---:|---:|
| [4,000,000 / global](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/density-scores/monet-A4000000-w2048-d3-s42-clean-r4000000.json) | 6.309 | 45.059 | 80.033 | 52.148 | 100.000 |
| [4,000,000 / native16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/4000000-d3-current.json) | 8.014 | 43.145 | 67.988 | 45.996 | 77.461 |
| [4,000,000 / native64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/4000000-d3-current.json) | 7.949 | 41.549 | 60.833 | 43.945 | 66.973 |
| [69,722,800 / global](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/density-scores/monet-A4000000-w2048-d3-s42-clean-r69722800.json) | 1.380 | 11.432 | 39.661 | 84.473 | 100.000 |
| [69,722,800 / native16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/69722800-d3-current.json) | 2.240 | 13.965 | 39.922 | 78.027 | 80.469 |
| [69,722,800 / native64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/69722800-d3-current.json) | 2.161 | 13.548 | 39.193 | 76.855 | 70.026 |

| Full-population map | Queries unable to recover half the target mass, % | Median budget among reachable queries | 90th-percentile budget among reachable queries |
|---|---:|---:|---:|
| global | 0.000 | 3,568.0 | 120,868.8 |
| native16 | 17.871 | 2,656.0 | 25,791.0 |
| native64 | 30.566 | 2,060.0 | 19,162.0 |

An unreachable query lacks enough source-neighbor mass inside its window, even if every eligible map point is inspected. Required-budget quantiles exclude those queries for native maps; their apparently lower median cannot be read as an unconditional advantage. These are retained empirical summaries on1,024 queries, with no new confidence interval or adequacy threshold.

| Full-population map | Mean clipped source-distance excess | Median | 95th percentile | 99th percentile |
|---|---:|---:|---:|---:|
| global | 0.2128 | 0.1695 | 0.5648 | 0.7330 |
| native16 | 0.1946 | 0.1482 | 0.5541 | 0.7523 |
| native64 | 0.2028 | 0.1465 | 0.6045 | 0.8139 |

Source-distance excess is max(0, returned point’s source cosine distance minus the query’s source15 cutoff), pooled across the15 returned map neighbors per query. Zeros remain in every summary. Its units are cosine distance, not a fraction of mistakes or a semantic label. Global excess uses FP64 arithmetic; native excess uses FP32, so these original descriptive summaries remain separate and are excluded from paired effects. Tail percentiles describe the15,360 returned pairs, which are not independent observations.


| Full native minus global | B15, pp [95% CI] | B250 | B2000 | Original guards |
|---|---|---|---|---|
| native16 | +0.859 [+0.521, +1.198] | +2.533 [+1.471, +3.561] | +0.260 [-1.361, +2.005] | B2000_guard: not passed, useful_B15: passed, zero_B15_guard: passed |
| native64 | +0.781 [+0.475, +1.094] | +2.116 [+1.119, +3.066] | -0.469 [-2.207, +1.348] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: passed |

| Change in native/global advantage,4M→full | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| native16 | -0.846 [-1.523, -0.143] | +4.447 [+2.806, +6.016] | +12.305 [+10.443, +14.239] |
| native64 | -0.859 [-1.536, -0.208] | +5.625 [+4.056, +7.305] | +18.730 [+16.999, +20.671] |

[Every paired budget, zero-tail, coverage, inverse-reachability, eligible-count and source/overview cohort contrast](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/global-window-full-v1/contrasts.json). Original linked profiles preserve absolute tails and density/collisions.

A positive population interaction means the local/global difference improves; it does not mean either map’s absolute recovery improves. Current nearest source neighbors change with population. Added competition and neighbor replacement are not separated by this cross-system interaction.

[Ten fixed-rule illustrative selections](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/global-window-full-v1/cases.json) include target IDs/weights, exact rank intervals, source cutoff and both map-neighbor lists. Largest-effect/coverage examples are not prevalence estimates; duplicate selections remain explicit and no semantic labels are invented.

**Validity:** exact identity and inherited rank/source/coordinate checks pass in both datasets. **Mechanism:** the complete-system tradeoff depends on population and dataset; fitting, routing, visibility and insertion remain bundled. **Utility:** the complete original combined guard is not passed by any full native/global comparison. OpenAlex fails on a resolved broad loss; MONET remains too uncertain to establish its narrow broad-preservation margin. **Promotion:** not assessed.

Global source-distance excess uses FP64 cosine and native excess FP32. Both descriptive panels remain available, but that auxiliary feature is excluded from paired effects. Main source targets and map ranks are matched. Movement between unrelated frames and a causal timing ratio are not inferred. [Whole insertion costs](tapered-root-bulk.md) · [Full static index costs](full-window-lookup.md) · [Resident lookup results](resident-windows.md).
