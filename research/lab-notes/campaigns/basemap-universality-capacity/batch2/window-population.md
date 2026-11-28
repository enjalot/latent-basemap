# How does a fixed atlas handle more unseen points?

[Scientific plan](window-population-plan.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-window-population-v1.json) · [Window coverage](overlap-coverage.md) · [Resources](resource-accounting.md)

The same persistent 2D overview, 16 windows, local chart coordinates and 65,536 training points receive a larger unseen population. No map is refitted as references grow from 262,144 to one million. Four controls separate candidate restriction, insertion through local source anchors, learned local geometry and attraction-only arrival placement. The unfiltered native overview remains a current-target control.

Exactly 1,024 previously exposed density-development query families are used in both datasets. Their identities were frozen before the new outcomes. Old 4,096-query profiles are subset by identity; their old aggregates are not mixed with these results. Source15 truth uses the inherited qualified CUDA-FP32 arithmetic, distinct from the neural full-corpus study’s CPU-FP64 truth. Conditional family intervals do not measure fit or draw variability.

Local barycenter and attraction coordinates share the same raw chart frame. Their distances are defined only within an owner window. An explicit raw-frame 262K bridge avoids assuming that a similarity alignment preserves FP32 rank ties. Original query and 262K reference coordinates, owners, anchor identities/distances and query optimizer statistics must remain bitwise identical.

The 33-stage roster has full bounds of 30.856 CPU-core hours, 0.678 GPU-stage hours and 0.15 GiB new storage. Complete enrolled forecast at admission: 229.692/232 CPU-core hours before the closeout reserve and 15.045/24 GPU-stage hours. The post-capacity storage forecast is 5.849 GiB; earlier peak and 36-hour deadline remain unchanged.

![Recovery as the unchanged atlas receives more points](figures/window-population-density.svg)

Points show current-source-target recovery and conditional 95% family intervals. Lines join two measured populations; they are not interpolated predictions. Coordinates and windows stay fixed. The fixed-target competition analysis below separates added competitors from changed source neighbors.

Numerical qualification: **passed**. [Exhaustive tie, role-subset and fixed-target checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-window-population-qualification-v1.json).

The original qualification failed because its legacy dense reference omitted top-15 diagnostics at zero source coverage. The separately registered v2 check verifies exact positions and distances against a direct exhaustive oracle for all 16 fixture queries, including 6 with zero coverage. It also preserves all dense recall/rank, fixed-target and duplicate/subset checks. [Repair evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-window-population-qualification-v2.json). The failed attempt remains charged; production scoring, roles and scientific gates are unchanged.

### Exact scoring execution

The original combined-tree scorer hit its cost gate in several cells. A [separate execution registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-window-population-partition-score-v2.json) groups queries by their fixed owner and builds an exact reference tree for that owner. Full source targets, full-population budget denominators, distances and scientific gates are unchanged. Successful original profiles are reused; only missing cost-limited profiles receive one new attempt. This is evaluation cost, not a change to insertion or serving performance.

The new roster reserves 27.583 CPU-core hours, zero GPU hours and 0.04 GiB. Original failed attempts remain charged.

Qualification **passed**: all numerical arrays match the original scorer on synthetic 2D/3D ties, duplicates, zero coverage and fixed-target fixtures, and all 16 dataset/model/target calibration cases. An independent exhaustive top-15 oracle covers every synthetic row. [Evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-window-population-partition-score-qualification-v2.json). Ordered calibration timings are not controlled speedup estimates.

## OpenAlex

[Original cost-limited profiles and partial analyses](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-v1) remain preserved. The tables below use the exact scoring successor, including hardlinked successful original profiles. [Execution provenance](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/execution-prepare.json).

Projection completed in 83.6s, including 45.7s of reference loading. All original query and 262,144 reference coordinates/owners match bitwise. [Full projection, anchor checks, optimizer statistics and persistence evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/projection.json). These are coordinate-generation timings, separate from inherited complete serving benchmarks.

At one million references, attraction-only insertion adds **+1.100 [+0.788, +1.419]pp B15**, +8.366 [+7.480, +9.297]pp B250 and +7.409 [+6.517, +8.327]pp B2000 over the same raw local charts with barycentric insertion. Absolute attraction B15 is **2.812%**, while **74.121%** of queries recover no source target at B15. Relative gains leave substantial fine detail unresolved.

The owner window contains an average 65.87% of full-source target mass. For 31.74% of queries, recovering half of the source target mass is impossible within that window, regardless of local rank quality. This coverage limit is separate from the much larger zero-recovery rate at the tight budget.

The extra learned local geometry, after using local anchors, changes B15 +0.339 [+0.033, +0.632]pp, B250 +1.608 [+0.775, +2.429]pp and B2000 +2.591 [+1.569, +3.673]pp. This isolates a different contribution from the larger combined local-system gain.

Growing the fixed atlas from 262K to one million references changes attraction B15 by -3.164 [-3.639, -2.708]pp using each population’s current source neighbors. With the original 262K source targets held fixed, added competition changes B15 by -4.206 [-4.655, -3.743]pp. New current targets offset part of the loss; unchanged old coordinates alone do not guarantee density-robust recovery.

### 262144

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |
|---|---|---|---|---|---|---|
| [Unfiltered overview](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/262144-overview_all.json) | 2.129 | 13.607 | 36.680 | 83.691 | 100.000 | 262,144 |
| [Overview, window filtered](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/262144-overview_window.json) | 2.129 | 13.464 | 35.508 | 83.691 | 62.585 | 18,016 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/262144-local_anchor_overview.json) | 3.125 | 22.025 | 47.018 | 74.902 | 62.585 | 18,016 |
| [Local barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/262144-local_bary.json) | 3.639 | 25.098 | 47.747 | 71.387 | 62.585 | 18,016 |
| [Local attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/262144-local_attraction.json) | 5.977 | 33.626 | 50.202 | 58.691 | 62.585 | 18,016 |

Linked profiles retain all six budgets, uncertainty, tail quantiles, unreachable targets, source-distance excess, window/boundary cohorts and coordinate density. The fixed262K-target population deliberately has no newly admitted unfiltered-root profile.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| window_filter | +0.000 [+0.000, +0.000] | -0.143 [-0.306, +0.000] | -1.172 [-1.732, -0.612] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| restricted_anchor_insertion | +0.996 [+0.658, +1.328] | +8.561 [+7.552, +9.597] | +11.510 [+10.377, +12.728] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_geometry | +0.514 [+0.130, +0.944] | +3.073 [+2.109, +4.062] | +0.729 [-0.202, +1.615] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| arrival_objective | +2.337 [+1.901, +2.813] | +8.529 [+7.604, +9.460] | +2.454 [+1.862, +3.118] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_system | +3.848 [+3.327, +4.427] | +20.163 [+18.847, +21.549] | +14.694 [+13.470, +16.048] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full paired profile and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/262144-contrasts.json). A failed gate applies to this contrast and population; it does not reject the technique family.

### 1000000

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |
|---|---|---|---|---|---|---|
| [Unfiltered overview](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-overview_all.json) | 0.879 | 7.721 | 22.292 | 91.113 | 100.000 | 1,000,000 |
| [Overview, window filtered](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-overview_window.json) | 0.879 | 7.650 | 22.038 | 91.113 | 65.866 | 68,749 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-local_anchor_overview.json) | 1.374 | 12.799 | 35.137 | 86.426 | 65.866 | 68,749 |
| [Local barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-local_bary.json) | 1.712 | 14.408 | 37.728 | 83.398 | 65.866 | 68,749 |
| [Local attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-local_attraction.json) | 2.812 | 22.773 | 45.137 | 74.121 | 65.866 | 68,749 |

Linked profiles retain all six budgets, uncertainty, tail quantiles, unreachable targets, source-distance excess, window/boundary cohorts and coordinate density. The fixed262K-target population deliberately has no newly admitted unfiltered-root profile.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| window_filter | +0.000 [-0.020, +0.020] | -0.072 [-0.202, +0.013] | -0.254 [-0.495, -0.033] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| restricted_anchor_insertion | +0.495 [+0.260, +0.755] | +5.150 [+4.362, +6.003] | +13.099 [+11.836, +14.427] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| local_geometry | +0.339 [+0.033, +0.632] | +1.608 [+0.775, +2.429] | +2.591 [+1.569, +3.673] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| arrival_objective | +1.100 [+0.788, +1.419] | +8.366 [+7.480, +9.297] | +7.409 [+6.517, +8.327] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_system | +1.934 [+1.589, +2.305] | +15.124 [+13.860, +16.387] | +23.099 [+21.653, +24.583] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full paired profile and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-contrasts.json). A failed gate applies to this contrast and population; it does not reject the technique family.

### 1000000-fixed262144

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |
|---|---|---|---|---|---|---|
| [Overview, window filtered](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-fixed262144-overview_window.json) | 0.612 | 6.328 | 19.590 | 92.676 | 62.585 | 68,749 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-fixed262144-local_anchor_overview.json) | 0.853 | 10.078 | 30.911 | 89.941 | 62.585 | 68,749 |
| [Local barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-fixed262144-local_bary.json) | 0.964 | 11.875 | 33.828 | 89.160 | 62.585 | 68,749 |
| [Local attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-fixed262144-local_attraction.json) | 1.771 | 18.483 | 40.885 | 81.543 | 62.585 | 68,749 |

Linked profiles retain all six budgets, uncertainty, tail quantiles, unreachable targets, source-distance excess, window/boundary cohorts and coordinate density. The fixed262K-target population deliberately has no newly admitted unfiltered-root profile.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| restricted_anchor_insertion | +0.241 [+0.072, +0.410] | +3.750 [+3.047, +4.492] | +11.322 [+10.202, +12.546] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| local_geometry | +0.111 [-0.098, +0.319] | +1.797 [+1.087, +2.520] | +2.917 [+1.900, +4.024] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: not passed |
| arrival_objective | +0.807 [+0.547, +1.074] | +6.608 [+5.833, +7.481] | +7.057 [+6.191, +7.904] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_system | +1.159 [+0.885, +1.439] | +12.155 [+11.113, +13.281] | +21.296 [+19.941, +22.683] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full paired profile and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-fixed262144-contrasts.json). A failed gate applies to this contrast and population; it does not reject the technique family.

### More candidates versus different targets

| Map / contribution | B15, pp [95% CI] | B250 | B2000 | Coverage change, pp |
|---|---|---|---|---|
| Overview, window filtered / fixed262144_target_competition | -1.517 [-1.830, -1.211] | -7.135 [-7.878, -6.426] | -15.918 [-16.888, -15.007] | +0.000 [+0.000, +0.000] |
| Overview, window filtered / changed_source_targets | +0.267 [+0.104, +0.423] | +1.322 [+0.872, +1.764] | +2.448 [+1.842, +3.067] | +3.281 [+2.507, +4.036] |
| Overview, window filtered / total_population_change | -1.250 [-1.569, -0.938] | -5.814 [-6.537, -5.117] | -13.470 [-14.499, -12.506] | +3.281 [+2.507, +4.036] |
| Overview via local anchors / fixed262144_target_competition | -2.272 [-2.637, -1.901] | -11.947 [-12.786, -11.087] | -16.107 [-17.090, -15.176] | +0.000 [+0.000, +0.000] |
| Overview via local anchors / changed_source_targets | +0.521 [+0.299, +0.762] | +2.721 [+2.116, +3.288] | +4.225 [+3.431, +4.987] | +3.281 [+2.507, +4.036] |
| Overview via local anchors / total_population_change | -1.751 [-2.103, -1.387] | -9.225 [-10.111, -8.307] | -11.882 [-13.021, -10.826] | +3.281 [+2.507, +4.036] |
| Local barycenter / fixed262144_target_competition | -2.676 [-3.028, -2.331] | -13.223 [-14.173, -12.285] | -13.919 [-14.818, -13.060] | +0.000 [+0.000, +0.000] |
| Local barycenter / changed_source_targets | +0.749 [+0.521, +0.977] | +2.533 [+1.927, +3.158] | +3.900 [+3.112, +4.648] | +3.281 [+2.507, +4.036] |
| Local barycenter / total_population_change | -1.927 [-2.298, -1.556] | -10.690 [-11.654, -9.713] | -10.020 [-11.087, -8.971] | +3.281 [+2.507, +4.036] |
| Local attraction / fixed262144_target_competition | -4.206 [-4.655, -3.743] | -15.143 [-16.087, -14.245] | -9.316 [-10.072, -8.594] | +0.000 [+0.000, +0.000] |
| Local attraction / changed_source_targets | +1.042 [+0.749, +1.328] | +4.290 [+3.535, +5.007] | +4.251 [+3.489, +4.987] | +3.281 [+2.507, +4.036] |
| Local attraction / total_population_change | -3.164 [-3.639, -2.708] | -10.853 [-11.908, -9.896] | -5.065 [-6.087, -4.115] | +3.281 [+2.507, +4.036] |

[Identity, coverage and fixed-budget monotonicity checks; unresolved models](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/density-contrasts.json). Original262K targets under one-million competition differ from a future fixed1M-target study at four million. Scaled budgets change absolute candidate count and do not receive the fixed-budget monotonicity claim.

## MONET

[Original cost-limited profiles and partial analyses](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-v1) remain preserved. The tables below use the exact scoring successor, including hardlinked successful original profiles. [Execution provenance](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/execution-prepare.json).

Projection completed in 201.5s, including 161.5s of reference loading. All original query and 262,144 reference coordinates/owners match bitwise. [Full projection, anchor checks, optimizer statistics and persistence evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/projection.json). These are coordinate-generation timings, separate from inherited complete serving benchmarks.

At one million references, attraction-only insertion adds **+0.938 [+0.508, +1.361]pp B15**, +5.716 [+4.648, +6.751]pp B250 and +2.012 [+1.354, +2.682]pp B2000 over the same raw local charts with barycentric insertion. Absolute attraction B15 is **9.082%**, while **44.043%** of queries recover no source target at B15. Relative gains leave substantial fine detail unresolved.

The owner window contains an average 75.12% of full-source target mass. For 23.44% of queries, recovering half of the source target mass is impossible within that window, regardless of local rank quality. This coverage limit is separate from the much larger zero-recovery rate at the tight budget.

The extra learned local geometry, after using local anchors, changes B15 +0.052 [-0.495, +0.605]pp, B250 +0.286 [-0.912, +1.445]pp and B2000 -0.833 [-1.732, +0.039]pp. This isolates a different contribution from the larger combined local-system gain.

Growing the fixed atlas from 262K to one million references changes attraction B15 by -8.340 [-9.134, -7.513]pp using each population’s current source neighbors. With the original 262K source targets held fixed, added competition changes B15 by -12.096 [-12.962, -11.243]pp. New current targets offset part of the loss; unchanged old coordinates alone do not guarantee density-robust recovery.

### 262144

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |
|---|---|---|---|---|---|---|
| [Unfiltered overview](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/262144-overview_all.json) | 12.103 | 43.229 | 62.096 | 50.781 | 100.000 | 262,144 |
| [Overview, window filtered](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/262144-overview_window.json) | 12.018 | 43.001 | 60.228 | 51.172 | 73.411 | 17,103 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/262144-local_anchor_overview.json) | 14.967 | 57.083 | 70.078 | 38.086 | 73.411 | 17,103 |
| [Local barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/262144-local_bary.json) | 14.967 | 56.947 | 69.479 | 35.059 | 73.411 | 17,103 |
| [Local attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/262144-local_attraction.json) | 17.422 | 60.762 | 69.082 | 28.223 | 73.411 | 17,103 |

Linked profiles retain all six budgets, uncertainty, tail quantiles, unreachable targets, source-distance excess, window/boundary cohorts and coordinate density. The fixed262K-target population deliberately has no newly admitted unfiltered-root profile.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| window_filter | -0.085 [-0.163, -0.020] | -0.228 [-0.560, +0.078] | -1.868 [-2.520, -1.198] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| restricted_anchor_insertion | +2.949 [+2.148, +3.783] | +14.082 [+12.519, +15.567] | +9.850 [+8.659, +10.964] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_geometry | -0.000 [-0.749, +0.755] | -0.137 [-1.243, +0.886] | -0.599 [-1.179, -0.033] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| arrival_objective | +2.454 [+1.855, +3.073] | +3.815 [+2.995, +4.622] | -0.397 [-0.742, -0.039] | B2000_guard: not passed, useful_B15: pass, zero_B15_guard: pass |
| local_system | +5.404 [+4.329, +6.478] | +17.760 [+15.962, +19.395] | +8.854 [+7.591, +9.988] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full paired profile and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/262144-contrasts.json). A failed gate applies to this contrast and population; it does not reject the technique family.

### 1000000

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |
|---|---|---|---|---|---|---|
| [Unfiltered overview](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-overview_all.json) | 6.348 | 32.682 | 52.305 | 60.547 | 100.000 | 1,000,000 |
| [Overview, window filtered](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-overview_window.json) | 6.335 | 32.624 | 52.194 | 60.645 | 75.124 | 65,290 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-local_anchor_overview.json) | 8.092 | 43.242 | 66.400 | 51.855 | 75.124 | 65,290 |
| [Local barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-local_bary.json) | 8.145 | 43.529 | 65.566 | 49.219 | 75.124 | 65,290 |
| [Local attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-local_attraction.json) | 9.082 | 49.245 | 67.578 | 44.043 | 75.124 | 65,290 |

Linked profiles retain all six budgets, uncertainty, tail quantiles, unreachable targets, source-distance excess, window/boundary cohorts and coordinate density. The fixed262K-target population deliberately has no newly admitted unfiltered-root profile.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| window_filter | -0.013 [-0.039, +0.000] | -0.059 [-0.241, +0.078] | -0.111 [-0.527, +0.293] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| restricted_anchor_insertion | +1.758 [+1.178, +2.331] | +10.618 [+9.121, +12.083] | +14.206 [+12.695, +15.664] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_geometry | +0.052 [-0.495, +0.605] | +0.286 [-0.912, +1.445] | -0.833 [-1.732, +0.039] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| arrival_objective | +0.938 [+0.508, +1.361] | +5.716 [+4.648, +6.751] | +2.012 [+1.354, +2.682] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_system | +2.747 [+2.012, +3.470] | +16.621 [+14.746, +18.457] | +15.384 [+13.659, +17.018] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full paired profile and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-contrasts.json). A failed gate applies to this contrast and population; it does not reject the technique family.

### 1000000-fixed262144

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |
|---|---|---|---|---|---|---|
| [Overview, window filtered](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-fixed262144-overview_window.json) | 3.672 | 28.893 | 49.525 | 69.141 | 73.411 | 65,290 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-fixed262144-local_anchor_overview.json) | 4.466 | 38.561 | 63.750 | 60.840 | 73.411 | 65,290 |
| [Local barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-fixed262144-local_bary.json) | 4.642 | 38.464 | 63.047 | 59.668 | 73.411 | 65,290 |
| [Local attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-fixed262144-local_attraction.json) | 5.326 | 43.529 | 65.195 | 54.785 | 73.411 | 65,290 |

Linked profiles retain all six budgets, uncertainty, tail quantiles, unreachable targets, source-distance excess, window/boundary cohorts and coordinate density. The fixed262K-target population deliberately has no newly admitted unfiltered-root profile.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| restricted_anchor_insertion | +0.794 [+0.443, +1.152] | +9.668 [+8.177, +11.094] | +14.225 [+12.702, +15.618] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| local_geometry | +0.176 [-0.221, +0.605] | -0.098 [-1.257, +0.996] | -0.703 [-1.660, +0.202] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| arrival_objective | +0.684 [+0.397, +0.977] | +5.065 [+3.997, +6.074] | +2.148 [+1.491, +2.780] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| local_system | +1.654 [+1.172, +2.142] | +14.635 [+12.838, +16.309] | +15.671 [+14.010, +17.240] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full paired profile and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-fixed262144-contrasts.json). A failed gate applies to this contrast and population; it does not reject the technique family.

### More candidates versus different targets

| Map / contribution | B15, pp [95% CI] | B250 | B2000 | Coverage change, pp |
|---|---|---|---|---|
| Overview, window filtered / fixed262144_target_competition | -8.346 [-9.160, -7.533] | -14.108 [-15.352, -12.982] | -10.703 [-11.771, -9.629] | +0.000 [+0.000, +0.000] |
| Overview, window filtered / changed_source_targets | +2.663 [+2.155, +3.151] | +3.730 [+2.995, +4.453] | +2.669 [+1.999, +3.320] | +1.712 [+1.042, +2.428] |
| Overview, window filtered / total_population_change | -5.684 [-6.432, -4.941] | -10.378 [-11.654, -9.225] | -8.034 [-9.199, -6.888] | +1.712 [+1.042, +2.428] |
| Overview via local anchors / fixed262144_target_competition | -10.501 [-11.354, -9.635] | -18.522 [-19.850, -17.305] | -6.328 [-7.116, -5.599] | +0.000 [+0.000, +0.000] |
| Overview via local anchors / changed_source_targets | +3.626 [+3.060, +4.212] | +4.681 [+3.887, +5.469] | +2.650 [+1.934, +3.366] | +1.712 [+1.042, +2.428] |
| Overview via local anchors / total_population_change | -6.875 [-7.669, -6.107] | -13.841 [-15.176, -12.585] | -3.678 [-4.597, -2.799] | +1.712 [+1.042, +2.428] |
| Local barycenter / fixed262144_target_competition | -10.326 [-11.198, -9.505] | -18.483 [-19.785, -17.259] | -6.432 [-7.161, -5.664] | +0.000 [+0.000, +0.000] |
| Local barycenter / changed_source_targets | +3.503 [+2.936, +4.043] | +5.065 [+4.277, +5.872] | +2.520 [+1.842, +3.177] | +1.712 [+1.042, +2.428] |
| Local barycenter / total_population_change | -6.823 [-7.591, -6.074] | -13.418 [-14.707, -12.220] | -3.913 [-4.785, -3.014] | +1.712 [+1.042, +2.428] |
| Local attraction / fixed262144_target_competition | -12.096 [-12.962, -11.243] | -17.233 [-18.484, -16.068] | -3.887 [-4.525, -3.314] | +0.000 [+0.000, +0.000] |
| Local attraction / changed_source_targets | +3.757 [+3.196, +4.297] | +5.716 [+4.870, +6.569] | +2.383 [+1.725, +3.067] | +1.712 [+1.042, +2.428] |
| Local attraction / total_population_change | -8.340 [-9.134, -7.513] | -11.517 [-12.774, -10.293] | -1.504 [-2.435, -0.612] | +1.712 [+1.042, +2.428] |

[Identity, coverage and fixed-budget monotonicity checks; unresolved models](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/density-contrasts.json). Original262K targets under one-million competition differ from a future fixed1M-target study at four million. Scaled budgets change absolute candidate count and do not receive the fixed-budget monotonicity claim.

Validity, mechanism, utility and promotion are separate. Every point receives coordinates from frozen training support without interactions with other arrivals. Source lookup is part of insertion cost; plotted coordinates are persistent within the named overview or chart. No promotion, continuous seam guarantee, new confirmation result or four-million window-quality claim is made.
