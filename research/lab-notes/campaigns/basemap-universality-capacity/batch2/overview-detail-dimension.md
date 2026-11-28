# Can 3D detail extend a fixed 2D overview?

[Scientific plan](overview-detail-dimension-plan.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-overview-detail-dimension-v1.json) · [Matched 2D population study](window-population.md) · [Resource accounting](resource-accounting.md)

The overview,16windows,65,536training points,source graphs and arrival anchors stay fixed. New native3Dlocal charts are compared with the completed2Dcharts using barycentric and attraction-only insertion. Every arriving point receives persistent coordinates independently of other arrivals. The root remains2D; local distances belong to a named chart.

The same1,024exposed density-development families,source truth and262K/1M/fixed262K-target populations are retained. All old1Mreference and5,120query2Dcoordinates/owners must reproduce exactly before any3Dprofile is accepted. Conditional family intervals describe fixed fits and query roles,not seed/draw variability or confirmation.

Full new bounds:20.211 CPU-core hours,1.189 GPU-stage hours and0.18GiB retained. Full enrolled forecast at admission:166.448/232CPU-core hours before the8-hour closeout reserve,15.637/24GPU-stage hours.

![Matched 2D and 3D local detail at one million references](figures/overview-detail-dimension.svg)

Bars show all four matched cells and pointwise conditional 95% family intervals. B denotes barycentric insertion; A denotes attraction placement. Paired effects, rather than overlap of these intervals, determine the registered contrasts below.

Disk admission waits for the full-MONET projection’s terminal receipt. This is a resource dependency: either success or failure releases its reservation. At registration, concurrent full reservations forecast6.681GiB; after that reservation closes, the full proposed roster plus all other reservations and closeout forecast5.601/6GiB. The live storage guard is unchanged. Barrier: **closed**. [Receipt](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/jobs/41-capacity-full-stream-project-monet/receipt.json).

Reused-kernel qualification: **passed**. [Evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-overview-detail-dimension-qualification-v1.json).

## OpenAlex

All16native3Dcharts completed in35.6s, with exact fuzzy-edge counts/weight sums matched to the2Dfits. [Fit and per-chart receipts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/local-fit.json). Equal epochs do not mean equal compute; initialization shape and optimization stream differ.

All1Mreference and5,120query2Dcontrol coordinates/owners match exactly.3Dplacement completed in95.5s including reconstruction of those controls. [Projection, optimizer and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/projection.json). This stage timing is separate from complete serving costs.

At one million references, adding a third local dimension after attraction is already present changes B15 by **+1.400 [+1.042, +1.745]pp**, B250 by +3.796 [+3.105, +4.486]pp and B2000 by +2.474 [+1.758, +3.210]pp. Absolute 3D-attraction B15 is **4.212%**; **66.309%** of queries recover no source target at that budget. The positive dimension contrast does not establish adequate fine detail.

Within 3D, attraction changes B15 by +1.309 [+0.937, +1.673]pp and B2000 by +2.279 [+1.556, +2.963]pp. The original useful-B15 margin is passed; the B2000 non-harm guard is passed. A failed non-harm guard is not, by itself, evidence of a resolved harmful effect.

The dimension-by-arrival interaction is -2.526 [-3.405, -1.706]pp at B250 and -5.130 [-6.029, -4.238]pp at B2000: the benefits overlap at these budgets. Dimension changes native geometry, scale and the optimization realization, so this is not a proof of an irreducible dimensional limit.

### 262144

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [d2_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/262144-local_bary.json) | 3.639 | 25.098 | 47.747 | 71.387 | 62.585 |
| [d2_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/262144-local_attraction.json) | 5.977 | 33.626 | 50.202 | 58.691 | 62.585 |
| [d3_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/262144-local_bary.json) | 5.944 | 31.875 | 52.962 | 59.570 | 62.585 |
| [d3_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/262144-local_attraction.json) | 8.203 | 36.432 | 52.507 | 50.781 | 62.585 |

Linked profiles retain all six budgets, uncertainty, tails, unreachable targets, source excess, collision density and window/boundary cohorts.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| objective_2d | +2.337 [+1.901, +2.813] | +8.529 [+7.604, +9.460] | +2.454 [+1.862, +3.118] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| objective_3d | +2.259 [+1.764, +2.760] | +4.557 [+3.828, +5.293] | -0.456 [-0.918, -0.013] | B2000_guard: not passed, useful_B15: pass, zero_B15_guard: pass |
| dimension_barycenter | +2.305 [+1.908, +2.722] | +6.777 [+5.970, +7.617] | +5.215 [+4.459, +6.068] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +2.227 [+1.803, +2.643] | +2.806 [+2.155, +3.438] | +2.305 [+1.621, +3.040] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_objective_interaction | -0.078 [-0.573, +0.378] | -3.971 [-4.863, -3.105] | -2.910 [-3.652, -2.194] | Explanatory interaction |
| combined_change | +4.564 [+3.984, +5.150] | +11.335 [+10.351, +12.324] | +4.759 [+3.939, +5.606] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full factorial and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/262144-factorial.json). Failed margins apply to the named comparison and population,not the whole family.

### 1000000

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [d2_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-local_bary.json) | 1.712 | 14.408 | 37.728 | 83.398 | 65.866 |
| [d2_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-local_attraction.json) | 2.812 | 22.773 | 45.137 | 74.121 | 65.866 |
| [d3_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/1000000-local_bary.json) | 2.904 | 20.729 | 45.332 | 74.609 | 65.866 |
| [d3_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/1000000-local_attraction.json) | 4.212 | 26.569 | 47.611 | 66.309 | 65.866 |

Linked profiles retain all six budgets, uncertainty, tails, unreachable targets, source excess, collision density and window/boundary cohorts.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| objective_2d | +1.100 [+0.788, +1.419] | +8.366 [+7.480, +9.297] | +7.409 [+6.517, +8.327] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| objective_3d | +1.309 [+0.937, +1.673] | +5.840 [+4.967, +6.667] | +2.279 [+1.556, +2.963] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_barycenter | +1.191 [+0.879, +1.530] | +6.322 [+5.605, +7.136] | +7.604 [+6.706, +8.509] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +1.400 [+1.042, +1.745] | +3.796 [+3.105, +4.486] | +2.474 [+1.758, +3.210] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_objective_interaction | +0.208 [-0.208, +0.612] | -2.526 [-3.405, -1.706] | -5.130 [-6.029, -4.238] | Explanatory interaction |
| combined_change | +2.500 [+2.077, +2.910] | +12.161 [+11.152, +13.190] | +9.883 [+8.822, +10.925] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full factorial and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/1000000-factorial.json). Failed margins apply to the named comparison and population,not the whole family.

### 1000000-fixed262144

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [d2_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-fixed262144-local_bary.json) | 0.964 | 11.875 | 33.828 | 89.160 | 62.585 |
| [d2_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-population-score-v2/1000000-fixed262144-local_attraction.json) | 1.771 | 18.483 | 40.885 | 81.543 | 62.585 |
| [d3_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/1000000-fixed262144-local_bary.json) | 1.842 | 16.289 | 40.853 | 80.957 | 62.585 |
| [d3_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/1000000-fixed262144-local_attraction.json) | 2.715 | 21.276 | 43.288 | 72.852 | 62.585 |

Linked profiles retain all six budgets, uncertainty, tails, unreachable targets, source excess, collision density and window/boundary cohorts.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| objective_2d | +0.807 [+0.547, +1.074] | +6.608 [+5.833, +7.481] | +7.057 [+6.191, +7.904] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| objective_3d | +0.872 [+0.553, +1.165] | +4.987 [+4.193, +5.762] | +2.435 [+1.784, +3.086] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_barycenter | +0.879 [+0.645, +1.126] | +4.414 [+3.776, +5.130] | +7.025 [+6.191, +7.910] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +0.944 [+0.651, +1.224] | +2.793 [+2.239, +3.372] | +2.402 [+1.719, +3.067] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_objective_interaction | +0.065 [-0.280, +0.378] | -1.621 [-2.383, -0.872] | -4.622 [-5.475, -3.776] | Explanatory interaction |
| combined_change | +1.751 [+1.432, +2.057] | +9.401 [+8.528, +10.345] | +9.460 [+8.489, +10.443] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full factorial and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/1000000-fixed262144-factorial.json). Failed margins apply to the named comparison and population,not the whole family.

### Density and competition

| Cell / change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| d2_barycenter / fixed262144_target_competition | -2.676 [-3.028, -2.331] | -13.223 [-14.173, -12.285] | -13.919 [-14.818, -13.060] |
| d2_barycenter / changed_source_targets | +0.749 [+0.521, +0.977] | +2.533 [+1.927, +3.158] | +3.900 [+3.112, +4.648] |
| d2_barycenter / total_population_change | -1.927 [-2.298, -1.556] | -10.690 [-11.654, -9.713] | -10.020 [-11.087, -8.971] |
| d2_attraction / fixed262144_target_competition | -4.206 [-4.655, -3.743] | -15.143 [-16.087, -14.245] | -9.316 [-10.072, -8.594] |
| d2_attraction / changed_source_targets | +1.042 [+0.749, +1.328] | +4.290 [+3.535, +5.007] | +4.251 [+3.489, +4.987] |
| d2_attraction / total_population_change | -3.164 [-3.639, -2.708] | -10.853 [-11.908, -9.896] | -5.065 [-6.087, -4.115] |
| d3_barycenter / fixed262144_target_competition | -4.102 [-4.557, -3.672] | -15.586 [-16.484, -14.674] | -12.109 [-12.923, -11.269] |
| d3_barycenter / changed_source_targets | +1.061 [+0.768, +1.354] | +4.440 [+3.730, +5.137] | +4.479 [+3.704, +5.241] |
| d3_barycenter / total_population_change | -3.040 [-3.529, -2.585] | -11.146 [-12.109, -10.156] | -7.630 [-8.698, -6.666] |
| d3_attraction / fixed262144_target_competition | -5.488 [-6.003, -4.993] | -15.156 [-16.048, -14.271] | -9.219 [-9.935, -8.522] |
| d3_attraction / changed_source_targets | +1.497 [+1.139, +1.862] | +5.293 [+4.518, +6.061] | +4.323 [+3.509, +5.124] |
| d3_attraction / total_population_change | -3.991 [-4.583, -3.477] | -9.863 [-10.873, -8.906] | -4.896 [-5.918, -3.893] |

[Identity, coverage and fixed-budget monotonicity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/density-contrasts.json).

[Parent/child, original sibling, height, movement distributions and paired dimensional effects](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/movement.json). Training-only alignment to the2Doverview leaves a rank-deficient plane; the out-of-plane orientation is a numerical gauge. These diagnostics do not establish continuous seams or comparable cross-chart distances.

Fresh-worker time to first point:3.168s. [All warm1/32/256/1024requests, component timings, raw observations and canonical-coordinate checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-detail-dimension-v1/performance.json). Three ordered shared-host observations are not latency-tail uncertainty; encoder,rendering,network and map-neighbor lookup are excluded.

## MONET

All16native3Dcharts completed in35.6s, with exact fuzzy-edge counts/weight sums matched to the2Dfits. [Fit and per-chart receipts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/local-fit.json). Equal epochs do not mean equal compute; initialization shape and optimization stream differ.

All1Mreference and5,120query2Dcontrol coordinates/owners match exactly.3Dplacement completed in222.2s including reconstruction of those controls. [Projection, optimizer and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/projection.json). This stage timing is separate from complete serving costs.

At one million references, adding a third local dimension after attraction is already present changes B15 by **+1.732 [+1.165, +2.279]pp**, B250 by +2.220 [+1.380, +3.060]pp and B2000 by +1.934 [+1.237, +2.689]pp. Absolute 3D-attraction B15 is **10.814%**; **38.867%** of queries recover no source target at that budget. The positive dimension contrast does not establish adequate fine detail.

Within 3D, attraction changes B15 by +0.664 [+0.267, +1.087]pp and B2000 by -0.143 [-0.632, +0.358]pp. The original useful-B15 margin is unresolved at its required magnitude; the B2000 non-harm guard is not established by its interval. A failed non-harm guard is not, by itself, evidence of a resolved harmful effect.

The dimension-by-arrival interaction is -3.184 [-4.199, -2.161]pp at B250 and -2.155 [-2.937, -1.393]pp at B2000: the benefits overlap at these budgets. Dimension changes native geometry, scale and the optimization realization, so this is not a proof of an irreducible dimensional limit.

### 262144

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [d2_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/262144-local_bary.json) | 14.967 | 56.947 | 69.479 | 35.059 | 73.411 |
| [d2_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/262144-local_attraction.json) | 17.422 | 60.762 | 69.082 | 28.223 | 73.411 |
| [d3_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/262144-local_bary.json) | 18.249 | 62.122 | 71.445 | 28.223 | 73.411 |
| [d3_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/262144-local_attraction.json) | 19.831 | 62.754 | 70.768 | 23.633 | 73.411 |

Linked profiles retain all six budgets, uncertainty, tails, unreachable targets, source excess, collision density and window/boundary cohorts.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| objective_2d | +2.454 [+1.855, +3.073] | +3.815 [+2.995, +4.622] | -0.397 [-0.742, -0.039] | B2000_guard: not passed, useful_B15: pass, zero_B15_guard: pass |
| objective_3d | +1.582 [+1.042, +2.109] | +0.632 [+0.039, +1.237] | -0.677 [-1.055, -0.319] | B2000_guard: not passed, useful_B15: pass, zero_B15_guard: pass |
| dimension_barycenter | +3.281 [+2.584, +3.978] | +5.176 [+4.167, +6.179] | +1.966 [+1.419, +2.572] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +2.409 [+1.719, +3.053] | +1.992 [+1.237, +2.799] | +1.686 [+1.100, +2.292] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_objective_interaction | -0.872 [-1.491, -0.286] | -3.184 [-4.056, -2.344] | -0.280 [-0.742, +0.176] | Explanatory interaction |
| combined_change | +4.863 [+4.063, +5.645] | +5.807 [+4.694, +6.836] | +1.289 [+0.709, +1.869] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full factorial and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/262144-factorial.json). Failed margins apply to the named comparison and population,not the whole family.

### 1000000

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [d2_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-local_bary.json) | 8.145 | 43.529 | 65.566 | 49.219 | 75.124 |
| [d2_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-local_attraction.json) | 9.082 | 49.245 | 67.578 | 44.043 | 75.124 |
| [d3_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/1000000-local_bary.json) | 10.150 | 48.932 | 69.655 | 40.820 | 75.124 |
| [d3_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/1000000-local_attraction.json) | 10.814 | 51.465 | 69.512 | 38.867 | 75.124 |

Linked profiles retain all six budgets, uncertainty, tails, unreachable targets, source excess, collision density and window/boundary cohorts.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| objective_2d | +0.938 [+0.508, +1.361] | +5.716 [+4.648, +6.751] | +2.012 [+1.354, +2.682] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| objective_3d | +0.664 [+0.267, +1.087] | +2.533 [+1.667, +3.379] | -0.143 [-0.632, +0.358] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| dimension_barycenter | +2.005 [+1.452, +2.546] | +5.404 [+4.290, +6.459] | +4.089 [+3.164, +5.033] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +1.732 [+1.165, +2.279] | +2.220 [+1.380, +3.060] | +1.934 [+1.237, +2.689] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_objective_interaction | -0.273 [-0.749, +0.222] | -3.184 [-4.199, -2.161] | -2.155 [-2.937, -1.393] | Explanatory interaction |
| combined_change | +2.669 [+2.070, +3.281] | +7.936 [+6.712, +9.186] | +3.945 [+3.079, +4.812] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full factorial and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/1000000-factorial.json). Failed margins apply to the named comparison and population,not the whole family.

### 1000000-fixed262144

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [d2_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-fixed262144-local_bary.json) | 4.642 | 38.464 | 63.047 | 59.668 | 73.411 |
| [d2_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-population-score-v2/1000000-fixed262144-local_attraction.json) | 5.326 | 43.529 | 65.195 | 54.785 | 73.411 |
| [d3_barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/1000000-fixed262144-local_bary.json) | 6.074 | 43.913 | 67.383 | 50.488 | 73.411 |
| [d3_attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/1000000-fixed262144-local_attraction.json) | 6.471 | 46.289 | 67.161 | 49.023 | 73.411 |

Linked profiles retain all six budgets, uncertainty, tails, unreachable targets, source excess, collision density and window/boundary cohorts.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |
|---|---|---|---|---|
| objective_2d | +0.684 [+0.397, +0.977] | +5.065 [+3.997, +6.074] | +2.148 [+1.491, +2.780] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| objective_3d | +0.397 [+0.072, +0.742] | +2.376 [+1.563, +3.203] | -0.221 [-0.703, +0.241] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| dimension_barycenter | +1.432 [+1.029, +1.823] | +5.449 [+4.414, +6.472] | +4.336 [+3.437, +5.228] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +1.146 [+0.742, +1.562] | +2.760 [+1.966, +3.581] | +1.966 [+1.243, +2.754] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_objective_interaction | -0.286 [-0.658, +0.111] | -2.689 [-3.653, -1.732] | -2.370 [-3.099, -1.667] | Explanatory interaction |
| combined_change | +1.829 [+1.406, +2.266] | +7.826 [+6.569, +9.063] | +4.115 [+3.223, +5.007] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Full factorial and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/1000000-fixed262144-factorial.json). Failed margins apply to the named comparison and population,not the whole family.

### Density and competition

| Cell / change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| d2_barycenter / fixed262144_target_competition | -10.326 [-11.198, -9.505] | -18.483 [-19.785, -17.259] | -6.432 [-7.161, -5.664] |
| d2_barycenter / changed_source_targets | +3.503 [+2.936, +4.043] | +5.065 [+4.277, +5.872] | +2.520 [+1.842, +3.177] |
| d2_barycenter / total_population_change | -6.823 [-7.591, -6.074] | -13.418 [-14.707, -12.220] | -3.913 [-4.785, -3.014] |
| d2_attraction / fixed262144_target_competition | -12.096 [-12.962, -11.243] | -17.233 [-18.484, -16.068] | -3.887 [-4.525, -3.314] |
| d2_attraction / changed_source_targets | +3.757 [+3.196, +4.297] | +5.716 [+4.870, +6.569] | +2.383 [+1.725, +3.067] |
| d2_attraction / total_population_change | -8.340 [-9.134, -7.513] | -11.517 [-12.774, -10.293] | -1.504 [-2.435, -0.612] |
| d3_barycenter / fixed262144_target_competition | -12.174 [-13.080, -11.276] | -18.210 [-19.518, -17.018] | -4.063 [-4.610, -3.503] |
| d3_barycenter / changed_source_targets | +4.076 [+3.450, +4.707] | +5.020 [+4.219, +5.859] | +2.272 [+1.602, +2.982] |
| d3_barycenter / total_population_change | -8.099 [-8.958, -7.298] | -13.190 [-14.486, -11.947] | -1.790 [-2.546, -0.996] |
| d3_attraction / fixed262144_target_competition | -13.359 [-14.258, -12.441] | -16.465 [-17.656, -15.312] | -3.607 [-4.134, -3.105] |
| d3_attraction / changed_source_targets | +4.342 [+3.704, +4.974] | +5.176 [+4.375, +6.016] | +2.350 [+1.647, +3.054] |
| d3_attraction / total_population_change | -9.017 [-9.831, -8.177] | -11.289 [-12.533, -10.071] | -1.257 [-2.070, -0.430] |

[Identity, coverage and fixed-budget monotonicity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/density-contrasts.json).

[Parent/child, original sibling, height, movement distributions and paired dimensional effects](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/movement.json). Training-only alignment to the2Doverview leaves a rank-deficient plane; the out-of-plane orientation is a numerical gauge. These diagnostics do not establish continuous seams or comparable cross-chart distances.

Fresh-worker time to first point:19.622s. [All warm1/32/256/1024requests, component timings, raw observations and canonical-coordinate checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-detail-dimension-v1/performance.json). Three ordered shared-host observations are not latency-tail uncertainty; encoder,rendering,network and map-neighbor lookup are excluded.

Validity, mechanism, utility and promotion remain separate. Native dimension changes geometry,scale and optimization realization; it does not isolate an abstract dimensional limit. Attraction has a fixed32-step budget,not a convergence claim. No promotion or new confirmation is assessed.
