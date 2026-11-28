# Do 3D detail and better new-point placement combine?

[Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-anchor-dimension-v1.json) · [Question, controls and stopping rules](anchor-dimension-plan.md) · [Resources](resource-accounting.md)

This comparison reuses three completed cells:2D barycentric charts,2D attraction-only placement, and3D barycentric charts. The only new cell places arrivals independently into the existing3D charts with the same attraction-only objective. Both datasets retain the same65,536-point support,16source windows, exact source15 anchors/weights, and2D overview. No chart is refitted.

Dimension and point-placement main effects are reported alongside their paired interaction and the combined change. Dimension also changes inherited chart scale and optimization history; the same bounded32-iteration solver need not be equally close to convergence. Loss, gradient, stop and movement profiles constrain the interpretation. This placement experiment does not solve inter-chart seams.

Quality uses the same4,096 exposed development queries. The65,536/262,144 reference populations and fixed65,536-target contrast distinguish competition from changing source targets. All intervals condition on these fitted maps and queries; no fit/draw replication, full-corpus generality or confirmation is claimed.

New full-stage bounds are 16.072 CPU-core hours and 0.344 GPU-stage hours, plus0.045GiB retained storage. The complete enrolled bounds at admission are 139.507/232 CPU-core hours before closeout reserve and 16.633/24 GPU-stage hours. Combined serial storage forecast: 5.989/6GiB. These are bounds, not spending targets.

Numerical qualification: **passed**. Original2D fixture coordinates and optimizer statistics agree bitwise. The independent2D/3D finite-difference gradient maximum absolute error is 2.05e-10. Three-dimensional descent, fixed training coordinates, order/singleton/mixed/duplicate/reload checks pass; the existing exact3D rank qualification is reused. [Receipt](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-anchor-dimension-qualification-v1.json).

## openalex

| References / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| 65536 / objective_2d | +4.281 [+3.993, +4.580] | +4.757 [+4.422, +5.085] | -1.675 [-1.852, -1.493] | -19.897 [-21.436, -18.286] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / objective_3d | +3.610 [+3.324, +3.892] | +1.483 [+1.203, +1.773] | -1.315 [-1.462, -1.165] | -12.817 [-14.258, -11.376] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / dimension_barycenter | +2.876 [+2.642, +3.114] | +5.646 [+5.216, +6.038] | +1.444 [+1.221, +1.657] | -15.332 [-16.846, -13.770] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / dimension_attraction | +2.205 [+1.976, +2.440] | +2.371 [+2.034, +2.689] | +1.803 [+1.502, +2.082] | -8.252 [-9.644, -6.836] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / dimension_objective_interaction | -0.671 [-0.962, -0.379] | -3.275 [-3.634, -2.905] | +0.360 [+0.155, +0.571] | +7.080 [+5.249, +9.131] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / combined_change | +6.486 [+6.146, +6.816] | +7.129 [+6.688, +7.534] | +0.129 [-0.129, +0.378] | -28.149 [-29.761, -26.489] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/65536-factorial.json) |
| 262144 / objective_2d | +2.699 [+2.471, +2.938] | +8.908 [+8.454, +9.351] | +1.860 [+1.558, +2.173] | -17.065 [-18.531, -15.599] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / objective_3d | +2.843 [+2.596, +3.104] | +4.816 [+4.430, +5.195] | -0.562 [-0.798, -0.316] | -13.940 [-15.454, -12.378] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / dimension_barycenter | +1.948 [+1.756, +2.135] | +6.808 [+6.391, +7.222] | +5.037 [+4.616, +5.430] | -13.940 [-15.381, -12.451] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / dimension_attraction | +2.093 [+1.873, +2.319] | +2.716 [+2.383, +3.055] | +2.616 [+2.238, +2.970] | -10.815 [-12.305, -9.448] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / dimension_objective_interaction | +0.145 [-0.109, +0.400] | -4.092 [-4.510, -3.649] | -2.422 [-2.767, -2.072] | +3.125 [+1.196, +5.005] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / combined_change | +4.792 [+4.504, +5.070] | +11.624 [+11.113, +12.122] | +4.476 [+4.028, +4.885] | -27.881 [-29.420, -26.270] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-factorial.json) |
| 262144-fixed65536 / objective_2d | +1.416 [+1.261, +1.580] | +7.183 [+6.799, +7.572] | +2.038 [+1.755, +2.326] | -12.866 [-14.405, -11.401] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / objective_3d | +1.466 [+1.284, +1.634] | +4.388 [+4.069, +4.704] | -0.229 [-0.470, +0.016] | -10.278 [-11.890, -8.716] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / dimension_barycenter | +1.077 [+0.938, +1.213] | +5.184 [+4.814, +5.545] | +4.852 [+4.458, +5.241] | -10.913 [-12.207, -9.473] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / dimension_attraction | +1.128 [+0.968, +1.286] | +2.389 [+2.106, +2.679] | +2.585 [+2.233, +2.930] | -8.325 [-9.741, -6.885] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / dimension_objective_interaction | +0.050 [-0.138, +0.233] | -2.795 [-3.177, -2.414] | -2.267 [-2.591, -1.930] | +2.588 [+0.684, +4.468] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / combined_change | +2.544 [+2.349, +2.741] | +9.572 [+9.129, +10.000] | +4.622 [+4.198, +5.033] | -21.191 [-22.729, -19.531] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |

At262,144 clean references,3D attraction recovery is B15 7.467%, B250 30.477%, B2000 45.317%; zero-B15 fraction 49.902%. [Absolute uncertainty, all six budgets, source cohorts, inverse-budget tails, coverage and collisions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/262144-attraction.json).

The owner window contains only 55.858% of source15 mass on average [95% conditional family interval 54.910,56.761]. Recovering half of the full source15 target mass is structurally unreachable for 43.164% of queries under this window restriction. Among the remaining queries, the median required candidate budget is 448.0, with a descriptive95th percentile of 9,663.3. Those reached-only quantiles exclude the unreachable queries. Mean top15 cosine-distance excess over the source15 cutoff is 0.1488; the linked profile retains its tail distribution.

The development-query optimizer stops are {'0': 2872, '1': 650, '2': 574} ({'0': 'iteration_bound', '1': 'gradient_tolerance', '2': 'no_accepted_descent'}). Median/p95 final gradient norm is 1.16802e-06/0.0441317; median/p95 accepted steps is 32.0/32.0. Chart-normalized version movement and full loss/gradient distributions are [retained here](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/movement.json). Hitting32 steps is an iteration-bound stop, not convergence.

[Fixed-target competition and target-change profiles, including monotonicity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/density-contrasts.json).

Fresh-worker first attraction point: 19.865s from module entry. Resident source support: 192.0MiB; retained2D overview plus3D chart coordinates: 1.250MiB. [Complete request components and raw observations](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-dimension-source-v1/performance.json).

| Rule / request size | Median complete warm request, ms | Observed min–max, ms |
|---|---|---|
| barycenter / 1 | 140.687 | 130.803–149.394 |
| barycenter / 32 | 208.628 | 177.112–248.352 |
| barycenter / 256 | 256.573 | 144.729–306.924 |
| barycenter / 1024 | 278.426 | 189.462–397.159 |
| attraction / 1 | 126.226 | 107.801–133.329 |
| attraction / 32 | 248.277 | 170.730–265.738 |
| attraction / 256 | 179.408 | 164.810–268.495 |
| attraction / 1024 | 300.210 | 239.293–304.561 |

These observations include existing-embedding source/PCA, exact support lookup, retained2D overview, routing and local3D placement. Encoder, map-neighbor ranking, network and rendering are excluded. Shared-host/order effects and three observations do not establish causal speedup or latency-tail guarantees.

## monet

| References / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| 65536 / objective_2d | +5.008 [+4.665, +5.376] | +2.497 [+2.179, +2.795] | -0.835 [-0.977, -0.701] | -15.601 [-16.822, -14.306] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / objective_3d | +3.026 [+2.728, +3.330] | +0.378 [+0.153, +0.619] | -0.693 [-0.807, -0.586] | -8.716 [-9.863, -7.617] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / dimension_barycenter | +3.626 [+3.301, +3.953] | +3.644 [+3.208, +4.079] | +0.583 [+0.386, +0.783] | -10.107 [-11.353, -8.838] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / dimension_attraction | +1.644 [+1.393, +1.917] | +1.525 [+1.217, +1.833] | +0.724 [+0.475, +0.972] | -3.223 [-4.175, -2.270] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / dimension_objective_interaction | -1.982 [-2.334, -1.624] | -2.119 [-2.451, -1.780] | +0.142 [-0.011, +0.291] | +6.885 [+5.444, +8.350] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/65536-factorial.json) |
| 65536 / combined_change | +6.652 [+6.273, +7.044] | +4.022 [+3.600, +4.447] | -0.111 [-0.322, +0.109] | -18.823 [-20.118, -17.456] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/65536-factorial.json) |
| 262144 / objective_2d | +3.711 [+3.397, +4.028] | +6.108 [+5.671, +6.548] | +0.086 [-0.156, +0.335] | -15.674 [-17.188, -14.257] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / objective_3d | +2.752 [+2.458, +3.055] | +2.386 [+2.041, +2.731] | -0.477 [-0.669, -0.277] | -9.717 [-11.060, -8.374] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / dimension_barycenter | +3.024 [+2.736, +3.298] | +5.356 [+4.868, +5.827] | +2.069 [+1.711, +2.430] | -12.207 [-13.526, -10.815] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / dimension_attraction | +2.065 [+1.792, +2.345] | +1.634 [+1.318, +1.960] | +1.506 [+1.164, +1.841] | -6.250 [-7.495, -4.956] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / dimension_objective_interaction | -0.959 [-1.265, -0.645] | -3.722 [-4.163, -3.299] | -0.563 [-0.853, -0.278] | +5.957 [+4.321, +7.642] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-factorial.json) |
| 262144 / combined_change | +5.776 [+5.423, +6.144] | +7.743 [+7.225, +8.275] | +1.592 [+1.232, +1.956] | -21.924 [-23.560, -20.312] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-factorial.json) |
| 262144-fixed65536 / objective_2d | +2.163 [+1.953, +2.376] | +5.448 [+5.075, +5.837] | +0.511 [+0.273, +0.755] | -14.331 [-15.747, -12.939] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / objective_3d | +1.598 [+1.398, +1.799] | +2.498 [+2.178, +2.806] | -0.321 [-0.509, -0.122] | -10.156 [-11.523, -8.813] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / dimension_barycenter | +1.506 [+1.310, +1.703] | +4.422 [+3.994, +4.842] | +2.332 [+1.958, +2.721] | -9.399 [-10.815, -8.057] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / dimension_attraction | +0.941 [+0.750, +1.131] | +1.473 [+1.182, +1.768] | +1.501 [+1.182, +1.839] | -5.225 [-6.567, -3.882] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / dimension_objective_interaction | -0.565 [-0.786, -0.335] | -2.949 [-3.337, -2.562] | -0.832 [-1.123, -0.549] | +4.175 [+2.417, +5.933] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |
| 262144-fixed65536 / combined_change | +3.104 [+2.865, +3.343] | +6.921 [+6.468, +7.360] | +2.012 [+1.645, +2.389] | -19.556 [-21.046, -17.944] | [All features and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-fixed65536-factorial.json) |

At262,144 clean references,3D attraction recovery is B15 15.195%, B250 42.869%, B2000 49.976%; zero-B15 fraction 29.663%. [Absolute uncertainty, all six budgets, source cohorts, inverse-budget tails, coverage and collisions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/262144-attraction.json).

The owner window contains only 54.321% of source15 mass on average [95% conditional family interval 53.275,55.404]. Recovering half of the full source15 target mass is structurally unreachable for 47.778% of queries under this window restriction. Among the remaining queries, the median required candidate budget is 69.0, with a descriptive95th percentile of 4,715.0. Those reached-only quantiles exclude the unreachable queries. Mean top15 cosine-distance excess over the source15 cutoff is 0.1889; the linked profile retains its tail distribution.

The development-query optimizer stops are {'0': 1732, '1': 1409, '2': 955} ({'0': 'iteration_bound', '1': 'gradient_tolerance', '2': 'no_accepted_descent'}). Median/p95 final gradient norm is 4.49436e-07/0.0574741; median/p95 accepted steps is 27.0/32.0. Chart-normalized version movement and full loss/gradient distributions are [retained here](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/movement.json). Hitting32 steps is an iteration-bound stop, not convergence.

[Fixed-target competition and target-change profiles, including monotonicity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/density-contrasts.json).

Fresh-worker first attraction point: 24.153s from module entry. Resident source support: 192.0MiB; retained2D overview plus3D chart coordinates: 1.250MiB. [Complete request components and raw observations](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-dimension-source-v1/performance.json).

| Rule / request size | Median complete warm request, ms | Observed min–max, ms |
|---|---|---|
| barycenter / 1 | 277.732 | 191.914–292.149 |
| barycenter / 32 | 399.512 | 307.436–413.508 |
| barycenter / 256 | 394.655 | 242.132–457.991 |
| barycenter / 1024 | 445.475 | 377.885–686.904 |
| attraction / 1 | 231.686 | 166.746–255.822 |
| attraction / 32 | 342.784 | 320.464–474.963 |
| attraction / 256 | 413.306 | 268.516–427.645 |
| attraction / 1024 | 419.068 | 400.216–449.085 |

These observations include existing-embedding source/PCA, exact support lookup, retained2D overview, routing and local3D placement. Encoder, map-neighbor ranking, network and rendering are excluded. Shared-host/order effects and three observations do not establish causal speedup or latency-tail guarantees.

## What changed in our understanding

The two interventions still help together, but their gains are not uniformly additive. At262,144 references,3D attraction improves B15 over3D barycenters by2.843pp [2.596,3.104] in OpenAlex and2.752pp [2.458,3.055] in MONET. After attraction is already used,3D still improves B15 over2D by2.093pp [1.873,2.319] and2.065pp [1.792,2.345], respectively. Thus improved2D placement does not remove the useful dimensional effect in these source windows.

The B15 interaction is unresolved in OpenAlex (+0.145pp [−0.109,+0.400]) and negative in MONET (−0.959pp [−1.265,−0.645]). B250 interactions are negative in both. Attraction also reduces B2000 recovery within3D by0.562pp [0.316,0.798] in OpenAlex and0.477pp [0.277,0.669] in MONET, despite its tighter-budget gains. Within3D, attraction fails the original B2000 non-harm margin in both datasets, despite its tight-budget gains. The combined3D/attraction system still improves all three budgets over2D barycenters at this population. The fixed-target comparisons preserve the broad pattern; the65,536-reference setting has different broad-budget tradeoffs.

This supports a useful combination with overlapping benefits and a resolution tradeoff. It does not identify convergence, a universal best insertion objective or a seamless atlas. Many queries reach the32-step bound, while a substantial subset has tiny final gradients. A bounded longer-solve diagnostic would distinguish remaining optimization error from the chosen objective; new frame or overlap controls are needed for seams. Complete insertion timing remains a separate measurement, reported above as it becomes available.

The recovery improvement also reduces zero-B15 failures: attraction within3D lowers their rate by13.940pp [12.378,15.454] in OpenAlex and9.717pp [8.374,11.060] in MONET. Mean source-distance excess falls by0.0332 [0.0316,0.0348] and0.0629 [0.0594,0.0666] cosine-distance units. These are useful improvements alongside the B2000 loss.

Coverage is a separate limit that neither dimension nor the arrival objective changes here. The source windows contain only55.858%/54.321% of source15 mass on average in OpenAlex/MONET. Half-source recovery is impossible for43.164%/47.778% of queries under these fixed memberships, regardless of longer point optimization. The separately tested overview windows raise mean coverage to61.551%/73.885%, but still exclude source neighbors. The separately registered [adjacent-window diagnostic](overlap-coverage.md) tests how much of that exclusion is locally recoverable before admitting expensive new layouts. It measures a coverage ceiling; achieved ranking and seamless placement remain separate questions.

Validity, mechanism, utility and promotion remain separate. The original exploratory effect/harm margins are unchanged; the interaction has no promotion gate. Missing or cost-limited comparisons remain unresolved. Within a frozen version, later arrivals leave previous coordinates unchanged. Switching the placement rule is a version change. Raw local frames do not define one unrestricted global distance.
