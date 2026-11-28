# Can a new point use fixed chart anchors more effectively?

[Frozen experiment](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-anchor-objective-v1.json) · [Window/geometry controls](overview-charts.md) · [Seam tradeoff](seam-taper.md) · [Support/index scaling](native-support.md) · [Resources](resource-accounting.md)

Weighted averaging is one way to place an unseen point in a frozen local chart. This study tests a bounded coordinate objective while holding the existing 2D chart, source-neighbor identities, affinity weights and window membership fixed. It runs in both datasets and under both the source-space and learned-overview partitions.

| Rule | Fixed positive anchors | Negative anchors | Geometry |
|---|---|---|---|
| Inherited barycenter | Original source15 and exponential weights | None | Existing chart |
| Attraction | Same15 and weights | None in objective | Same chart |
| Attraction + repulsion | Same15 and weights | Fixed128 training nonneighbors | Same chart |

The last contrast isolates the added repulsion term under this specific objective. This is an explicit proxy objective, not native UMAP transform. Its negative roster is fixed from training IDs and excludes the positive anchors. Each query is optimized independently for at most 32 iterations; no other arrival participates and no existing chart point moves. A new placement rule can still move arrivals relative to the old rule.

The study reuses the original barycentric quality profiles. The numerical qualification checks analytic gradients against an independent finite-difference objective, descent, negative exclusions and order/membership invariance. These fixtures are implementation checks, not seed or dataset replication.

Registered bounds: 49.878 CPU-core hours, 0.689 GPU-stage hours and 0.15 GiB. Cost-gate failures remain unresolved. No optimizer or negative-roster sweep is admitted.

Qualification: **passed**.

At262,144 clean unseen references, attraction-only placement improves B15 and B250 in both datasets under both partitions. This locates a useful part of the insertion loss in the coordinate rule even with the existing anchors and charts held fixed. The added repulsion term does not supply most of the improvement: its B15 effect is unresolved in three settings and small in OpenAlex overview windows, while B250 falls in all four.

The broad profile remains mixed. OpenAlex improves B2000; MONET source windows have an unresolved broad effect, and MONET overview windows lose a small amount. This is evidence for independent fixed-anchor optimization, with a simpler attraction rule worth further study. It is not proof of convergence, full-corpus reliability, seam continuity or a need for this particular repulsion recipe.

## openalex / source windows

| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| 65536 / attraction_vs_barycenter | +4.281 [+3.993, +4.580] | +4.757 [+4.422, +5.085] | -1.675 [-1.852, -1.493] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/65536-contrasts.json) |
| 65536 / repulsion_vs_barycenter | +3.885 [+3.595, +4.165] | +4.185 [+3.836, +4.512] | -1.395 [-1.559, -1.227] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/65536-contrasts.json) |
| 65536 / repulsion_added | -0.396 [-0.607, -0.194] | -0.573 [-0.794, -0.356] | +0.280 [+0.159, +0.402] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/65536-contrasts.json) |
| 262144 / attraction_vs_barycenter | +2.699 [+2.471, +2.938] | +8.908 [+8.454, +9.351] | +1.860 [+1.558, +2.173] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-contrasts.json) |
| 262144 / repulsion_vs_barycenter | +2.677 [+2.443, +2.910] | +7.502 [+7.043, +7.943] | +1.405 [+1.094, +1.711] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-contrasts.json) |
| 262144 / repulsion_added | -0.021 [-0.192, +0.145] | -1.406 [-1.698, -1.128] | -0.456 [-0.674, -0.238] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-contrasts.json) |
| 262144-fixed65536 / attraction_vs_barycenter | +1.416 [+1.261, +1.580] | +7.183 [+6.799, +7.572] | +2.038 [+1.755, +2.326] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / repulsion_vs_barycenter | +1.405 [+1.247, +1.571] | +6.064 [+5.682, +6.437] | +1.784 [+1.492, +2.070] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / repulsion_added | -0.011 [-0.135, +0.120] | -1.118 [-1.361, -0.887] | -0.254 [-0.466, -0.049] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-fixed65536-contrasts.json) |

| Population / rule | B15 recovery | B250 | B2000 | Zero B15 | Evidence |
|---|---|---|---|---|---|
| 65536 / attraction | 9.762% | 33.040% | 47.503% | 42.603% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/65536-attraction.json) |
| 65536 / repulsion | 9.367% | 32.467% | 47.783% | 44.116% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/65536-repulsion.json) |
| 262144 / attraction | 5.374% | 27.760% | 42.702% | 60.718% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-attraction.json) |
| 262144 / repulsion | 5.353% | 26.354% | 42.246% | 60.620% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-repulsion.json) |
| 262144-fixed65536 / attraction | 3.123% | 21.919% | 37.786% | 69.702% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-fixed65536-attraction.json) |
| 262144-fixed65536 / repulsion | 3.112% | 20.801% | 37.533% | 69.702% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/262144-fixed65536-repulsion.json) |

| Rule | Median version movement / chart RMS | Iteration bound | Gradient tolerance | No accepted descent |
|---|---|---|---|---|
| attraction | 0.1409 | 2802 | 671 | 623 |
| repulsion | 0.1663 | 3171 | 36 | 889 |

[Optimizer loss, gradient, backtracking and movement distributions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/movement.json). Reaching the iteration bound does not establish convergence. Objective descent is not a guarantee of neighbor recovery.


Fresh-worker first repulsive arrival: 3.225s, including evidence/setup checks and source/support initialization. OS page cache is uncontrolled.

| Placement rule / arrivals | Median full warm request, ms | Range, ms |
|---|---|---|
| barycenter / 1 | 102.77 | 90.68–105.85 |
| barycenter / 1024 | 185.96 | 170.73–201.57 |
| attraction / 1 | 85.48 | 71.73–88.60 |
| attraction / 1024 | 353.62 | 194.29–391.12 |
| repulsion / 1 | 82.03 | 78.11–87.54 |
| repulsion / 1024 | 259.44 | 237.06–279.11 |

[Raw timings, component costs and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/performance.json). Every warm request includes existing-embedding fetch/PCA, exact source lookup, overview/window routing and the named coordinate rule. Encoder computation, map-neighbor ranking, transport and rendering are excluded. Three shared-host observations do not estimate p95 latency.

The methods were measured in a fixed order on shared hardware. These observations characterize complete requests; differences between methods are not controlled causal speedups. Use the component timings and raw ranges before attributing a difference to the optimizer.

[Placement artifacts and complete optimizer summaries](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/projection.json).

[Fixed-target competition and target changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-source-v1/density-contrasts.json).

## openalex / overview windows

| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| 65536 / attraction_vs_barycenter | +3.794 [+3.498, +4.072] | +4.193 [+3.840, +4.530] | -0.980 [-1.164, -0.804] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/65536-contrasts.json) |
| 65536 / repulsion_vs_barycenter | +3.569 [+3.291, +3.862] | +3.407 [+3.083, +3.743] | -0.744 [-0.910, -0.570] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/65536-contrasts.json) |
| 65536 / repulsion_added | -0.225 [-0.438, -0.023] | -0.786 [-1.016, -0.560] | +0.236 [+0.101, +0.378] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/65536-contrasts.json) |
| 262144 / attraction_vs_barycenter | +2.209 [+1.974, +2.458] | +7.731 [+7.264, +8.164] | +1.680 [+1.380, +1.960] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-contrasts.json) |
| 262144 / repulsion_vs_barycenter | +2.441 [+2.189, +2.684] | +6.576 [+6.126, +7.026] | +1.343 [+1.055, +1.619] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-contrasts.json) |
| 262144 / repulsion_added | +0.233 [+0.049, +0.412] | -1.156 [-1.449, -0.825] | -0.337 [-0.545, -0.111] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-contrasts.json) |
| 262144-fixed65536 / attraction_vs_barycenter | +1.079 [+0.920, +1.243] | +6.123 [+5.736, +6.512] | +1.938 [+1.639, +2.209] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / repulsion_vs_barycenter | +1.248 [+1.074, +1.419] | +5.184 [+4.788, +5.576] | +1.576 [+1.309, +1.852] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / repulsion_added | +0.169 [+0.031, +0.312] | -0.939 [-1.214, -0.670] | -0.363 [-0.557, -0.163] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-fixed65536-contrasts.json) |

| Population / rule | B15 recovery | B250 | B2000 | Zero B15 | Evidence |
|---|---|---|---|---|---|
| 65536 / attraction | 11.081% | 38.335% | 52.290% | 41.357% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/65536-attraction.json) |
| 65536 / repulsion | 10.856% | 37.549% | 52.526% | 42.065% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/65536-repulsion.json) |
| 262144 / attraction | 5.887% | 31.938% | 48.597% | 58.887% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-attraction.json) |
| 262144 / repulsion | 6.120% | 30.783% | 48.260% | 58.008% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-repulsion.json) |
| 262144-fixed65536 / attraction | 3.293% | 25.103% | 43.340% | 68.750% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-fixed65536-attraction.json) |
| 262144-fixed65536 / repulsion | 3.462% | 24.163% | 42.977% | 67.310% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/262144-fixed65536-repulsion.json) |

| Rule | Median version movement / chart RMS | Iteration bound | Gradient tolerance | No accepted descent |
|---|---|---|---|---|
| attraction | 0.1097 | 2586 | 799 | 711 |
| repulsion | 0.1297 | 3116 | 45 | 935 |

[Optimizer loss, gradient, backtracking and movement distributions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/movement.json). Reaching the iteration bound does not establish convergence. Objective descent is not a guarantee of neighbor recovery.


Fresh-worker first repulsive arrival: 5.067s, including evidence/setup checks and source/support initialization. OS page cache is uncontrolled.

| Placement rule / arrivals | Median full warm request, ms | Range, ms |
|---|---|---|
| barycenter / 1 | 74.18 | 72.27–86.02 |
| barycenter / 1024 | 173.34 | 172.09–196.06 |
| attraction / 1 | 77.69 | 76.70–78.42 |
| attraction / 1024 | 193.44 | 176.65–214.08 |
| repulsion / 1 | 82.01 | 78.42–82.16 |
| repulsion / 1024 | 226.46 | 212.17–236.58 |

[Raw timings, component costs and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/performance.json). Every warm request includes existing-embedding fetch/PCA, exact source lookup, overview/window routing and the named coordinate rule. Encoder computation, map-neighbor ranking, transport and rendering are excluded. Three shared-host observations do not estimate p95 latency.

The methods were measured in a fixed order on shared hardware. These observations characterize complete requests; differences between methods are not controlled causal speedups. Use the component timings and raw ranges before attributing a difference to the optimizer.

[Placement artifacts and complete optimizer summaries](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/projection.json).

[Fixed-target competition and target changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/anchor-objective-overview-v1/density-contrasts.json).

## monet / source windows

| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| 65536 / attraction_vs_barycenter | +5.008 [+4.665, +5.376] | +2.497 [+2.179, +2.795] | -0.835 [-0.977, -0.701] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/65536-contrasts.json) |
| 65536 / repulsion_vs_barycenter | +4.704 [+4.337, +5.067] | +2.438 [+2.134, +2.729] | -0.736 [-0.858, -0.618] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/65536-contrasts.json) |
| 65536 / repulsion_added | -0.304 [-0.521, -0.072] | -0.059 [-0.215, +0.107] | +0.099 [+0.011, +0.184] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/65536-contrasts.json) |
| 262144 / attraction_vs_barycenter | +3.711 [+3.397, +4.028] | +6.108 [+5.671, +6.548] | +0.086 [-0.156, +0.335] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-contrasts.json) |
| 262144 / repulsion_vs_barycenter | +3.758 [+3.441, +4.085] | +5.389 [+4.925, +5.840] | +0.099 [-0.138, +0.342] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-contrasts.json) |
| 262144 / repulsion_added | +0.047 [-0.156, +0.256] | -0.719 [-0.967, -0.479] | +0.013 [-0.124, +0.151] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-contrasts.json) |
| 262144-fixed65536 / attraction_vs_barycenter | +2.163 [+1.953, +2.376] | +5.448 [+5.075, +5.837] | +0.511 [+0.273, +0.755] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / repulsion_vs_barycenter | +2.065 [+1.841, +2.274] | +4.840 [+4.466, +5.244] | +0.563 [+0.342, +0.804] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / repulsion_added | -0.098 [-0.254, +0.057] | -0.607 [-0.828, -0.387] | +0.052 [-0.088, +0.192] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-fixed65536-contrasts.json) |

| Population / rule | B15 recovery | B250 | B2000 | Zero B15 | Evidence |
|---|---|---|---|---|---|
| 65536 / attraction | 20.519% | 41.486% | 47.430% | 24.658% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/65536-attraction.json) |
| 65536 / repulsion | 20.215% | 41.427% | 47.529% | 25.854% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/65536-repulsion.json) |
| 262144 / attraction | 13.130% | 41.235% | 48.470% | 35.913% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-attraction.json) |
| 262144 / repulsion | 13.177% | 40.516% | 48.483% | 36.060% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-repulsion.json) |
| 262144-fixed65536 / attraction | 7.668% | 34.769% | 43.402% | 44.507% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-fixed65536-attraction.json) |
| 262144-fixed65536 / repulsion | 7.570% | 34.162% | 43.454% | 44.849% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/262144-fixed65536-repulsion.json) |

| Rule | Median version movement / chart RMS | Iteration bound | Gradient tolerance | No accepted descent |
|---|---|---|---|---|
| attraction | 0.0703 | 1713 | 1533 | 850 |
| repulsion | 0.0761 | 2273 | 149 | 1674 |

[Optimizer loss, gradient, backtracking and movement distributions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/movement.json). Reaching the iteration bound does not establish convergence. Objective descent is not a guarantee of neighbor recovery.


Fresh-worker first repulsive arrival: 7.169s, including evidence/setup checks and source/support initialization. OS page cache is uncontrolled.

| Placement rule / arrivals | Median full warm request, ms | Range, ms |
|---|---|---|
| barycenter / 1 | 303.45 | 218.47–323.19 |
| barycenter / 1024 | 317.28 | 285.28–323.06 |
| attraction / 1 | 169.92 | 169.34–183.92 |
| attraction / 1024 | 301.58 | 300.23–302.87 |
| repulsion / 1 | 170.20 | 168.15–184.47 |
| repulsion / 1024 | 386.00 | 364.53–404.07 |

[Raw timings, component costs and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/performance.json). Every warm request includes existing-embedding fetch/PCA, exact source lookup, overview/window routing and the named coordinate rule. Encoder computation, map-neighbor ranking, transport and rendering are excluded. Three shared-host observations do not estimate p95 latency.

The methods were measured in a fixed order on shared hardware. These observations characterize complete requests; differences between methods are not controlled causal speedups. Use the component timings and raw ranges before attributing a difference to the optimizer.

[Placement artifacts and complete optimizer summaries](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/projection.json).

[Fixed-target competition and target changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-source-v1/density-contrasts.json).

## monet / overview windows

| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| 65536 / attraction_vs_barycenter | +3.361 [+3.009, +3.703] | +1.069 [+0.804, +1.325] | -0.633 [-0.749, -0.524] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/65536-contrasts.json) |
| 65536 / repulsion_vs_barycenter | +3.299 [+2.886, +3.701] | +1.051 [+0.789, +1.309] | -0.542 [-0.649, -0.439] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/65536-contrasts.json) |
| 65536 / repulsion_added | -0.062 [-0.337, +0.190] | -0.018 [-0.150, +0.117] | +0.091 [+0.047, +0.140] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/65536-contrasts.json) |
| 262144 / attraction_vs_barycenter | +2.256 [+1.953, +2.547] | +4.272 [+3.823, +4.699] | -0.376 [-0.599, -0.155] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-contrasts.json) |
| 262144 / repulsion_vs_barycenter | +2.271 [+1.908, +2.604] | +3.883 [+3.447, +4.338] | -0.262 [-0.475, -0.057] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-contrasts.json) |
| 262144 / repulsion_added | +0.015 [-0.251, +0.259] | -0.389 [-0.635, -0.145] | +0.114 [-0.005, +0.233] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-contrasts.json) |
| 262144-fixed65536 / attraction_vs_barycenter | +1.004 [+0.810, +1.187] | +3.890 [+3.491, +4.276] | -0.073 [-0.283, +0.132] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / repulsion_vs_barycenter | +1.084 [+0.859, +1.307] | +3.717 [+3.280, +4.128] | -0.033 [-0.236, +0.168] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / repulsion_added | +0.080 [-0.093, +0.259] | -0.173 [-0.422, +0.065] | +0.041 [-0.065, +0.148] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-fixed65536-contrasts.json) |

| Population / rule | B15 recovery | B250 | B2000 | Zero B15 | Evidence |
|---|---|---|---|---|---|
| 65536 / attraction | 29.473% | 61.509% | 67.072% | 19.800% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/65536-attraction.json) |
| 65536 / repulsion | 29.411% | 61.491% | 67.163% | 19.775% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/65536-repulsion.json) |
| 262144 / attraction | 17.424% | 60.420% | 68.957% | 29.639% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-attraction.json) |
| 262144 / repulsion | 17.438% | 60.031% | 69.071% | 29.248% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-repulsion.json) |
| 262144-fixed65536 / attraction | 9.253% | 52.847% | 63.628% | 38.306% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-fixed65536-attraction.json) |
| 262144-fixed65536 / repulsion | 9.333% | 52.674% | 63.669% | 38.013% | [All budgets, tails, cohorts and density](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/262144-fixed65536-repulsion.json) |

| Rule | Median version movement / chart RMS | Iteration bound | Gradient tolerance | No accepted descent |
|---|---|---|---|---|
| attraction | 0.0097 | 1584 | 1634 | 878 |
| repulsion | 0.0404 | 2576 | 122 | 1398 |

[Optimizer loss, gradient, backtracking and movement distributions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/movement.json). Reaching the iteration bound does not establish convergence. Objective descent is not a guarantee of neighbor recovery.


Fresh-worker first repulsive arrival: 19.684s, including evidence/setup checks and source/support initialization. OS page cache is uncontrolled.

| Placement rule / arrivals | Median full warm request, ms | Range, ms |
|---|---|---|
| barycenter / 1 | 248.70 | 219.08–255.43 |
| barycenter / 1024 | 288.58 | 274.41–520.50 |
| attraction / 1 | 174.34 | 171.50–176.24 |
| attraction / 1024 | 473.97 | 301.37–606.16 |
| repulsion / 1 | 180.36 | 175.14–200.87 |
| repulsion / 1024 | 346.67 | 340.88–362.68 |

[Raw timings, component costs and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/performance.json). Every warm request includes existing-embedding fetch/PCA, exact source lookup, overview/window routing and the named coordinate rule. Encoder computation, map-neighbor ranking, transport and rendering are excluded. Three shared-host observations do not estimate p95 latency.

The methods were measured in a fixed order on shared hardware. These observations characterize complete requests; differences between methods are not controlled causal speedups. Use the component timings and raw ranges before attributing a difference to the optimizer.

[Placement artifacts and complete optimizer summaries](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/projection.json).

[Fixed-target competition and target changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/anchor-objective-overview-v1/density-contrasts.json).

## Interpretation boundaries

**Validity:** Exact identities and qualified ranks; fixed old geometry and independently placed arrivals. **Mechanism:** Within each partition, the coordinate objective and its added repulsion are the tested factors. Across partitions, graph, geometry and membership already differ; cross-partition outcomes are not a pure optimizer control.

**Utility:** Full source-neighbor recovery, tails, coverage and density remain necessary alongside objective loss and serving time. Changes to the original barycenter are version changes, while arrival-order independence is tested within each fixed rule. **Promotion:** Not assessed. A failed cost gate or bounded optimizer failure does not reject pointwise optimization as a family.
