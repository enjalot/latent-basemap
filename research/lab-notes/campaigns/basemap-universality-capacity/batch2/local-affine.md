# Fixed source-local affine insertion

[Design](local-affine-plan.md) · [Frozen v2 registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-local-affine-v2.json) · [Native support controls](local-support.md) · [Synthesis](window-synthesis.md)

H31 tests an arrival function on the existing native 3D charts. It reconstructs the input from its 15 source anchors using regularized affine weights, then applies those weights to their fixed chart coordinates. The two controls are exact positive barycentric interpolation and the existing attraction method. Geometry, support, overview, routing, source targets and candidate visibility stay fixed.

The ridge is fixed at 0.001 times the local Gram trace; negative weights are allowed and measured. No new fit, graph, dataset or learned scale sharing is introduced. All comparisons use the same exposed families and inherited source targets.

**Numerical qualification history:** v1 used an all-zero source fixture, outside the domain of cosine distance, and stopped before any dataset projection. v2 changes that fixture to identical nonzero vectors, retaining zero reconstruction variance. Exact source comparisons verify the mapping equation and evaluation code are unchanged apart from their explicit namespaces. Failed and dependency-unresolved stages remain charged. [Original registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-local-affine-v1.json) · [Repair review](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/local-affine-prospective-review-v2.json).

New full v2 bounds: 2.422 GPU-stage hours, 14.011 CPU-core hours and 0.100 GiB. [Actual accounting](resource-accounting.md).

One-million coordinates are retained explicitly for independent CPU evaluation. The four-million continuation reuses that exact prefix and keeps its full coordinate arrays in RAM; complete quality profiles, hashes and prefix checks remain, but no full four-million coordinate archive is claimed. The dependent four-million CPU scoring is charged to that entire GPU stage.

![Unseen insertion quality and separate fitted-geometry compatibility](figures/local-insertion-compatibility.svg)

The lower row is the separate [training-only reinsertion diagnostic](fitted-roundtrip.md), which holds fitted reference coordinates fixed. It does not estimate an unseen generalization gap.

## OpenAlex

### One million

| Insertion | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [Barycentric](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/1000000-bary.json) | 4.792 | 26.497 | 49.525 | 64.160 | 65.866 |
| [Local affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/1000000-affine.json) | 4.030 | 23.014 | 46.960 | 68.848 | 65.866 |

Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, density/collisions and original cohorts.

### Four million

| Insertion | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d3_dense.json) | 3.574 | 22.988 | 45.312 | 67.285 | 68.685 |
| [Barycentric](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/4000000-bary.json) | 2.559 | 16.530 | 39.603 | 76.465 | 68.685 |
| [Local affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/4000000-affine.json) | 2.077 | 14.219 | 35.488 | 81.055 | 68.685 |

Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, density/collisions and original cohorts.

### Four million, fixed old one-million targets

| Insertion | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-fixed1000000-d3_dense.json) | 2.383 | 17.878 | 39.902 | 75.000 | 65.866 |
| [Barycentric](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/4000000-fixed1000000-bary.json) | 1.667 | 12.865 | 34.818 | 82.227 | 65.866 |
| [Local affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/4000000-fixed1000000-affine.json) | 1.354 | 11.055 | 30.736 | 84.863 | 65.866 |

Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, density/collisions and original cohorts.

| Population / change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| 1000000 / affine_minus_bary | -0.762 [-1.107, -0.423] | -3.483 [-4.173, -2.845] | -2.565 [-3.197, -2.005] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 1000000 / affine_minus_attraction | -2.995 [-3.529, -2.507] | -9.388 [-10.410, -8.398] | -4.681 [-5.586, -3.783] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 1000000 / bary_minus_attraction | -2.233 [-2.715, -1.797] | -5.905 [-6.758, -5.084] | -2.116 [-2.761, -1.484] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / affine_minus_bary | -0.482 [-0.755, -0.208] | -2.311 [-2.884, -1.738] | -4.115 [-4.798, -3.451] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / affine_minus_attraction | -1.497 [-1.875, -1.133] | -8.770 [-9.792, -7.773] | -9.824 [-10.990, -8.698] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / bary_minus_attraction | -1.016 [-1.335, -0.703] | -6.458 [-7.305, -5.599] | -5.710 [-6.602, -4.850] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / affine_minus_bary | -0.313 [-0.528, -0.098] | -1.810 [-2.363, -1.309] | -4.082 [-4.759, -3.438] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / affine_minus_attraction | -1.029 [-1.335, -0.749] | -6.823 [-7.643, -5.983] | -9.167 [-10.235, -8.157] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / bary_minus_attraction | -0.716 [-0.983, -0.469] | -5.013 [-5.755, -4.284] | -5.085 [-5.885, -4.329] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |

[Full paired contrasts, fixed-target density decomposition and unresolved cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/contrasts.json). Scientific status **complete**. Guards apply to these recipes and populations; a cost limit is not a scientific rejection.

**First one million weight diagnostics:** negative weights for 87.45% of arrivals; mean weight L1 norm 1.1220; coordinate-box extrapolation 0.05%. [Exact streaming extrema, objective checks, histograms and identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/small-projection.json).

**Additional three million weight diagnostics:** negative weights for 87.46% of arrivals; mean weight L1 norm 1.1219; coordinate-box extrapolation 0.04%. [Exact streaming extrema, objective checks, histograms and identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/large-projection.json).

| Insertion | Overview discrepancy | Sibling discrepancy | Version movement from attraction |
|---|---|---|---|
| bary | 0.2388 | 0.5542 | 0.0129 |
| affine | 0.2383 | 0.5534 | 0.0182 |

[Full movement intervals and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/movement.json), in unchanged overview RMS. These are sampled same-point discrepancies and version changes, not arrival drift or continuous seams.

| Insertion | Batch | Whole request, ms | Local operation, ms |
|---|---|---|---|
| teacher | 1 | 69.760 | 0.937 |
| bary | 1 | 69.464 | 0.309 |
| affine | 1 | 68.731 | 1.428 |
| teacher | 1024 | 356.709 | 12.048 |
| bary | 1024 | 342.455 | 0.855 |
| affine | 1024 | 347.075 | 5.608 |

[Cold request, all ordered observations and memory](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-affine-v2/performance.json). The affine prototype also computes the control and numerical diagnostics; timings are unoptimized implementation costs. Source/PCA, overview lookup, routing and local mapping are included. Encoder, static lookup, network and rendering are excluded. Three ordered observations do not establish latency tails.

## MONET

### One million

| Insertion | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [Barycentric](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/1000000-bary.json) | 13.040 | 54.408 | 70.807 | 33.691 | 75.124 |
| [Local affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/1000000-affine.json) | 11.445 | 51.100 | 68.926 | 38.672 | 75.124 |

Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, density/collisions and original cohorts.

### Four million

| Insertion | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d3_dense.json) | 8.014 | 43.145 | 67.988 | 45.996 | 77.461 |
| [Barycentric](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/4000000-bary.json) | 7.357 | 39.570 | 65.931 | 49.219 | 77.461 |
| [Local affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/4000000-affine.json) | 5.781 | 35.788 | 63.535 | 54.883 | 77.461 |

Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, density/collisions and original cohorts.

### Four million, fixed old one-million targets

| Insertion | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-fixed1000000-d3_dense.json) | 4.837 | 36.126 | 64.492 | 55.371 | 75.124 |
| [Barycentric](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/4000000-fixed1000000-bary.json) | 4.453 | 32.969 | 62.493 | 58.203 | 75.124 |
| [Local affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/4000000-fixed1000000-affine.json) | 3.516 | 29.141 | 59.355 | 66.211 | 75.124 |

Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, density/collisions and original cohorts.

| Population / change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| 1000000 / affine_minus_bary | -1.595 [-2.240, -0.970] | -3.307 [-4.069, -2.532] | -1.882 [-2.539, -1.257] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 1000000 / affine_minus_attraction | -3.320 [-4.023, -2.650] | -6.335 [-7.448, -5.254] | -2.389 [-3.197, -1.634] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 1000000 / bary_minus_attraction | -1.725 [-2.181, -1.270] | -3.027 [-3.802, -2.311] | -0.508 [-0.970, -0.104] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / affine_minus_bary | -1.576 [-2.142, -1.009] | -3.783 [-4.707, -2.852] | -2.396 [-3.171, -1.641] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / affine_minus_attraction | -2.233 [-2.839, -1.654] | -7.357 [-8.522, -6.217] | -4.453 [-5.534, -3.385] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / bary_minus_attraction | -0.658 [-1.016, -0.286] | -3.574 [-4.349, -2.838] | -2.057 [-2.780, -1.361] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / affine_minus_bary | -0.937 [-1.335, -0.560] | -3.828 [-4.727, -2.982] | -3.138 [-3.952, -2.344] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / affine_minus_attraction | -1.322 [-1.738, -0.938] | -6.986 [-8.014, -5.970] | -5.137 [-6.192, -4.082] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / bary_minus_attraction | -0.384 [-0.645, -0.124] | -3.158 [-3.848, -2.487] | -1.999 [-2.722, -1.315] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |

[Full paired contrasts, fixed-target density decomposition and unresolved cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/contrasts.json). Scientific status **complete**. Guards apply to these recipes and populations; a cost limit is not a scientific rejection.

**First one million weight diagnostics:** negative weights for 99.61% of arrivals; mean weight L1 norm 1.6936; coordinate-box extrapolation 1.35%. [Exact streaming extrema, objective checks, histograms and identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/small-projection.json).

**Additional three million weight diagnostics:** negative weights for 99.63% of arrivals; mean weight L1 norm 1.6932; coordinate-box extrapolation 1.36%. [Exact streaming extrema, objective checks, histograms and identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/large-projection.json).

| Insertion | Overview discrepancy | Sibling discrepancy | Version movement from attraction |
|---|---|---|---|
| bary | 0.2923 | 0.6623 | 0.0049 |
| affine | 0.2920 | 0.6620 | 0.0081 |

[Full movement intervals and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/movement.json), in unchanged overview RMS. These are sampled same-point discrepancies and version changes, not arrival drift or continuous seams.

| Insertion | Batch | Whole request, ms | Local operation, ms |
|---|---|---|---|
| teacher | 1 | 164.592 | 0.908 |
| bary | 1 | 163.870 | 0.317 |
| affine | 1 | 165.044 | 1.444 |
| teacher | 1024 | 470.594 | 10.761 |
| bary | 1024 | 468.911 | 0.936 |
| affine | 1024 | 462.390 | 5.770 |

[Cold request, all ordered observations and memory](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-affine-v2/performance.json). The affine prototype also computes the control and numerical diagnostics; timings are unoptimized implementation costs. Source/PCA, overview lookup, routing and local mapping are included. Encoder, static lookup, network and rendering are excluded. Three ordered observations do not establish latency tails.

Validity, mechanism, utility and promotion remain separate. No confirmation or promotion is assessed.
