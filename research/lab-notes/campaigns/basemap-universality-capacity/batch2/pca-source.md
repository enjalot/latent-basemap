# Does PCA change the apparent fidelity of the image maps?

[Scientific plan](pca-source-proposal.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/monet-original-source-v1.json) · [Finer atlas](finer-atlas.md) · [Resource accounting](resource-accounting.md)

This bounded MONET diagnostic fulfills the original plan’s request to inspect original DINO-1536 neighbors alongside frozen PCA-768 neighbors. It changes the source targets used for evaluation; every map, routing rule and placement remains fixed. Both representations are embedding-fidelity targets, not semantic ground truth.

Exactly1,024 exposed density families and1,024 calibration queries, with the same clean1M/4M reference prefixes. The map roster is the native2D overview and local2D/3D attraction maps under16/64 owners. Missing fine-chart results do not block the other maps. No encoder/PCA/model refitting, new data, confirmation or replication.

Full new bounds: 18.650 CPU-core hours, 1.567 GPU-stage hours and 0.107 GiB. All storage reservations plus closeout at admission: 5.428/6 GiB.

## 1,000,000 current references

Shared fractional source15 target mass: **90.651%** [95% conditional interval 90.215, 91.081]. [Source construction, audit witnesses and full distribution](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/1000000-source.json).

This quantifies nearest-neighbor change. It does not prove irrecoverable information loss or establish an upper bound on every map trained from PCA inputs.

| Frozen map / target space | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [overview / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/1000000-global_d2.json) | 6.348 | 32.682 | 52.305 | 60.547 | 100.000 |
| [overview / DINO1536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/1000000-overview.json) | 6.139 | 32.292 | 52.025 | 61.523 | 100.000 |
| [owner16_d2 / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/1000000-local_attraction.json) | 9.082 | 49.245 | 67.578 | 44.043 | 75.124 |
| [owner16_d2 / DINO1536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/1000000-owner16_d2.json) | 8.906 | 48.646 | 67.331 | 45.215 | 75.078 |
| [owner16_d3 / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/1000000-d3_attraction.json) | 10.814 | 51.465 | 69.512 | 38.867 | 75.124 |
| [owner16_d3 / DINO1536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/1000000-owner16_d3.json) | 10.579 | 50.820 | 69.193 | 39.258 | 75.078 |
| [owner64_d2 / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-local_attraction.json) | 8.353 | 44.577 | 59.030 | 48.926 | 64.382 |
| [owner64_d2 / DINO1536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/1000000-owner64_d2.json) | 8.118 | 43.991 | 58.639 | 50.488 | 64.076 |
| [owner64_d3 / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-d3_attraction.json) | 10.169 | 46.868 | 60.625 | 40.625 | 64.382 |
| [owner64_d3 / DINO1536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/1000000-owner64_d3.json) | 9.935 | 46.302 | 60.215 | 41.211 | 64.076 |

Full profiles retain absolute uncertainty, all six budgets, tails, coverage/exclusion, inverse budgets, source excess and density. Source-excess magnitudes use different spaces and should not be subtracted.

| Controlled change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| target_definition_overview | -0.208 [-0.339, -0.078] | -0.391 [-0.619, -0.156] | -0.280 [-0.514, -0.039] |
| target_definition_owner16_d2 | -0.176 [-0.326, -0.020] | -0.599 [-0.872, -0.312] | -0.247 [-0.495, +0.007] |
| target_definition_owner16_d3 | -0.234 [-0.404, -0.065] | -0.645 [-0.924, -0.339] | -0.319 [-0.560, -0.078] |
| target_definition_owner64_d2 | -0.234 [-0.384, -0.072] | -0.586 [-0.846, -0.312] | -0.391 [-0.638, -0.137] |
| target_definition_owner64_d3 | -0.234 [-0.397, -0.065] | -0.566 [-0.827, -0.306] | -0.410 [-0.658, -0.156] |
| raw_dimension_owner16 | +1.673 [+1.126, +2.214] | +2.174 [+1.302, +3.047] | +1.862 [+1.159, +2.637] |
| raw_dimension_owner64 | +1.816 [+1.308, +2.311] | +2.311 [+1.582, +3.067] | +1.576 [+0.944, +2.207] |
| raw_partition_d2 | -0.788 [-1.432, -0.117] | -4.655 [-6.185, -3.098] | -8.691 [-10.046, -7.357] |
| raw_partition_d3 | -0.645 [-1.335, +0.052] | -4.518 [-5.977, -3.105] | -8.978 [-10.254, -7.734] |
| pca_dimension_owner16 | +1.732 [+1.165, +2.279] | +2.220 [+1.380, +3.060] | +1.934 [+1.237, +2.689] |
| pca_dimension_owner64 | +1.816 [+1.296, +2.318] | +2.292 [+1.536, +3.066] | +1.595 [+0.970, +2.207] |
| pca_partition_d2 | -0.729 [-1.380, -0.059] | -4.668 [-6.178, -3.086] | -8.548 [-9.909, -7.161] |
| pca_partition_d3 | -0.645 [-1.348, +0.052] | -4.596 [-6.061, -3.170] | -8.887 [-10.176, -7.617] |
| target_space_interaction_dimension_owner16 | -0.059 [-0.215, +0.091] | -0.046 [-0.241, +0.137] | -0.072 [-0.189, +0.052] |
| target_space_interaction_dimension_owner64 | +0.000 [-0.163, +0.156] | +0.020 [-0.163, +0.195] | -0.020 [-0.150, +0.111] |
| target_space_interaction_partition_d2 | -0.059 [-0.247, +0.124] | +0.013 [-0.254, +0.286] | -0.143 [-0.384, +0.091] |
| target_space_interaction_partition_d3 | +0.000 [-0.182, +0.195] | +0.078 [-0.202, +0.352] | -0.091 [-0.299, +0.124] |

[All paired effects and unavailable cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/1000000-contrasts.json); scientific status: complete. Source-target changes are descriptive sensitivity effects; original utility margins apply only to within-space map comparisons.

## 4,000,000 current references

Original-source construction stopped at its registered cost gate: forecast 2857.1s against a 2700s stage bound, less elapsed preparation. No full-population raw targets or map comparisons were obtained. This is unresolved, not a scientific rejection. [Cost evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/4000000-source-cost.json).

| Frozen map / target space | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [overview / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/4000000-global_d2.json) | 3.125 | 20.827 | 42.747 | 74.609 | 100.000 |
| overview / DINO1536 | Pending or unavailable | — | — | — | — |
| [owner16_d2 / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/4000000-local_attraction.json) | 4.388 | 30.820 | 61.139 | 64.648 | 77.461 |
| owner16_d2 / DINO1536 | Pending or unavailable | — | — | — | — |
| [owner16_d3 / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/4000000-d3_attraction.json) | 5.658 | 34.844 | 63.730 | 57.227 | 77.461 |
| owner16_d3 / DINO1536 | Pending or unavailable | — | — | — | — |
| [owner64_d2 / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-local_attraction.json) | 4.277 | 29.499 | 54.264 | 65.430 | 66.973 |
| owner64_d2 / DINO1536 | Pending or unavailable | — | — | — | — |
| [owner64_d3 / PCA768](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-d3_attraction.json) | 5.221 | 32.051 | 56.654 | 59.180 | 66.973 |
| owner64_d3 / DINO1536 | Pending or unavailable | — | — | — | — |

Full profiles retain absolute uncertainty, all six budgets, tails, coverage/exclusion, inverse budgets, source excess and density. Source-excess magnitudes use different spaces and should not be subtracted.

| Controlled change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| pca_dimension_owner16 | +1.270 [+0.840, +1.693] | +4.023 [+3.060, +5.000] | +2.591 [+1.816, +3.444] |
| pca_dimension_owner64 | +0.944 [+0.566, +1.315] | +2.552 [+1.667, +3.424] | +2.389 [+1.699, +3.093] |
| pca_partition_d2 | -0.111 [-0.612, +0.404] | -1.322 [-2.656, +0.078] | -6.875 [-8.347, -5.358] |
| pca_partition_d3 | -0.436 [-0.938, +0.098] | -2.793 [-4.180, -1.374] | -7.077 [-8.568, -5.612] |

[All paired effects and unavailable cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/original-source-v1/4000000-contrasts.json); scientific status: partial. Source-target changes are descriptive sensitivity effects; original utility margins apply only to within-space map comparisons.

Current targets are used at both population sizes. This diagnostic does not isolate raw-target crowding because it omits a fixed-old-target density comparison. No promotion or confirmation is assessed.
