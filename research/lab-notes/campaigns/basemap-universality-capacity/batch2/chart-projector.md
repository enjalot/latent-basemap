# Can small learned chart functions replace dense insertion work?

[Design](amortized-chart-proposal.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-dense-chart-projector-v1.json) · [Teacher support study](local-support.md) · [Window synthesis](window-synthesis.md)

H21 replaces the local source-anchor lookup and 32 attraction steps with 16 separate 768→128→128→D regression heads. The original 65,536-support 2D overview and its routing remain fixed. Teacher maps use 262,144 support/anchors; 196,608 additional reserved training inputs supply actual teacher insertion targets. Total distinct training exposure is 458,752, so this is not information-matched compression.

Both dimensions and datasets have one fixed 4,096-update recipe. There are no shared learned parameters across charts or scales. Canonical padded inference and singleton/reorder/duplicate/reload checks distinguish a fixed map function from request-dependent coordinates. Learning the teacher function is evaluated separately from retaining source-neighbor usefulness.

Full new bounds: 15.156 CPU-core hours, 2.444 GPU-stage hours, 0.296 GiB. Failed attempts and teacher target construction count. [Live accounting](resource-accounting.md).

Quality uses the same 1,024 exposed families at one million clean references. Prospective preservation guards require the paired 95% lower bounds at B15/B250/B2000 to exceed −0.5 pp and the zero-B15 increase upper bound to be at most 1 pp. These are exploratory utility guards, not promotion.

## OpenAlex

[2D fit, training curve and model](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/fit-d2.json) — complete.

[3D fit, training curve and model](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/fit-d3.json) — complete.

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [2D teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d2_dense.json) | 4.551 | 29.004 | 49.310 | 66.113 | 65.866 |
| [2D student](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/d2-profile.json) | 0.475 | 6.348 | 28.320 | 94.238 | 65.866 |
| [3D teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [3D student](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/d3-profile.json) | 1.270 | 12.181 | 40.508 | 85.352 | 65.866 |

Linked profiles retain absolute uncertainty, all six budgets, tails, inverse reachability, source excess, coverage, density/collisions, candidate counts and boundary cohorts.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| amortization_d2 | -4.076 [-4.577, -3.581] | -22.656 [-24.161, -21.139] | -20.990 [-22.344, -19.720] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| amortization_d3 | -5.755 [-6.367, -5.163] | -20.221 [-21.628, -18.821] | -11.133 [-12.253, -9.987] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| dimension_teacher | +2.474 [+2.025, +2.923] | +3.398 [+2.617, +4.160] | +2.331 [+1.615, +3.015] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_student | +0.794 [+0.573, +1.009] | +5.833 [+5.032, +6.647] | +12.188 [+10.931, +13.444] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_amortization_interaction | -1.680 [-2.168, -1.198] | +2.435 [+1.374, +3.555] | +9.857 [+8.580, +11.152] | Descriptive interaction |

[All paired cohorts, guards and missing cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/contrasts.json). Conditional intervals do not include fit/draw variability or simultaneous inference.

### Seams and teacher fidelity

| Quantity | Mean [95% CI] |
|---|---|
| d2_root_child | 0.24586 [0.23555, 0.25616] |
| d2_sibling_disagreement | 0.55854 [0.55080, 0.56674] |
| d2_teacher_coordinate_error | 0.03357 [0.03177, 0.03557] |
| d2_normalized_teacher_MSE | 0.17552 [0.15247, 0.20029] |
| d3_root_child | 0.23987 [0.23043, 0.24934] |
| d3_sibling_disagreement | 0.55530 [0.54796, 0.56211] |
| d3_teacher_coordinate_error | 0.03360 [0.03189, 0.03557] |
| d3_normalized_teacher_MSE | 0.11797 [0.10263, 0.13573] |

[Movement tails and unchanged teacher frame transforms](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/movement.json). Distances use overview RMS; normalized native teacher MSE has different units. No alignment was refitted to conceal student error. Sampled sibling disagreement does not establish continuous seams.

### Complete serving cost

Fresh-worker first student_d3 point: 2.165s. Dense teacher support is loaded after this first student request.

| Map | Arrivals | Whole request median, ms | Local operation median, ms |
|---|---|---|---|
| 2D teacher | 1 | 68.573 | 15.534 |
| 2D student | 1 | 55.192 | 1.631 |
| 2D teacher | 1024 | 356.320 | 287.888 |
| 2D student | 1024 | 67.764 | 1.948 |
| 3D teacher | 1 | 68.813 | 15.589 |
| 3D student | 1 | 54.999 | 1.679 |
| 3D teacher | 1024 | 355.379 | 288.841 |
| 3D student | 1024 | 68.350 | 1.993 |

[All ordered timings, components and minimal bundle bytes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/performance.json). Source/PCA, root lookup and routing remain in the whole request. The root still needs a source index. Three alternating observations describe this host, not latency tails or causal speedups; encoder, static coordinate-neighbor index, rendering and network are excluded.

## MONET

[2D fit, training curve and model](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/fit-d2.json) — complete.

[3D fit, training curve and model](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/fit-d3.json) — complete.

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [2D teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d2_dense.json) | 12.865 | 55.286 | 69.219 | 33.691 | 75.124 |
| [2D student](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/d2-profile.json) | 1.185 | 15.189 | 48.327 | 85.840 | 75.124 |
| [3D teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [3D student](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/d3-profile.json) | 3.730 | 29.831 | 61.061 | 68.359 | 75.124 |

Linked profiles retain absolute uncertainty, all six budgets, tails, inverse reachability, source excess, coverage, density/collisions, candidate counts and boundary cohorts.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| amortization_d2 | -11.680 [-12.559, -10.768] | -40.098 [-41.869, -38.281] | -20.892 [-22.370, -19.388] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| amortization_d3 | -11.035 [-11.895, -10.150] | -27.604 [-29.173, -25.951] | -10.254 [-11.393, -9.121] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| dimension_teacher | +1.901 [+1.263, +2.546] | +2.148 [+1.367, +2.858] | +2.096 [+1.374, +2.878] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_student | +2.546 [+2.116, +2.982] | +14.642 [+13.235, +16.126] | +12.734 [+11.302, +14.186] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_amortization_interaction | +0.645 [-0.104, +1.413] | +12.493 [+10.911, +14.108] | +10.638 [+9.212, +12.103] | Descriptive interaction |

[All paired cohorts, guards and missing cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/contrasts.json). Conditional intervals do not include fit/draw variability or simultaneous inference.

### Seams and teacher fidelity

| Quantity | Mean [95% CI] |
|---|---|
| d2_root_child | 0.29619 [0.28528, 0.30734] |
| d2_sibling_disagreement | 0.65166 [0.64809, 0.65546] |
| d2_teacher_coordinate_error | 0.01650 [0.01552, 0.01755] |
| d2_normalized_teacher_MSE | 0.17860 [0.15829, 0.20163] |
| d3_root_child | 0.29255 [0.28174, 0.30352] |
| d3_sibling_disagreement | 0.66204 [0.65759, 0.66648] |
| d3_teacher_coordinate_error | 0.02225 [0.02100, 0.02364] |
| d3_normalized_teacher_MSE | 0.11990 [0.10704, 0.13406] |

[Movement tails and unchanged teacher frame transforms](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/movement.json). Distances use overview RMS; normalized native teacher MSE has different units. No alignment was refitted to conceal student error. Sampled sibling disagreement does not establish continuous seams.

### Complete serving cost

Fresh-worker first student_d3 point: 17.150s. Dense teacher support is loaded after this first student request.

| Map | Arrivals | Whole request median, ms | Local operation median, ms |
|---|---|---|---|
| 2D teacher | 1 | 169.731 | 21.804 |
| 2D student | 1 | 152.322 | 1.726 |
| 2D teacher | 1024 | 479.827 | 297.956 |
| 2D student | 1024 | 176.327 | 1.921 |
| 3D teacher | 1 | 170.225 | 21.905 |
| 3D student | 1 | 148.935 | 1.749 |
| 3D teacher | 1024 | 475.369 | 297.965 |
| 3D student | 1024 | 175.138 | 2.091 |

[All ordered timings, components and minimal bundle bytes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/performance.json). Source/PCA, root lookup and routing remain in the whole request. The root still needs a source index. Three alternating observations describe this host, not latency tails or causal speedups; encoder, static coordinate-neighbor index, rendering and network are excluded.

Validity, mechanism, utility and promotion remain separate. A failed preservation guard applies to this capacity/objective/horizon and population, not to all learned local charts. No confirmation or promotion is assessed.
