# Can width or more training recover useful chart detail?

[Design](chart-capacity-work-proposal.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-capacity-work-v1.json) · [Initial learned maps](chart-projector.md) · [Error diagnosis](chart-projector-diagnostic.md) · [Accounting](resource-accounting.md)

H23 tests two interventions against the exact H21 3D student: width 128→256 at 4,096 updates, and 4,096→16,384 updates at width 128. Both datasets receive both new cells. The width-256/long-horizon cell is deferred, so the interaction is unmeasured. This is four new fits, with no seed or draw replication.

The same 196,608 reserved inputs, dense teacher coordinates, training-only normalization, balanced owner batches, Adam settings and 16 independent heads are retained. The longer horizon changes the cosine learning-rate schedule as well as update count. Equal updates are not equal compute, and wider initialization is not a function-preserving widening. No learned sharing across charts or scales is tested.

Full numerical roster bounds: 17.933 CPU-core hours, 2.933 GPU-stage hours and 0.400 GiB. Admission, preparation, failed attempts and closeout count separately. These bounds are ceilings, not actual spending.

**Full roster admitted.** [Measured-resource admission and forecast](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/hierarchy-chart-capacity-work-admission-v1.json).

All quality comparisons use the same one-million clean references and 1,024 exposed families. Original teacher-preservation guards remain fixed. Improvement over the old student requires B15 lower CI >0.5 pp, B2000 lower CI ≥−0.5 pp, and zero-B15 increase upper CI ≤1 pp. No promotion or confirmation is assessed.

## OpenAlex

| Student | Parameters | Updates | Training normalized MSE | Fit wall time, s |
|---|---|---|---|---|
| [small_short](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/fit-d3.json) | 1,845,296 | 4,096 | 0.062769 | 8.72 |
| [small_long](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/small_long/fit-d3.json) | 1,845,296 | 16,384 | 0.005559 | 62.21 |
| [wide_short](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/wide_short/fit-d3.json) | 4,214,832 | 4,096 | 0.051721 | 8.96 |

Training error is weighted by training rows. Linked curves, normalization, initialization and final inference models remain available. Completed optimizer snapshots and reference caches have a separate [retirement ledger](closed-chart-retirement.md). Training error alone is not unseen map usefulness.

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [small_short](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/d3-profile.json) | 1.270 | 12.181 | 40.508 | 85.352 | 65.866 |
| [small_long](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/small_long/d3-profile.json) | 1.178 | 11.895 | 39.486 | 87.207 | 65.866 |
| [wide_short](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/wide_short/d3-profile.json) | 1.289 | 12.116 | 40.514 | 85.742 | 65.866 |

Linked profiles preserve absolute uncertainty, all budgets, tails, inverse reachability, source-distance excess, density/collisions, candidate counts and boundary cohorts.

| Intervention | B15, pp [95% CI] | B250 | B2000 | Fixed utility guards |
|---|---|---|---|---|
| width_at_short_budget | +0.020 [-0.189, +0.215] | -0.065 [-0.612, +0.469] | +0.007 [-0.488, +0.514] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| budget_at_small_width | -0.091 [-0.352, +0.169] | -0.286 [-1.029, +0.469] | -1.022 [-2.018, -0.111] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| wide_short_minus_small_long | +0.111 [-0.143, +0.371] | +0.221 [-0.540, +0.964] | +1.029 [+0.130, +1.927] | Descriptive |
| small_long_minus_teacher | -5.846 [-6.439, -5.273] | -20.508 [-21.829, -19.180] | -12.155 [-13.223, -11.061] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| wide_short_minus_teacher | -5.736 [-6.341, -5.150] | -20.286 [-21.667, -18.874] | -11.126 [-12.207, -9.980] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

[Full paired cohorts and unavailable contrasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/contrasts.json); status **complete**. Conditional family intervals exclude fit/draw variability and simultaneous inference.

| Student | Teacher top-15 retained, % [95% CI] |
|---|---|
| small_short | +1.289 [+1.087, +1.510] |
| small_long | +1.081 [+0.879, +1.296] |
| wide_short | +1.302 [+1.107, +1.510] |

Stable-ID teacher-neighbor retention measures function fidelity, separately from source-neighbor quality.

### Query fidelity and seams

**small_long** ([tails and unchanged teacher frames](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/small_long/movement.json))

| Quantity | Mean [95% CI] |
|---|---|
| d3_root_child | 0.240012 [0.230872, 0.249554] |
| d3_sibling_disagreement | 0.555031 [0.547567, 0.562071] |
| d3_teacher_coordinate_error | 0.032399 [0.030501, 0.034586] |
| d3_normalized_teacher_MSE | 0.132162 [0.109695, 0.157666] |

**wide_short** ([tails and unchanged teacher frames](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/wide_short/movement.json))

| Quantity | Mean [95% CI] |
|---|---|
| d3_root_child | 0.239603 [0.230308, 0.249199] |
| d3_sibling_disagreement | 0.554507 [0.547130, 0.561281] |
| d3_teacher_coordinate_error | 0.032966 [0.031231, 0.035011] |
| d3_normalized_teacher_MSE | 0.115973 [0.100291, 0.134306] |

Movement uses overview RMS; native teacher MSE has different units. Frames are inherited unchanged. Sampled sibling disagreement does not establish continuous seams.

### Whole request cost

Fresh-worker first wide_short point: 11.986s.

| Map | Arrivals | Whole request median, ms | Local operation median, ms |
|---|---|---|---|
| teacher | 1 | 70.879 | 15.511 |
| small_short | 1 | 56.133 | 1.441 |
| small_long | 1 | 55.897 | 1.461 |
| wide_short | 1 | 56.263 | 1.422 |
| teacher | 1024 | 359.782 | 291.866 |
| small_short | 1024 | 69.029 | 1.731 |
| small_long | 1024 | 68.918 | 1.705 |
| wide_short | 1024 | 68.369 | 1.694 |

[All ordered observations, components and minimal bundle sizes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/performance.json). Source/PCA, the unchanged root lookup, routing and local placement are included. The prototype holds all model weights; minimal serving state is reported separately. Three alternating observations do not establish latency tails or causal speedups. Encoder, static coordinate index, rendering and network are excluded.

## MONET

| Student | Parameters | Updates | Training normalized MSE | Fit wall time, s |
|---|---|---|---|---|
| [small_short](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/fit-d3.json) | 1,845,296 | 4,096 | 0.072001 | 113.88 |
| [small_long](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/small_long/fit-d3.json) | 1,845,296 | 16,384 | 0.004257 | 123.82 |
| [wide_short](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/wide_short/fit-d3.json) | 4,214,832 | 4,096 | 0.055067 | 111.83 |

Training error is weighted by training rows. Linked curves, normalization, initialization and final inference models remain available. Completed optimizer snapshots and reference caches have a separate [retirement ledger](closed-chart-retirement.md). Training error alone is not unseen map usefulness.

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [small_short](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/d3-profile.json) | 3.730 | 29.831 | 61.061 | 68.359 | 75.124 |
| [small_long](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/small_long/d3-profile.json) | 4.141 | 34.115 | 64.538 | 66.211 | 75.124 |
| [wide_short](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/wide_short/d3-profile.json) | 3.626 | 30.521 | 61.198 | 69.043 | 75.124 |

Linked profiles preserve absolute uncertainty, all budgets, tails, inverse reachability, source-distance excess, density/collisions, candidate counts and boundary cohorts.

| Intervention | B15, pp [95% CI] | B250 | B2000 | Fixed utility guards |
|---|---|---|---|---|
| width_at_short_budget | -0.104 [-0.462, +0.234] | +0.690 [+0.000, +1.374] | +0.137 [-0.313, +0.605] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| budget_at_small_width | +0.410 [-0.046, +0.872] | +4.284 [+3.105, +5.410] | +3.477 [+2.630, +4.310] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| wide_short_minus_small_long | -0.514 [-0.931, -0.078] | -3.594 [-4.623, -2.513] | -3.340 [-4.167, -2.507] | Descriptive |
| small_long_minus_teacher | -10.625 [-11.524, -9.759] | -23.320 [-24.811, -21.797] | -6.777 [-7.897, -5.664] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| wide_short_minus_teacher | -11.139 [-12.012, -10.286] | -26.914 [-28.444, -25.280] | -10.117 [-11.276, -8.984] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

[Full paired cohorts and unavailable contrasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/contrasts.json); status **complete**. Conditional family intervals exclude fit/draw variability and simultaneous inference.

| Student | Teacher top-15 retained, % [95% CI] |
|---|---|
| small_short | +2.865 [+2.513, +3.262] |
| small_long | +3.451 [+3.066, +3.848] |
| wide_short | +3.105 [+2.754, +3.477] |

Stable-ID teacher-neighbor retention measures function fidelity, separately from source-neighbor quality.

### Query fidelity and seams

**small_long** ([tails and unchanged teacher frames](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/small_long/movement.json))

| Quantity | Mean [95% CI] |
|---|---|
| d3_root_child | 0.292995 [0.282150, 0.303948] |
| d3_sibling_disagreement | 0.661620 [0.656953, 0.666301] |
| d3_teacher_coordinate_error | 0.018109 [0.016830, 0.019429] |
| d3_normalized_teacher_MSE | 0.104032 [0.089724, 0.119610] |

**wide_short** ([tails and unchanged teacher frames](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/wide_short/movement.json))

| Quantity | Mean [95% CI] |
|---|---|
| d3_root_child | 0.292624 [0.281938, 0.303619] |
| d3_sibling_disagreement | 0.662298 [0.657833, 0.666653] |
| d3_teacher_coordinate_error | 0.021471 [0.020259, 0.022791] |
| d3_normalized_teacher_MSE | 0.113528 [0.101175, 0.126825] |

Movement uses overview RMS; native teacher MSE has different units. Frames are inherited unchanged. Sampled sibling disagreement does not establish continuous seams.

### Whole request cost

Fresh-worker first wide_short point: 19.636s.

| Map | Arrivals | Whole request median, ms | Local operation median, ms |
|---|---|---|---|
| teacher | 1 | 169.878 | 21.666 |
| small_short | 1 | 147.962 | 1.433 |
| small_long | 1 | 145.595 | 1.456 |
| wide_short | 1 | 147.020 | 1.488 |
| teacher | 1024 | 462.988 | 287.933 |
| small_short | 1024 | 171.556 | 1.660 |
| small_long | 1024 | 172.940 | 1.730 |
| wide_short | 1024 | 172.381 | 1.711 |

[All ordered observations, components and minimal bundle sizes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/performance.json). Source/PCA, the unchanged root lookup, routing and local placement are included. The prototype holds all model weights; minimal serving state is reported separately. Three alternating observations do not establish latency tails or causal speedups. Encoder, static coordinate index, rendering and network are excluded.

Validity, mechanism, utility and promotion are reported separately. Failure at this target, capacity, horizon and population does not reject all learned local maps.
