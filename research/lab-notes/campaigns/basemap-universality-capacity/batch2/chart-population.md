# Do frozen learned charts tolerate more unseen points?

[Design, roles and stopping rules](chart-population-plan.md) · [Depth/objective controls](chart-resolution-depth.md) · [Internal function locality](chart-piecewise.md) · [Scientific synthesis](window-synthesis.md)

H40 grows the clean reference population from one million to four million without changing any learned function, coordinate frame, overview or visible window. It includes H25, the deeper H37 function and the piecewise H39 function in both datasets. The matched native teacher profiles already exist. Original one-million coordinate hashes and all 5,120 query coordinates must reproduce exactly before new outcomes are scored.

Current targets ask how much of the four-million source neighborhood the map recovers. Fixed-original targets hold the old one-million source neighbors constant while adding competitors. Their difference separates target replacement from crowding. Both readouts retain the same 16 visible parent charts. Internal routing never removes candidates.

[Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-population-v1.json). Full new bounds: **1.344 GPU-stage hours, 7.422 CPU-core hours, 0.058 GiB**. Reconstruction of previously retired student reference arrays is newly charged. All four-million arrays stay in RAM; exact hashes and per-query statistics are retained. [Accounting](resource-accounting.md).

![Frozen maps under more candidate competition and changed source targets](figures/chart-population-v2.svg)

[Figure sources and plotted values](figures/chart-population-v2.sources.json). Absolute per-cell intervals are distinct from the paired contrasts below.

## OpenAlex

Execution: **complete** — All three frozen functions and both target readouts qualified. [Attempt and dependency costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/attempt.json).

| Map | Population / source targets | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---:|---:|---:|---:|---:|
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 1M / current | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d3_dense.json) | 4M / current | 3.574 | 22.988 | 45.312 | 67.285 | 68.685 |
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-fixed1000000-d3_dense.json) | 4M / original1M | 2.383 | 17.878 | 39.902 | 75.000 | 65.866 |
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/d3-profile.json) | 1M / current | 1.784 | 16.725 | 46.549 | 80.762 | 65.866 |
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/4000000-baseline.json) | 4M / current | 0.755 | 7.741 | 30.007 | 90.820 | 68.685 |
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/4000000-fixed1000000-baseline.json) | 4M / original1M | 0.508 | 6.217 | 25.768 | 93.359 | 65.866 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/depth/d3-profile.json) | 1M / current | 2.259 | 20.456 | 48.548 | 75.781 | 65.866 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/4000000-depth.json) | 4M / current | 0.872 | 9.538 | 34.408 | 89.844 | 68.685 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/4000000-fixed1000000-depth.json) | 4M / original1M | 0.540 | 7.507 | 29.954 | 92.578 | 65.866 |
| [piecewise](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-piecewise-v1/piecewise/d3-profile.json) | 1M / current | 1.589 | 15.645 | 43.529 | 83.105 | 65.866 |
| [piecewise](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/4000000-piecewise.json) | 4M / current | 0.716 | 7.116 | 27.396 | 91.602 | 68.685 |
| [piecewise](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/4000000-fixed1000000-piecewise.json) | 4M / original1M | 0.430 | 5.599 | 23.757 | 94.629 | 65.866 |

The linked profiles retain all six budgets, tail and zero-recovery distributions, coverage, inverse reachability, source excess, density/collisions and owner/boundary cohorts. Sixteen visible windows impose the same source coverage on every function at a given population/target definition.

| Current4M contrast | B15, pp [95% CI] | B250 | B2000 | Original utility guards |
|---|---|---|---|---|
| depth − baseline | +0.117 [-0.098, +0.326] | +1.797 [+1.133, +2.467] | +4.401 [+3.437, +5.378] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| piecewise − baseline | -0.039 [-0.247, +0.169] | -0.625 [-1.270, -0.019] | -2.611 [-3.613, -1.627] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| baseline − teacher | -2.819 [-3.223, -2.409] | -15.247 [-16.549, -13.997] | -15.306 [-16.517, -13.984] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| depth − teacher | -2.702 [-3.086, -2.311] | -13.451 [-14.694, -12.188] | -10.905 [-12.096, -9.700] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| piecewise − teacher | -2.858 [-3.249, -2.461] | -15.872 [-17.168, -14.551] | -17.917 [-19.330, -16.471] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

| Map / population mechanism | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| teacher / fixed1m_target_competition | -4.642 [-5.104, -4.186] | -14.525 [-15.475, -13.659] | -11.738 [-12.604, -10.853] |
| teacher / changed_source_targets | +1.191 [+0.853, +1.536] | +5.111 [+4.414, +5.833] | +5.410 [+4.538, +6.270] |
| teacher / total_population_change | -3.451 [-3.984, -2.956] | -9.414 [-10.423, -8.444] | -6.328 [-7.376, -5.273] |
| baseline / fixed1m_target_competition | -1.276 [-1.498, -1.068] | -10.508 [-11.250, -9.746] | -20.781 [-21.797, -19.785] |
| baseline / changed_source_targets | +0.247 [+0.091, +0.410] | +1.523 [+1.029, +2.012] | +4.238 [+3.437, +5.033] |
| baseline / total_population_change | -1.029 [-1.270, -0.794] | -8.984 [-9.792, -8.190] | -16.543 [-17.716, -15.319] |
| depth / fixed1m_target_competition | -1.719 [-1.960, -1.471] | -12.949 [-13.809, -12.116] | -18.594 [-19.557, -17.572] |
| depth / changed_source_targets | +0.332 [+0.169, +0.501] | +2.031 [+1.510, +2.552] | +4.453 [+3.665, +5.228] |
| depth / total_population_change | -1.387 [-1.654, -1.120] | -10.918 [-11.764, -10.033] | -14.141 [-15.221, -13.001] |
| piecewise / fixed1m_target_competition | -1.159 [-1.380, -0.957] | -10.046 [-10.794, -9.284] | -19.772 [-20.749, -18.770] |
| piecewise / changed_source_targets | +0.286 [+0.143, +0.436] | +1.517 [+1.035, +1.992] | +3.639 [+2.858, +4.414] |
| piecewise / total_population_change | -0.872 [-1.139, -0.638] | -8.529 [-9.316, -7.747] | -16.133 [-17.292, -14.967] |

| Change in candidate-minus-H25 advantage, 4M versus1M | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| depth / 4000000 | -0.358 [-0.690, -0.039] | -1.934 [-2.741, -1.146] | +2.402 [+1.413, +3.424] |
| depth / 4000000-fixed1000000 | -0.443 [-0.710, -0.156] | -2.441 [-3.158, -1.719] | +2.187 [+1.361, +3.021] |
| piecewise / 4000000 | +0.156 [-0.195, +0.495] | +0.456 [-0.345, +1.263] | +0.410 [-0.534, +1.400] |
| piecewise / 4000000-fixed1000000 | +0.117 [-0.150, +0.384] | +0.462 [-0.202, +1.120] | +1.009 [+0.104, +1.928] |

[All registered contrasts, conditional cohorts and unresolved cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/contrasts.json). Scientific status: **complete**. Primary usefulness and teacher preservation are separate; density interactions have no added gate.

**New shared reconstruction:** source reads 51.13s; prediction for all three frozen functions 11.27s. [Every full/prefix/query identity and query coordinates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-population-v1/projection.json). Whole worker occupancy also includes qualification, scoring and output; this streaming cost is not a request-latency estimate.

## MONET

Execution: **complete** — All three frozen functions and both target readouts qualified. [Attempt and dependency costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/attempt.json).

| Map | Population / source targets | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---:|---:|---:|---:|---:|
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 1M / current | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d3_dense.json) | 4M / current | 8.014 | 43.145 | 67.988 | 45.996 | 77.461 |
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-fixed1000000-d3_dense.json) | 4M / original1M | 4.837 | 36.126 | 64.492 | 55.371 | 75.124 |
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/d3-profile.json) | 1M / current | 4.954 | 39.635 | 68.073 | 61.230 | 75.124 |
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/4000000-baseline.json) | 4M / current | 1.797 | 19.792 | 56.504 | 80.664 | 77.461 |
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/4000000-fixed1000000-baseline.json) | 4M / original1M | 1.224 | 16.413 | 52.318 | 86.133 | 75.124 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/depth/d3-profile.json) | 1M / current | 5.736 | 43.594 | 68.770 | 55.469 | 75.124 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/4000000-depth.json) | 4M / current | 2.467 | 23.451 | 59.629 | 75.293 | 77.461 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/4000000-fixed1000000-depth.json) | 4M / original1M | 1.628 | 19.043 | 55.482 | 80.664 | 75.124 |
| [piecewise](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-piecewise-v1/piecewise/d3-profile.json) | 1M / current | 4.727 | 37.930 | 65.690 | 62.793 | 75.124 |
| [piecewise](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/4000000-piecewise.json) | 4M / current | 1.934 | 19.603 | 53.314 | 79.199 | 77.461 |
| [piecewise](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/4000000-fixed1000000-piecewise.json) | 4M / original1M | 1.283 | 16.081 | 49.564 | 84.473 | 75.124 |

The linked profiles retain all six budgets, tail and zero-recovery distributions, coverage, inverse reachability, source excess, density/collisions and owner/boundary cohorts. Sixteen visible windows impose the same source coverage on every function at a given population/target definition.

| Current4M contrast | B15, pp [95% CI] | B250 | B2000 | Original utility guards |
|---|---|---|---|---|
| depth − baseline | +0.671 [+0.325, +1.016] | +3.659 [+2.591, +4.694] | +3.125 [+2.142, +4.082] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| piecewise − baseline | +0.137 [-0.202, +0.443] | -0.189 [-1.224, +0.807] | -3.190 [-4.369, -2.018] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| baseline − teacher | -6.217 [-6.849, -5.547] | -23.353 [-24.850, -21.803] | -11.484 [-12.839, -10.247] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| depth − teacher | -5.547 [-6.224, -4.883] | -19.694 [-21.159, -18.177] | -8.359 [-9.545, -7.187] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| piecewise − teacher | -6.081 [-6.771, -5.443] | -23.542 [-25.085, -22.018] | -14.674 [-16.120, -13.249] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

| Map / population mechanism | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| teacher / fixed1m_target_competition | -9.928 [-10.605, -9.206] | -21.309 [-22.480, -20.143] | -6.823 [-7.657, -6.022] |
| teacher / changed_source_targets | +3.177 [+2.656, +3.698] | +7.018 [+6.061, +7.917] | +3.496 [+2.747, +4.251] |
| teacher / total_population_change | -6.751 [-7.474, -6.068] | -14.290 [-15.547, -13.047] | -3.327 [-4.297, -2.344] |
| baseline / fixed1m_target_competition | -3.730 [-4.154, -3.314] | -23.223 [-24.427, -22.012] | -15.755 [-16.895, -14.648] |
| baseline / changed_source_targets | +0.573 [+0.352, +0.807] | +3.379 [+2.689, +4.089] | +4.186 [+3.424, +4.929] |
| baseline / total_population_change | -3.158 [-3.620, -2.715] | -19.844 [-21.114, -18.620] | -11.569 [-12.839, -10.358] |
| depth / fixed1m_target_competition | -4.108 [-4.538, -3.717] | -24.551 [-25.788, -23.281] | -13.288 [-14.362, -12.201] |
| depth / changed_source_targets | +0.840 [+0.573, +1.120] | +4.408 [+3.659, +5.170] | +4.147 [+3.392, +4.863] |
| depth / total_population_change | -3.268 [-3.724, -2.832] | -20.143 [-21.465, -18.887] | -9.141 [-10.319, -7.949] |
| piecewise / fixed1m_target_competition | -3.444 [-3.848, -3.040] | -21.849 [-23.151, -20.586] | -16.126 [-17.350, -14.980] |
| piecewise / changed_source_targets | +0.651 [+0.423, +0.866] | +3.522 [+2.793, +4.271] | +3.750 [+2.975, +4.518] |
| piecewise / total_population_change | -2.793 [-3.223, -2.350] | -18.327 [-19.649, -17.005] | -12.376 [-13.692, -11.100] |

| Change in candidate-minus-H25 advantage, 4M versus1M | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| depth / 4000000 | -0.111 [-0.625, +0.404] | -0.299 [-1.445, +0.820] | +2.428 [+1.452, +3.431] |
| depth / 4000000-fixed1000000 | -0.378 [-0.827, +0.033] | -1.328 [-2.305, -0.352] | +2.467 [+1.549, +3.379] |
| piecewise / 4000000 | +0.365 [-0.163, +0.898] | +1.517 [+0.488, +2.611] | -0.807 [-1.842, +0.280] |
| piecewise / 4000000-fixed1000000 | +0.286 [-0.143, +0.723] | +1.374 [+0.378, +2.415] | -0.371 [-1.322, +0.554] |

[All registered contrasts, conditional cohorts and unresolved cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/contrasts.json). Scientific status: **complete**. Primary usefulness and teacher preservation are separate; density interactions have no added gate.

**New shared reconstruction:** source reads 283.62s; prediction for all three frozen functions 9.93s. [Every full/prefix/query identity and query coordinates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-population-v1/projection.json). Whole worker occupancy also includes qualification, scoring and output; this streaming cost is not a request-latency estimate.

**Validity:** exact original coordinates, roles and qualified exhaustive ranks. **Mechanism:** candidate competition and changed targets under fixed functions. **Utility:** original usefulness/preservation guards with the complete quality and cost profiles. **Promotion:** not assessed.

The two datasets have separate fitted functions. Conditional intervals do not cover new fits, new query draws, simultaneous comparisons or cross-dataset transfer. The prior one-million movement/fidelity and request costs still apply to the same functions; no new four-million teacher-coordinate fidelity is claimed. Missing or cost-limited comparisons remain unresolved.
