# Can local resolution or depth improve a learned chart?

[Design and stopping rules](chart-resolution-depth-plan.md) · [Existing supervision control](chart-supervision.md) · [Synthesis](window-synthesis.md)

H37 tests two independent changes to the same learned native 3D placement function. One weights coordinate errors by a fixed training-only teacher-neighbor radius. The other adds a hidden layer while keeping the parameter count within 0.115% of the baseline. Both use the same 737,856 existing teacher labels, normalization, 16,384 updates, sampling rule and fixed overview.

The two new arms share the completed H25 baseline. They do not form a full objective-by-depth factorial. These are sixteen independent chart functions, with no learned sharing across scales. A failed resolution-weight construction does not block the depth fit.

**Continuation-state availability:** after all H37/H40 consumers closed, the final optimizer containers were retired; inference weights, normalization, RNG arrays, tensor hashes, targets and all results remain. Immediate optimizer continuation is unavailable. [Exact retention ledger](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/retentions/closed-chart-controls-v1/complete.json).

![Depth gains and density-weighting tradeoff](figures/chart-resolution-depth-v1.svg)

[Figure sources and values](figures/chart-resolution-depth-v1.sources.json). Top intervals are paired; bottom cohort intervals are marginal descriptive summaries.

[Frozen scientific registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-resolution-depth-v1.json). New full bounds: **2.000 GPU-stage hours, 14.300 CPU-core hours, 0.279 GiB**. [Measured accounting](resource-accounting.md).

The resolution arm keeps the baseline’s exact initial tensors. Its inverse squared-radius weights are clipped before per-window mean normalization; the final normalized range is reported below. The deeper arm changes layer shape and initialization under the same fixed rule; equal updates are not equal compute. No hyperparameter sweep or outcome-based model selection is used.

## OpenAlex

Training weight construction completed over 737,856 rows. Zero-radius fraction 0.000%; low/high clipping fractions before mean normalization 2.368% / 8.468%. [All window distributions, effective weighted counts and dense radius witnesses](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/weights.json).

| Cell | Fit state | Parameters | Mean unweighted training MSE |
|---|---|---:|---:|
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/fit-d3.json) | Complete | 1,845,296 | 0.030037 |
| [resolution](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/resolution/fit-d3.json) | Complete | 1,845,296 | 0.060562 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/depth/fit-d3.json) | Complete | 1,847,408 | 0.018316 |

Training error uses the fixed training role and is not an unseen-quality estimate. New fits also retain weighted errors for both baseline and candidate, full curves, initial tensor hashes and final model/optimizer/RNG state.

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/d3-profile.json) | 1.784 | 16.725 | 46.549 | 80.762 | 65.866 |
| [resolution](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/resolution/d3-profile.json) | 1.634 | 15.592 | 44.323 | 82.422 | 65.866 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/depth/d3-profile.json) | 2.259 | 20.456 | 48.548 | 75.781 | 65.866 |

All six budgets, tails, coverage, inverse reachability, source excess, density/collisions and boundary/owner cohorts remain in the linked profiles.

| Matched change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| resolution_minus_baseline | -0.150 [-0.430, +0.143] | -1.133 [-1.966, -0.254] | -2.227 [-2.988, -1.458] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| resolution_minus_teacher | -5.391 [-5.996, -4.791] | -16.810 [-18.008, -15.501] | -7.318 [-8.268, -6.321] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| depth_minus_baseline | +0.475 [+0.156, +0.775] | +3.730 [+2.904, +4.577] | +1.999 [+1.334, +2.650] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| depth_minus_teacher | -4.766 [-5.352, -4.193] | -11.947 [-13.086, -10.762] | -3.092 [-3.874, -2.344] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

Scientific status **complete**. [All paired cohorts and fidelity diagnostics](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/contrasts.json).

| Cell | Teacher top15 retention, % | Mean normalized query MSE | Median error / teacher15 radius |
|---|---:|---:|---:|
| baseline | 2.005 | 0.067859 | 6.532 |
| resolution | 1.719 | 0.077256 | 7.190 |
| depth | 2.767 | 0.059014 | 4.762 |

Teacher-radius quartiles are descriptive evaluation cohorts. Zero teacher radii are excluded only from radius-normalized diagnostics and counted explicitly. Conditional family intervals do not measure fit variation.

| Teacher-radius cohort | Cell | Normalized MSE [95% CI] | Teacher top15 retention, % [95% CI] |
|---|---|---|---|
| Densest quarter | baseline | 0.07004 [0.04478, 0.10353] | 3.021 [2.318, 3.802] |
| Densest quarter | resolution | 0.04937 [0.02997, 0.07449] | 3.594 [2.734, 4.557] |
| Densest quarter | depth | 0.04450 [0.01727, 0.08385] | 4.635 [3.880, 5.443] |
| Sparsest quarter | baseline | 0.07992 [0.06359, 0.09823] | 1.641 [1.198, 2.109] |
| Sparsest quarter | resolution | 0.10506 [0.08460, 0.12903] | 0.573 [0.365, 0.833] |
| Sparsest quarter | depth | 0.08989 [0.06714, 0.11566] | 1.771 [1.328, 2.240] |

These are per-cell cohort intervals, not paired tests of cohort differences. The cohorts use the fixed teacher map radius; they are not natural semantic rarity groups. Interior quartiles and every owner remain in the linked diagnostics.

[resolution: overview/sibling/teacher disagreement, intervals and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/resolution/movement.json).

[depth: overview/sibling/teacher disagreement, intervals and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/depth/movement.json).

| Cell | Request rows | Whole request median, ms | Local operation median, ms |
|---|---:|---:|---:|
| teacher | 1 | 70.247 | 15.223 |
| baseline | 1 | 56.689 | 1.440 |
| resolution | 1 | 56.950 | 1.460 |
| depth | 1 | 57.405 | 1.487 |
| teacher | 1024 | 360.016 | 289.843 |
| baseline | 1024 | 69.453 | 1.693 |
| resolution | 1024 | 69.309 | 1.746 |
| depth | 1024 | 68.997 | 1.777 |

[All raw timings, batches, cold-start scope, model sizes and memory](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-resolution-depth-v1/performance.json). Three ordered host measurements, not production latency tails. Encoding, static index queries, rendering and network remain separate.

## MONET

Training weight construction completed over 737,856 rows. Zero-radius fraction 0.000%; low/high clipping fractions before mean normalization 13.785% / 17.457%. [All window distributions, effective weighted counts and dense radius witnesses](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/weights.json).

| Cell | Fit state | Parameters | Mean unweighted training MSE |
|---|---|---:|---:|
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/fit-d3.json) | Complete | 1,845,296 | 0.024061 |
| [resolution](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/resolution/fit-d3.json) | Complete | 1,845,296 | 0.076843 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/depth/fit-d3.json) | Complete | 1,847,408 | 0.011665 |

Training error uses the fixed training role and is not an unseen-quality estimate. New fits also retain weighted errors for both baseline and candidate, full curves, initial tensor hashes and final model/optimizer/RNG state.

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/d3-profile.json) | 4.954 | 39.635 | 68.073 | 61.230 | 75.124 |
| [resolution](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/resolution/d3-profile.json) | 4.460 | 35.788 | 64.531 | 66.016 | 75.124 |
| [depth](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/depth/d3-profile.json) | 5.736 | 43.594 | 68.770 | 55.469 | 75.124 |

All six budgets, tails, coverage, inverse reachability, source excess, density/collisions and boundary/owner cohorts remain in the linked profiles.

| Matched change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| resolution_minus_baseline | -0.495 [-0.977, -0.007] | -3.848 [-5.111, -2.682] | -3.542 [-4.479, -2.676] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| resolution_minus_teacher | -10.306 [-11.120, -9.466] | -21.647 [-23.132, -20.143] | -6.784 [-7.871, -5.775] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| depth_minus_baseline | +0.781 [+0.306, +1.302] | +3.958 [+2.910, +4.987] | +0.697 [+0.228, +1.191] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| depth_minus_teacher | -9.030 [-9.824, -8.177] | -13.841 [-15.130, -12.474] | -2.546 [-3.347, -1.816] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

Scientific status **complete**. [All paired cohorts and fidelity diagnostics](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/contrasts.json).

| Cell | Teacher top15 retention, % | Mean normalized query MSE | Median error / teacher15 radius |
|---|---:|---:|---:|
| baseline | 4.401 | 0.053971 | 23.913 |
| resolution | 3.913 | 0.087647 | 38.666 |
| depth | 5.638 | 0.050490 | 14.654 |

Teacher-radius quartiles are descriptive evaluation cohorts. Zero teacher radii are excluded only from radius-normalized diagnostics and counted explicitly. Conditional family intervals do not measure fit variation.

| Teacher-radius cohort | Cell | Normalized MSE [95% CI] | Teacher top15 retention, % [95% CI] |
|---|---|---|---|
| Densest quarter | baseline | 0.03284 [0.02220, 0.04655] | 8.568 [7.214, 10.000] |
| Densest quarter | resolution | 0.01868 [0.01306, 0.02497] | 9.453 [8.125, 10.833] |
| Densest quarter | depth | 0.02776 [0.00841, 0.05791] | 9.427 [8.073, 10.859] |
| Sparsest quarter | baseline | 0.08741 [0.06990, 0.10527] | 2.448 [1.875, 3.073] |
| Sparsest quarter | resolution | 0.16751 [0.13608, 0.20009] | 0.938 [0.625, 1.276] |
| Sparsest quarter | depth | 0.09197 [0.06834, 0.11692] | 3.307 [2.448, 4.219] |

These are per-cell cohort intervals, not paired tests of cohort differences. The cohorts use the fixed teacher map radius; they are not natural semantic rarity groups. Interior quartiles and every owner remain in the linked diagnostics.

[resolution: overview/sibling/teacher disagreement, intervals and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/resolution/movement.json).

[depth: overview/sibling/teacher disagreement, intervals and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/depth/movement.json).

| Cell | Request rows | Whole request median, ms | Local operation median, ms |
|---|---:|---:|---:|
| teacher | 1 | 171.266 | 21.927 |
| baseline | 1 | 147.896 | 1.490 |
| resolution | 1 | 145.340 | 1.430 |
| depth | 1 | 148.755 | 1.486 |
| teacher | 1024 | 471.065 | 287.377 |
| baseline | 1024 | 171.560 | 1.676 |
| resolution | 1024 | 172.166 | 1.692 |
| depth | 1024 | 169.365 | 1.790 |

[All raw timings, batches, cold-start scope, model sizes and memory](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-resolution-depth-v1/performance.json). Three ordered host measurements, not production latency tails. Encoding, static index queries, rendering and network remain separate.

**Artifact availability:** the four completed reference-cache containers were retired after all consumers closed. All final model/Adam/RNG states, labels, profiles, contrasts, movement and cost records remain. Every query and sibling prediction is retained exactly in the [named retention ledger](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/retentions/closed-resolution-cache-v1/complete.json). Reconstructing full reference coordinates requires a new admitted execution; original serialized NPZ bytes are not promised. [Storage contract](closed-chart-retirement.md).

Validity, mechanism, utility and promotion are reported separately. No new confirmation or independent scientific replication is used. Missing or cost-limited cells remain unresolved. Current weights, profiles and model bytes must not be inferred from a historical failed attempt.
