# Does direct neighbor ordering preserve learned map detail?

[Prospective design](chart-neighbor-objective-plan.md) · [Coordinate weighting and depth](chart-resolution-depth.md) · [Population stress](chart-population.md) · [Synthesis](window-synthesis.md)

H41 keeps H25’s function, exact initialization, labels, normalization, query draws and update count. It adds a direct ordering loss between a nearby positive and a nearby negative in the existing teacher coordinates. The coefficient is fixed at0.01, with two fixed ID-selected training pairs per query and a separate pair-choice RNG. This tests one objective/supervision recipe. Additional pair inputs change computation and exposure; equal query updates are not equal FLOPs or identical total input exposure.

A positive comes from the teacher’s first15 self-excluded neighbors; a negative comes from ranks16–64 in the same parent. Temperature uses that training point’s15th-neighbor radius with a registered floor. Both teacher probabilities and student logits concern native3D distance ordering. The original coordinate MSE remains. These constraints derive from existing teacher labels; they introduce no new source graph or dataset.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-neighbor-objective-v1.json). Full new bounds: **1.239 GPU-stage hours, 8.628 CPU-core hours, 0.187 GiB**. [Actual and inherited costs](resource-accounting.md). The explicit target-wave barrier protects the small storage margin; later CPU evaluation and GPU work remain independent.

**Artifact availability:** H41 final weights, normalization, pair banks, query arrays and results remain available. Completed consumers allowed retirement of optimizer containers and reproducible1M reference arrays. Both query and pair RNG states were retained exactly; immediate Adam continuation requires reconstruction. [Retirement ledger](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/retentions/closed-neighbor-state-v1/complete.json).

## OpenAlex

**Training target bank:** 737,856 existing teacher rows and 1,475,712 selected pairs; 0 zero-radius rows and 0 cutoff-tie expansions. All16×32 exhaustive neighbor/radius witnesses pass. [Exact banks, group identities and parent statistics](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-neighbor-objective-v1/pair-targets.json).

All 16,384 updates completed with exact H25 initialization and baseline replay. Full training MSE, weighted by original row counts: **0.030037 baseline → 0.349335 candidate**. [Curves, final model and state](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-neighbor-objective-v1/neighborhood/fit-d3.json).

| Function on all fixed training pairs | BCE, equal mean over parents | Positive closer, equal mean over parents |
|---|---:|---:|
| H25 | 4239.771805 | 53.108% |
| Candidate | 13.945099 | 57.221% |

These diagnostics evaluate both stored pairs using public native coordinates in float64. The optimized minibatch loss uses float32 and one sampled pair per query. Pair ordering is not a full training top15-retention measure; teacher ties and per-parent results remain in the fit record.

| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [H25 baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/d3-profile.json) | 1.784 | 16.725 | 46.549 | 80.762 | 65.866 |
| [Local-order candidate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-neighbor-objective-v1/neighborhood/d3-profile.json) | 1.191 | 12.656 | 40.690 | 85.352 | 65.866 |

The complete six-budget/tail/coverage/inverse/source-excess/density/collision/owner-boundary profiles are linked above. Visible windows and eligible reference counts stay fixed.

| Candidate minus control | B15, pp [95% CI] | B250 | B2000 | Original guards |
|---|---|---|---|---|
| neighborhood_minus_baseline | -0.592 [-0.905, -0.306] | -4.069 [-5.085, -3.118] | -5.859 [-6.927, -4.883] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| neighborhood_minus_teacher | -5.833 [-6.419, -5.228] | -19.746 [-21.087, -18.365] | -10.951 [-12.110, -9.837] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

[All contrasts, teacher fidelity and conditional radius cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-neighbor-objective-v1/contrasts.json). Scientific status **complete**.

| Function | Mean query MSE | Teacher top15 retention, % | Median error / teacher15 radius |
|---|---:|---:|---:|
| baseline | 0.067859 | 2.005 | 6.532 |
| neighborhood | 0.370413 | 1.471 | 19.254 |

[Full overview, neighboring-parent and teacher movement profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-neighbor-objective-v1/neighborhood/movement.json).

| Function | Request rows | Whole request median, ms | Local operation median, ms |
|---|---:|---:|---:|
| teacher | 1 | 71.190 | 16.093 |
| baseline | 1 | 55.854 | 1.463 |
| neighborhood | 1 | 55.596 | 1.441 |
| teacher | 1024 | 359.449 | 292.534 |
| baseline | 1024 | 68.600 | 1.724 |
| neighborhood | 1024 | 68.896 | 1.728 |

[All timings, cold scope, memory and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-neighbor-objective-v1/performance.json). Pair banks are training-only; source/PCA, overview lookup, routing and local placement are included. Encoding, coordinate-index lookup, updates, rendering and network are separate.

## MONET

**Training target bank:** 737,856 existing teacher rows and 1,475,712 selected pairs; 0 zero-radius rows and 34 cutoff-tie expansions. All16×32 exhaustive neighbor/radius witnesses pass. [Exact banks, group identities and parent statistics](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-neighbor-objective-v1/pair-targets.json).

All 16,384 updates completed with exact H25 initialization and baseline replay. Full training MSE, weighted by original row counts: **0.024061 baseline → 0.872191 candidate**. [Curves, final model and state](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-neighbor-objective-v1/neighborhood/fit-d3.json).

| Function on all fixed training pairs | BCE, equal mean over parents | Positive closer, equal mean over parents |
|---|---:|---:|
| H25 | 199834.516250 | 53.281% |
| Candidate | 3.591389 | 57.905% |

These diagnostics evaluate both stored pairs using public native coordinates in float64. The optimized minibatch loss uses float32 and one sampled pair per query. Pair ordering is not a full training top15-retention measure; teacher ties and per-parent results remain in the fit record.

| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [H25 baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/d3-profile.json) | 4.954 | 39.635 | 68.073 | 61.230 | 75.124 |
| [Local-order candidate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-neighbor-objective-v1/neighborhood/d3-profile.json) | 3.965 | 29.661 | 59.525 | 67.285 | 75.124 |

The complete six-budget/tail/coverage/inverse/source-excess/density/collision/owner-boundary profiles are linked above. Visible windows and eligible reference counts stay fixed.

| Candidate minus control | B15, pp [95% CI] | B250 | B2000 | Original guards |
|---|---|---|---|---|
| neighborhood_minus_baseline | -0.990 [-1.608, -0.403] | -9.974 [-11.491, -8.496] | -8.548 [-9.766, -7.318] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| neighborhood_minus_teacher | -10.801 [-11.667, -9.889] | -27.773 [-29.479, -26.048] | -11.790 [-13.119, -10.469] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

[All contrasts, teacher fidelity and conditional radius cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-neighbor-objective-v1/contrasts.json). Scientific status **complete**.

| Function | Mean query MSE | Teacher top15 retention, % | Median error / teacher15 radius |
|---|---:|---:|---:|
| baseline | 0.053971 | 4.401 | 23.913 |
| neighborhood | 0.877948 | 3.092 | 202.303 |

[Full overview, neighboring-parent and teacher movement profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-neighbor-objective-v1/neighborhood/movement.json).

| Function | Request rows | Whole request median, ms | Local operation median, ms |
|---|---:|---:|---:|
| teacher | 1 | 166.297 | 22.045 |
| baseline | 1 | 144.956 | 1.442 |
| neighborhood | 1 | 145.001 | 1.433 |
| teacher | 1024 | 496.960 | 290.247 |
| baseline | 1024 | 168.874 | 1.618 |
| neighborhood | 1024 | 168.925 | 1.724 |

[All timings, cold scope, memory and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-neighbor-objective-v1/performance.json). Pair banks are training-only; source/PCA, overview lookup, routing and local placement are included. Encoding, coordinate-index lookup, updates, rendering and network are separate.

**Validity:** qualified implementation, exact roles and exhaustive ranks. **Mechanism:** direct local ordering at fixed function and query-update recipe, with extra constraints and compute. **Utility:** original improvement/preservation guards plus full movement/cost profiles. **Promotion:** not assessed.

Intervals condition on fixed fits and exposed development families. No seed/draw replication, confirmation or coefficient sweep was performed. An invalid or cost-limited comparison stays unresolved; a failed gate does not reject neighborhood-preserving objectives as a family.
