# Does training-only loss calibration preserve local map detail?

[Prospective design](chart-scaled-objective-plan.md) · [Coordinate weighting and depth](chart-resolution-depth.md) · [Population stress](chart-population.md) · [Synthesis](window-synthesis.md)

H43 changes only the ordering-loss coefficient from H41. Each weight is fixed before updates using the existing training-only H25/constant crossover diagnostic, multiplied by0.1. Exact function, initial tensors, labels, normalization, query and pair RNGs, pair banks, update count and optimizer recipe stay fixed. It starts from the original initialization. No query quality or H41 candidate predictions enter the numeric formula.

The primary comparison remains new-minus-H25 with the original usefulness and teacher-preservation guards. New-minus-H41 is a secondary mechanism comparison without a new gate. This is one changed hypothesis after exposed development findings, with no subsequent coefficient sweep. Three inputs per query make H25 an unequal-compute control.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-scaled-objective-v1.json). Full new bounds: **1.239 GPU-stage hours, 8.228 CPU-core hours, 0.135 GiB**. [Actual and inherited costs](resource-accounting.md). Exact existing pair banks are reused; independent CPU evaluation and GPU work retain their resource checks.

## OpenAlex

**Fixed ordering coefficient:** 2.29882126284e-05. [Training-only scaling rule](chart-scaled-objective-plan.md).

**Training target bank:** 737,856 existing teacher rows and 1,475,712 selected pairs; 0 zero-radius rows and 0 cutoff-tie expansions. All16×32 exhaustive neighbor/radius witnesses pass. [Exact banks, group identities and parent statistics](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-scaled-objective-v1/pair-targets.json).

All 16,384 updates completed with exact H25 initialization and baseline replay. Full training MSE, weighted by original row counts: **0.030037 baseline → 0.052394 candidate**. [Curves, final model and state](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-scaled-objective-v1/scaled/fit-d3.json).

| Function on all fixed training pairs | BCE, equal mean over parents | Positive closer, equal mean over parents |
|---|---:|---:|
| H25 | 4239.771805 | 53.108% |
| Candidate | 155.254790 | 54.488% |

These diagnostics evaluate both stored pairs using public native coordinates in float64. The optimized minibatch loss uses float32 and one sampled pair per query. Pair ordering is not a full training top15-retention measure; teacher ties and per-parent results remain in the fit record.

| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [H25 baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/d3-profile.json) | 1.784 | 16.725 | 46.549 | 80.762 | 65.866 |
| [H41 unscaled](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-neighbor-objective-v1/neighborhood/d3-profile.json) | 1.191 | 12.656 | 40.690 | 85.352 | 65.866 |
| [Calibrated candidate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-scaled-objective-v1/scaled/d3-profile.json) | 1.569 | 15.397 | 44.967 | 83.301 | 65.866 |

The complete six-budget/tail/coverage/inverse/source-excess/density/collision/owner-boundary profiles are linked above. Visible windows and eligible reference counts stay fixed.

| Candidate minus control | B15, pp [95% CI] | B250 | B2000 | Original guards |
|---|---|---|---|---|
| scaled_minus_baseline | -0.215 [-0.482, +0.065] | -1.328 [-2.103, -0.521] | -1.582 [-2.298, -0.840] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| scaled_minus_teacher | -5.456 [-6.074, -4.844] | -17.005 [-18.294, -15.631] | -6.673 [-7.617, -5.690] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| scaled_minus_unscaled | +0.378 [+0.098, +0.677] | +2.741 [+1.855, +3.633] | +4.277 [+3.340, +5.208] |  |

[All contrasts, teacher fidelity and conditional radius cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-scaled-objective-v1/contrasts.json). Scientific status **complete**.

| Function | Mean query MSE | Teacher top15 retention, % | Median error / teacher15 radius |
|---|---:|---:|---:|
| baseline | 0.067859 | 2.005 | 6.532 |
| scaled | 0.073796 | 1.947 | 7.169 |

[Full overview, neighboring-parent and teacher movement profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-scaled-objective-v1/scaled/movement.json).

| Function | Request rows | Whole request median, ms | Local operation median, ms |
|---|---:|---:|---:|
| teacher | 1 | 68.029 | 15.325 |
| baseline | 1 | 54.779 | 1.447 |
| scaled | 1 | 54.550 | 1.475 |
| teacher | 1024 | 354.243 | 289.745 |
| baseline | 1024 | 65.992 | 1.686 |
| scaled | 1024 | 65.552 | 1.736 |

[All timings, cold scope, memory and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-scaled-objective-v1/performance.json). Pair banks are training-only; source/PCA, overview lookup, routing and local placement are included. Encoding, coordinate-index lookup, updates, rendering and network are separate.

## MONET

**Fixed ordering coefficient:** 4.90485567115e-07. [Training-only scaling rule](chart-scaled-objective-plan.md).

**Training target bank:** 737,856 existing teacher rows and 1,475,712 selected pairs; 0 zero-radius rows and 34 cutoff-tie expansions. All16×32 exhaustive neighbor/radius witnesses pass. [Exact banks, group identities and parent statistics](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-scaled-objective-v1/pair-targets.json).

All 16,384 updates completed with exact H25 initialization and baseline replay. Full training MSE, weighted by original row counts: **0.024061 baseline → 0.054604 candidate**. [Curves, final model and state](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-scaled-objective-v1/scaled/fit-d3.json).

| Function on all fixed training pairs | BCE, equal mean over parents | Positive closer, equal mean over parents |
|---|---:|---:|
| H25 | 199834.516250 | 53.281% |
| Candidate | 15501.352338 | 55.995% |

These diagnostics evaluate both stored pairs using public native coordinates in float64. The optimized minibatch loss uses float32 and one sampled pair per query. Pair ordering is not a full training top15-retention measure; teacher ties and per-parent results remain in the fit record.

| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [H25 baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/d3-profile.json) | 4.954 | 39.635 | 68.073 | 61.230 | 75.124 |
| [H41 unscaled](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-neighbor-objective-v1/neighborhood/d3-profile.json) | 3.965 | 29.661 | 59.525 | 67.285 | 75.124 |
| [Calibrated candidate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-scaled-objective-v1/scaled/d3-profile.json) | 4.870 | 37.012 | 66.419 | 62.988 | 75.124 |

The complete six-budget/tail/coverage/inverse/source-excess/density/collision/owner-boundary profiles are linked above. Visible windows and eligible reference counts stay fixed.

| Candidate minus control | B15, pp [95% CI] | B250 | B2000 | Original guards |
|---|---|---|---|---|
| scaled_minus_baseline | -0.085 [-0.625, +0.417] | -2.624 [-3.763, -1.589] | -1.654 [-2.337, -1.035] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| scaled_minus_teacher | -9.896 [-10.729, -9.043] | -20.423 [-21.856, -18.984] | -4.896 [-5.833, -4.010] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |
| scaled_minus_unscaled | +0.905 [+0.339, +1.439] | +7.350 [+5.827, +8.809] | +6.895 [+5.762, +7.988] |  |

[All contrasts, teacher fidelity and conditional radius cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-scaled-objective-v1/contrasts.json). Scientific status **complete**.

| Function | Mean query MSE | Teacher top15 retention, % | Median error / teacher15 radius |
|---|---:|---:|---:|
| baseline | 0.053971 | 4.401 | 23.913 |
| scaled | 0.065861 | 4.219 | 32.995 |

[Full overview, neighboring-parent and teacher movement profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-scaled-objective-v1/scaled/movement.json).

| Function | Request rows | Whole request median, ms | Local operation median, ms |
|---|---:|---:|---:|
| teacher | 1 | 170.504 | 22.537 |
| baseline | 1 | 168.631 | 1.598 |
| scaled | 1 | 152.933 | 1.552 |
| teacher | 1024 | 479.184 | 298.710 |
| baseline | 1024 | 175.925 | 1.971 |
| scaled | 1024 | 174.557 | 1.744 |

[All timings, cold scope, memory and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-scaled-objective-v1/performance.json). Pair banks are training-only; source/PCA, overview lookup, routing and local placement are included. Encoding, coordinate-index lookup, updates, rendering and network are separate.

![Training-calibrated ordering loss](figures/chart-scaled-objective-v1.svg)

**Artifact availability:** closed optimizer checkpoints and reproducible full reference-coordinate caches were retired after all consumers closed. Final models, normalization, labels, pair banks, both exact RNG states, query coordinates, profiles, curves, tensor hashes and costs remain. Immediate optimizer continuation is unavailable. [Retention ledger](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/retentions/closed-scaled-state-v1/complete.json) · [Storage history](closed-chart-retirement.md).

**Validity:** qualified implementation, exact roles and exhaustive ranks. **Mechanism:** one changed loss scale at fixed H41 function, constraints, random streams and computation. **Utility:** original improvement/preservation guards plus full movement/cost profiles. **Promotion:** not assessed.

Intervals condition on fixed fits and exposed development families. No seed/draw replication, confirmation or coefficient sweep was performed. An invalid or cost-limited comparison stays unresolved; a failed gate does not reject neighborhood-preserving objectives as a family.
