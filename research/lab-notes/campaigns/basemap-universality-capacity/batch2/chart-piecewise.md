# Smaller learned pieces inside the same visible map

[Design](chart-piecewise-plan.md) · [Objective and depth controls](chart-resolution-depth.md) · [Scientific synthesis](window-synthesis.md)

H39 compares the completed H25 function with four smaller routed functions inside each unchanged parent chart. The teacher coordinates, 16 visible charts, reference eligibility, supervision, parent normalization and sampling stay fixed. The existing 64-leaf overview tree selects the new internal functions. This separates function allocation from the source-coverage loss caused by displaying more windows.

| Function allocation | Per-head architecture | Total parameters |
|---|---|---:|
| H25: 16 parent heads | 768→128→128→3 | 1,845,296 |
| H39: 64 internal heads | 768→36→36→3 | 1,864,128 |

The candidate has 1.02054% more parameters and a different shape-specific initialization. It is one allocation intervention, not an exactly parameter-matched factorial or evidence of sharing across learned scales. All 737,856 labels, 16,384 updates and 256 sampled rows per original parent are unchanged. Padding and routing change computation; the loss gathers predictions back into the original sample order before calculating the original parent MSE.

[Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-piecewise-v1.json). Full new bounds: **1.822 GPU-stage hours, 11.344 CPU-core hours, 0.147 GiB**. [Actual charges and inherited costs](resource-accounting.md).

**Artifact availability:** after H39 and H40 closed, the original optimizer containers and repeatable1M reference arrays were retired. Every final model, normalization, query/sibling/subhead array and scientific profile remains; immediate optimizer continuation is unavailable. [Exact retention ledger](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/retentions/closed-chart-controls-v1/complete.json) · [Availability policy](closed-chart-retirement.md).

## OpenAlex

All 16,384 updates completed. Unweighted training MSE, weighted by original row counts: **0.030037 H25 → 0.033654 candidate**. The full original H25 training summary replayed exactly. [Training curves, parent/subhead errors, sampling group identities and final state](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-piecewise-v1/piecewise/fit-d3.json).

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [H25 baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/d3-profile.json) | 1.784 | 16.725 | 46.549 | 80.762 | 65.866 |
| [Piecewise candidate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-piecewise-v1/piecewise/d3-profile.json) | 1.589 | 15.645 | 43.529 | 83.105 | 65.866 |

All six budgets, tails, source excess, density/collisions, inverse reachability and owner/boundary cohorts remain in the linked profiles. Source coverage is required to match exactly; the internal function split does not exclude any previously eligible reference.

| Candidate minus control | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| piecewise_minus_baseline | -0.195 [-0.514, +0.124] | -1.081 [-1.908, -0.228] | -3.021 [-3.900, -2.207] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| piecewise_minus_teacher | -5.436 [-6.029, -4.837] | -16.758 [-18.021, -15.469] | -8.112 [-9.134, -7.090] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

Scientific status **complete**. [Paired source-quality changes and teacher fidelity](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-piecewise-v1/contrasts.json).

| Function | Mean query MSE | Teacher top15 retention, % | Median error / teacher15 radius |
|---|---:|---:|---:|
| baseline | 0.067859 | 2.005 | 6.532 |
| piecewise | 0.092018 | 1.842 | 7.129 |
**Internal subhead disagreement:** mean native displacement **1.30777 [1.21512, 1.40354]**; median displacement / teacher15 radius **10.397**. The old single parent function has no internal head switch. [All parent cohorts, tails, query identities and zero-radius counts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-piecewise-v1/internal-seams.json).

This sends the same point through its immediate sibling leaf in the same parent coordinate frame. It may extrapolate outside that head’s training region; it does not measure an observed navigation jump or prove continuous seams. No new seam gate was added.

[Overview, neighboring-parent and teacher movement profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-piecewise-v1/piecewise/movement.json). The neighboring-parent counterfactual follows that parent’s two frozen child cuts; frames are inherited from teacher training.

| Function | Request rows | Whole request median, ms | Local operation median, ms |
|---|---:|---:|---:|
| teacher | 1 | 78.478 | 15.683 |
| baseline | 1 | 58.830 | 1.471 |
| piecewise | 1 | 58.102 | 2.995 |
| teacher | 1024 | 364.682 | 292.968 |
| baseline | 1024 | 69.231 | 1.681 |
| piecewise | 1024 | 73.576 | 6.482 |

[All ordered timings, cold-start scope, router/model bytes and memory](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-piecewise-v1/performance.json). These costs include source/PCA, overview lookup and the candidate’s extra child routing. Encoding, static coordinate lookup, updates, rendering and network are separate.

## MONET

All 16,384 updates completed. Unweighted training MSE, weighted by original row counts: **0.024061 H25 → 0.029307 candidate**. The full original H25 training summary replayed exactly. [Training curves, parent/subhead errors, sampling group identities and final state](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-piecewise-v1/piecewise/fit-d3.json).

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [H25 baseline](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/d3-profile.json) | 4.954 | 39.635 | 68.073 | 61.230 | 75.124 |
| [Piecewise candidate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-piecewise-v1/piecewise/d3-profile.json) | 4.727 | 37.930 | 65.690 | 62.793 | 75.124 |

All six budgets, tails, source excess, density/collisions, inverse reachability and owner/boundary cohorts remain in the linked profiles. Source coverage is required to match exactly; the internal function split does not exclude any previously eligible reference.

| Candidate minus control | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| piecewise_minus_baseline | -0.228 [-0.755, +0.260] | -1.706 [-2.962, -0.579] | -2.383 [-3.105, -1.680] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| piecewise_minus_teacher | -10.039 [-10.924, -9.141] | -19.505 [-21.029, -17.988] | -5.625 [-6.634, -4.713] | B15_noninferiority: not passed, B2000_noninferiority: not passed, B250_noninferiority: not passed, zero_B15_guard: not passed |

Scientific status **complete**. [Paired source-quality changes and teacher fidelity](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-piecewise-v1/contrasts.json).

| Function | Mean query MSE | Teacher top15 retention, % | Median error / teacher15 radius |
|---|---:|---:|---:|
| baseline | 0.053971 | 4.401 | 23.913 |
| piecewise | 0.083759 | 4.023 | 24.501 |
**Internal subhead disagreement:** mean native displacement **2.69978 [2.55494, 2.85217]**; median displacement / teacher15 radius **98.693**. The old single parent function has no internal head switch. [All parent cohorts, tails, query identities and zero-radius counts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-piecewise-v1/internal-seams.json).

This sends the same point through its immediate sibling leaf in the same parent coordinate frame. It may extrapolate outside that head’s training region; it does not measure an observed navigation jump or prove continuous seams. No new seam gate was added.

[Overview, neighboring-parent and teacher movement profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-piecewise-v1/piecewise/movement.json). The neighboring-parent counterfactual follows that parent’s two frozen child cuts; frames are inherited from teacher training.

| Function | Request rows | Whole request median, ms | Local operation median, ms |
|---|---:|---:|---:|
| teacher | 1 | 170.279 | 22.117 |
| baseline | 1 | 145.511 | 1.428 |
| piecewise | 1 | 151.036 | 2.979 |
| teacher | 1024 | 447.983 | 278.485 |
| baseline | 1024 | 186.309 | 1.790 |
| piecewise | 1024 | 184.233 | 6.448 |

[All ordered timings, cold-start scope, router/model bytes and memory](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-piecewise-v1/performance.json). These costs include source/PCA, overview lookup and the candidate’s extra child routing. Encoding, static coordinate lookup, updates, rendering and network are separate.

**Validity:** numerical, identity and dense-rank checks precede comparison. **Mechanism:** local function allocation at fixed visible coverage and supervision. **Utility:** the original improvement/preservation guards plus the complete movement/cost profile. **Promotion:** not assessed.

Intervals condition on fixed fits and exposed development families. No query/draw replication, confirmation, new relationship graph or dataset was added. Missing and cost-limited cells remain unresolved; a failed guard does not reject piecewise maps as a family.
