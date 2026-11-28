# Does overlap help after matching arrival placement?

[Scientific plan](overlap-geometry-arrival-plan.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-overlap-geometry-arrival-v1.json) · [First context comparison](overlap-context.md) · [Resource accounting](resource-accounting.md)

One new attraction cell on unchanged overview geometry completes the expanded-context geometry-by-arrival comparison. Retained owner-chart barycenter and attraction profiles also allow overlap to be compared at the same placement rule. No map, graph, source role, optimizer step count or quality gate is retuned.

The initial shared-frame-union comparison changes several factors. After matching attraction, overlap can trade fine recovery for broader coverage. Geometry includes coordinate scale and optimization behavior; the same 32-step recipe does not establish equal convergence or scale. Context comparisons additionally change graph/negative pools, anchors, membership work and visible candidates, so they are system effects.

Full new bounds: 7.861 CPU-core hours, 1.022 GPU-stage hours and 0.170 GiB; no new fitting. Both datasets retain 262,144 references, 4,096 exposed development families and the original calibration role.

![Arrival-matched geometry and overlap effects](figures/overlap-matched-arrival.svg)

## OpenAlex

| Fixed map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Owner chart / barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/owner_bary.json) | 3.678 | 24.207 | 46.917 | 71.216 | 61.551 |
| [Owner chart / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/owner_attraction.json) | 5.887 | 31.938 | 48.597 | 58.887 | 61.551 |
| [Overview context / barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/context_root_bary.json) | 2.142 | 17.515 | 46.105 | 81.714 | 93.600 |
| [Overview context / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/attraction.json) | 3.241 | 25.470 | 56.434 | 73.535 | 93.600 |
| [Native context / barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/context_native_bary.json) | 2.487 | 17.749 | 46.362 | 79.419 | 93.600 |
| [Native context / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/context_native_attraction.json) | 4.484 | 30.527 | 58.838 | 66.064 | 93.600 |

Full profiles retain six budgets, absolute intervals, tails, unreachable inverse budgets, source excess, density and boundary/window cohorts. Baseline numerical sufficient statistics are reused exactly; only previously different boundary labels are standardized after identity checks.

| Matched change | B15, pp [95% CI] | B250 | B2000 | Original margins |
|---|---|---|---|---|
| geometry_at_barycenter | +0.345 [+0.192, +0.511] | +0.234 [-0.239, +0.733] | +0.257 [-0.417, +0.959] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| geometry_after_attraction | +1.243 [+1.037, +1.478] | +5.057 [+4.502, +5.575] | +2.404 [+1.756, +3.031] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| attraction_on_root | +1.099 [+0.939, +1.263] | +7.956 [+7.505, +8.381] | +10.329 [+9.771, +10.856] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| attraction_on_native | +1.997 [+1.795, +2.217] | +12.778 [+12.160, +13.368] | +12.476 [+11.927, +13.066] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| geometry_arrival_interaction | +0.898 [+0.684, +1.138] | +4.823 [+4.258, +5.392] | +2.147 [+1.525, +2.772] | Explanatory interaction |
| overlap_at_barycenter | -1.191 [-1.403, -0.978] | -6.458 [-7.113, -5.783] | -0.555 [-1.382, +0.234] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| overlap_after_attraction | -1.403 [-1.675, -1.126] | -1.411 [-2.134, -0.708] | +10.241 [+9.429, +11.095] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: not passed |
| overlap_arrival_interaction | -0.212 [-0.501, +0.065] | +5.047 [+4.380, +5.721] | +10.796 [+10.187, +11.419] | Explanatory interaction |

[Paired effects and all retained cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/contrasts.json). Conditional family intervals apply to these fixed maps and exposed queries, not fit/draw variability or simultaneous inference.

[Root-context movement evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/movement.json).

[Root-context performance evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-geometry-arrival-v1/performance.json).

Fresh worker to first point: 2.478s. Warm complete insertion includes every required context:

| Arrivals | Median, ms | Context memberships | Coordinate bytes |
|---|---|---|---|
| 1 | 147.368 | 4 | 40 |
| 32 | 445.044 | 172 | 1,632 |
| 256 | 456.961 | 1,366 | 12,976 |
| 1024 | 524.976 | 5,586 | 52,880 |

Ordered shared-host observations, not latency tails or causal speedups. Source/PCA and all lookups count; encoder, map-neighbor index, rendering and network do not. Prototype duplicated root-context arrays are disclosed in the artifact.

## MONET

| Fixed map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Owner chart / barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/owner_bary.json) | 15.168 | 56.147 | 69.333 | 37.256 | 73.885 |
| [Owner chart / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/owner_attraction.json) | 17.424 | 60.420 | 68.957 | 29.639 | 73.885 |
| [Overview context / barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/context_root_bary.json) | 14.261 | 54.521 | 74.020 | 41.211 | 94.430 |
| [Overview context / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/attraction.json) | 17.282 | 66.296 | 82.563 | 30.566 | 94.430 |
| [Native context / barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/context_native_bary.json) | 13.608 | 52.944 | 72.310 | 42.139 | 94.430 |
| [Native context / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/context_native_attraction.json) | 17.747 | 67.240 | 80.451 | 27.759 | 94.430 |

Full profiles retain six budgets, absolute intervals, tails, unreachable inverse budgets, source excess, density and boundary/window cohorts. Baseline numerical sufficient statistics are reused exactly; only previously different boundary labels are standardized after identity checks.

| Matched change | B15, pp [95% CI] | B250 | B2000 | Original margins |
|---|---|---|---|---|
| geometry_at_barycenter | -0.653 [-1.016, -0.251] | -1.577 [-2.272, -0.807] | -1.711 [-2.367, -1.019] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| geometry_after_attraction | +0.465 [+0.057, +0.848] | +0.944 [+0.309, +1.569] | -2.113 [-2.668, -1.528] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| attraction_on_root | +3.021 [+2.684, +3.377] | +11.774 [+11.087, +12.437] | +8.543 [+7.982, +9.141] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| attraction_on_native | +4.139 [+3.739, +4.523] | +14.295 [+13.542, +15.039] | +8.141 [+7.591, +8.672] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| geometry_arrival_interaction | +1.118 [+0.734, +1.480] | +2.521 [+1.756, +3.208] | -0.402 [-1.017, +0.176] | Explanatory interaction |
| overlap_at_barycenter | -1.559 [-2.005, -1.084] | -3.203 [-4.159, -2.290] | +2.977 [+2.085, +3.871] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: not passed |
| overlap_after_attraction | +0.324 [-0.137, +0.796] | +6.820 [+5.931, +7.704] | +11.494 [+10.640, +12.324] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| overlap_arrival_interaction | +1.883 [+1.434, +2.321] | +10.023 [+9.222, +10.850] | +8.517 [+7.930, +9.059] | Explanatory interaction |

[Paired effects and all retained cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/contrasts.json). Conditional family intervals apply to these fixed maps and exposed queries, not fit/draw variability or simultaneous inference.

[Root-context movement evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/movement.json).

[Root-context performance evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-geometry-arrival-v1/performance.json).

Fresh worker to first point: 8.288s. Warm complete insertion includes every required context:

| Arrivals | Median, ms | Context memberships | Coordinate bytes |
|---|---|---|---|
| 1 | 322.353 | 6 | 56 |
| 32 | 541.187 | 181 | 1,704 |
| 256 | 593.035 | 1,412 | 13,344 |
| 1024 | 655.262 | 5,535 | 52,472 |

Ordered shared-host observations, not latency tails or causal speedups. Source/PCA and all lookups count; encoder, map-neighbor index, rendering and network do not. Prototype duplicated root-context arrays are disclosed in the artifact.

Validity, mechanism, utility and promotion remain separate. No promotion is assessed. A broader-coverage gain with a fine-detail loss is a useful tradeoff, not a universally better map or a rejection of windows.
