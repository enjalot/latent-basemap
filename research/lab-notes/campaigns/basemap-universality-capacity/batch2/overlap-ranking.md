# Do adjacent windows improve actual map-neighbor recovery?

[Plan](overlap-ranking-proposal.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-overlap-ranking-v1.json) · [Coverage ceilings](overlap-coverage.md) · [Translation/seam tradeoffs](frame-translations.md) · [Resource accounting](resource-accounting.md)

This study keeps every point’s owner and coordinates fixed. It adds visibility into the nearest geometric adjacent window or every one-hop adjacent window, then ranks points by their actual distances in the named shared coordinate frame. Original aligned charts and existing overview-guarded translations supply two map versions. Owner-only and all-window profiles remain unchanged controls.

Both datasets use 262,144 clean references and the same 4,096 exposed H10/H11 development families. No source-target selector, coordinate refit, source reranking or query-dependent frame is introduced. Source targets retain their full mass when windows exclude them. Conditional family intervals are specific to these fixed maps and roles.

Full new bounds: 5.017 CPU-core hours, zero GPU hours and 0.090 GiB. Full enrolled admission forecast: 105.193/232 CPU-core hours before closeout reserve, 14.548/24 GPU-stage hours. All reserved storage plus closeout: 5.478/6 GiB.

Grouped exact-rank qualification: **passed**. [Full dense, tie, self-exclusion and query-order evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-overlap-ranking-qualification-v1.json). Real policy membership must also match H11 exactly; per-query coverage and candidate counts are checked against its retained ceiling.

## OpenAlex

| Frame / visibility | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |
|---|---|---|---|---|---|---|
| [aligned / owner](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-aligned_window.json) | 3.678 | 24.207 | 46.917 | 71.216 | 61.551 | 18,082 |
| [aligned / nearest_adjacent](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-ranking-v1/aligned_nearest_adjacent.json) | 3.675 | 24.196 | 46.917 | 71.265 | 78.618 | 35,572 |
| [aligned / adjacent_union](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-ranking-v1/aligned_adjacent_union.json) | 3.670 | 24.180 | 46.911 | 71.265 | 93.600 | 99,726 |
| [aligned / all](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-aligned_all.json) | 3.670 | 24.180 | 46.911 | 71.265 | 100.000 | 262,144 |
| [guarded / owner](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-guarded_window.json) | 3.678 | 24.207 | 46.917 | 71.216 | 61.551 | 18,082 |
| [guarded / nearest_adjacent](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-ranking-v1/guarded_nearest_adjacent.json) | 3.669 | 24.155 | 46.914 | 71.216 | 78.618 | 35,572 |
| [guarded / adjacent_union](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-ranking-v1/guarded_adjacent_union.json) | 3.662 | 24.121 | 46.888 | 71.240 | 93.600 | 99,726 |
| [guarded / all](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-guarded_all.json) | 3.662 | 24.121 | 46.888 | 71.240 | 100.000 | 262,144 |

Linked profiles retain all six budgets, confidence intervals, recovery tails, unreachable inverse budgets, source-distance excess, union density and boundary/window cohorts. Added candidate count describes payload, not measured rendering or serving latency.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory margins |
|---|---|---|---|---|
| aligned_nearest_adjacent_vs_owner | -0.003 [-0.008, +0.000] | -0.011 [-0.021, -0.003] | +0.000 [-0.005, +0.005] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| aligned_nearest_adjacent_vs_all | +0.005 [+0.000, +0.013] | +0.016 [+0.002, +0.037] | +0.007 [-0.002, +0.020] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| aligned_adjacent_union_vs_owner | -0.008 [-0.016, -0.002] | -0.028 [-0.050, -0.010] | -0.007 [-0.020, +0.003] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| aligned_adjacent_union_vs_all | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| aligned_union_vs_nearest | -0.005 [-0.013, +0.000] | -0.016 [-0.037, -0.002] | -0.007 [-0.020, +0.002] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_nearest_adjacent_vs_owner | -0.010 [-0.024, +0.000] | -0.052 [-0.088, -0.023] | -0.003 [-0.015, +0.008] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_nearest_adjacent_vs_all | +0.007 [+0.000, +0.016] | +0.034 [+0.016, +0.055] | +0.026 [-0.000, +0.054] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_adjacent_union_vs_owner | -0.016 [-0.033, -0.005] | -0.086 [-0.127, -0.052] | -0.029 [-0.059, -0.002] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_adjacent_union_vs_all | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_union_vs_nearest | -0.007 [-0.016, +0.000] | -0.034 [-0.055, -0.016] | -0.026 [-0.054, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_owner | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_nearest_adjacent | -0.007 [-0.021, +0.005] | -0.041 [-0.076, -0.011] | -0.003 [-0.015, +0.008] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_adjacent_union | -0.008 [-0.026, +0.007] | -0.059 [-0.103, -0.018] | -0.023 [-0.055, +0.010] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_all | -0.008 [-0.026, +0.007] | -0.059 [-0.103, -0.018] | -0.023 [-0.055, +0.010] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_membership_interaction_nearest_adjacent | -0.007 [-0.021, +0.005] | -0.041 [-0.076, -0.011] | -0.003 [-0.015, +0.008] | Explanatory interaction |
| frame_membership_interaction_adjacent_union | -0.008 [-0.026, +0.007] | -0.059 [-0.103, -0.018] | -0.023 [-0.055, +0.010] | Explanatory interaction |

[Complete paired effects and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-ranking-v1/contrasts.json). A failed margin limits the named frame and visibility policy at this population. It does not reject adjacent windows or shared layouts in general.

[Inherited frame movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/movement.json) and [complete point insertion costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/performance.json) remain separate evidence. This study adds no new movement or insertion pipeline. It does not establish continuous visual seams.

## MONET

| Frame / visibility | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |
|---|---|---|---|---|---|---|
| [aligned / owner](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-aligned_window.json) | 15.167 | 56.147 | 69.333 | 37.231 | 73.885 | 17,174 |
| [aligned / nearest_adjacent](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-ranking-v1/aligned_nearest_adjacent.json) | 15.167 | 56.147 | 69.333 | 37.231 | 84.798 | 34,267 |
| [aligned / adjacent_union](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-ranking-v1/aligned_adjacent_union.json) | 15.167 | 56.147 | 69.333 | 37.231 | 94.430 | 94,960 |
| [aligned / all](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-aligned_all.json) | 15.167 | 56.147 | 69.333 | 37.231 | 100.000 | 262,144 |
| [guarded / owner](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-guarded_window.json) | 15.167 | 56.147 | 69.333 | 37.231 | 73.885 | 17,174 |
| [guarded / nearest_adjacent](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-ranking-v1/guarded_nearest_adjacent.json) | 15.167 | 56.144 | 69.333 | 37.231 | 84.798 | 34,267 |
| [guarded / adjacent_union](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-ranking-v1/guarded_adjacent_union.json) | 15.167 | 56.134 | 69.333 | 37.231 | 94.430 | 94,960 |
| [guarded / all](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-guarded_all.json) | 15.167 | 56.134 | 69.333 | 37.231 | 100.000 | 262,144 |

Linked profiles retain all six budgets, confidence intervals, recovery tails, unreachable inverse budgets, source-distance excess, union density and boundary/window cohorts. Added candidate count describes payload, not measured rendering or serving latency.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory margins |
|---|---|---|---|---|
| aligned_nearest_adjacent_vs_owner | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| aligned_nearest_adjacent_vs_all | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| aligned_adjacent_union_vs_owner | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| aligned_adjacent_union_vs_all | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| aligned_union_vs_nearest | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_nearest_adjacent_vs_owner | +0.000 [+0.000, +0.000] | -0.003 [-0.010, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_nearest_adjacent_vs_all | +0.000 [+0.000, +0.000] | +0.010 [+0.000, +0.029] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_adjacent_union_vs_owner | +0.000 [+0.000, +0.000] | -0.013 [-0.036, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_adjacent_union_vs_all | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| guarded_union_vs_nearest | +0.000 [+0.000, +0.000] | -0.010 [-0.029, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_owner | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_nearest_adjacent | +0.000 [+0.000, +0.000] | -0.003 [-0.010, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_adjacent_union | +0.000 [+0.000, +0.000] | -0.013 [-0.036, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_all | +0.000 [+0.000, +0.000] | -0.013 [-0.036, +0.000] | +0.000 [+0.000, +0.000] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| frame_membership_interaction_nearest_adjacent | +0.000 [+0.000, +0.000] | -0.003 [-0.010, +0.000] | +0.000 [+0.000, +0.000] | Explanatory interaction |
| frame_membership_interaction_adjacent_union | +0.000 [+0.000, +0.000] | -0.013 [-0.036, +0.000] | +0.000 [+0.000, +0.000] | Explanatory interaction |

[Complete paired effects and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-ranking-v1/contrasts.json). A failed margin limits the named frame and visibility policy at this population. It does not reject adjacent windows or shared layouts in general.

[Inherited frame movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/movement.json) and [complete point insertion costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/performance.json) remain separate evidence. This study adds no new movement or insertion pipeline. It does not establish continuous visual seams.

[Registered gain/loss diagnostic](overlap-gain-loss.md) distinguishes distant newly visible targets from cancellation by extra competition. It changes no geometry or original quality gate.

Validity, mechanism, utility and promotion remain separate. Coverage gains alone cannot pass a recovery margin. New projections, larger populations or improved selectors require a new registered hypothesis; promotion is not assessed.
