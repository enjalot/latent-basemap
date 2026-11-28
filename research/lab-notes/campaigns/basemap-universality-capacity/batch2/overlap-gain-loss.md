# Why did added window coverage produce almost no recovery?

[Achieved overlap ranking](overlap-ranking.md) · [Frozen diagnostic registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-overlap-gain-loss-v1.json) · [Resource accounting](resource-accounting.md)

The parent experiment found much higher source-neighbor coverage with nearly unchanged B15/B250/B2000 recovery. This adaptive diagnostic separates newly visible target gains from losses on previously visible targets caused by extra competition. Their difference must reproduce every original per-query recall change, including fractional map ties. No points are reranked or refitted.

All four frame/visibility cells, both datasets and the same 4,096 exposed development families are retained. The three-stage bound is 0.450 CPU-core hours, zero GPU time and 0.03 GiB. The original quality margins remain unchanged; this diagnostic introduces no acceptance threshold.

![Ranks of newly visible source neighbors](figures/overlap-new-target-ranks.svg)

The red line is the existing B2000 inspection budget. Quantiles weight newly visible targets by source-neighbor mass; they are descriptive target quantiles, not query quantiles or uncertainty intervals.

## OpenAlex

| Frame / visibility | Added coverage, pp | New-target gain at B2000, pp | Old-target loss at B2000, pp | New target mass beyond B2000, % | Median new-target rank |
|---|---|---|---|---|---|
| aligned_adjacent_union | +32.049 [+31.258, +32.845] | +0.003 [+0.000, +0.008] | +0.010 [+0.002, +0.023] | 99.9898 | 43,234 |
| aligned_nearest_adjacent | +17.067 [+16.492, +17.655] | +0.002 [+0.000, +0.005] | +0.002 [+0.000, +0.005] | 99.9905 | 24,782 |
| guarded_adjacent_union | +32.049 [+31.258, +32.845] | +0.023 [+0.007, +0.042] | +0.052 [+0.029, +0.078] | 99.9289 | 43,821 |
| guarded_nearest_adjacent | +17.067 [+16.492, +17.655] | +0.007 [+0.000, +0.015] | +0.010 [+0.003, +0.018] | 99.9619 | 24,418 |

[All six budgets, paired gain/loss terms, source/identity checks, boundary cohorts and rank intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-gain-loss-v1/complete.json).

## MONET

| Frame / visibility | Added coverage, pp | New-target gain at B2000, pp | Old-target loss at B2000, pp | New target mass beyond B2000, % | Median new-target rank |
|---|---|---|---|---|---|
| aligned_adjacent_union | +20.545 [+19.722, +21.341] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 100.0000 | 48,832 |
| aligned_nearest_adjacent | +10.913 [+10.342, +11.512] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 100.0000 | 25,764 |
| guarded_adjacent_union | +20.545 [+19.722, +21.341] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 100.0000 | 49,007 |
| guarded_nearest_adjacent | +10.913 [+10.342, +11.512] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 100.0000 | 25,562 |

[All six budgets, paired gain/loss terms, source/identity checks, boundary cohorts and rank intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-gain-loss-v1/complete.json).

For these two fixed frames, increased reachability does not translate into inspected-neighborhood recovery. Newly visible targets mostly rank far beyond B2000; small old-target losses do not explain the large coverage-to-recovery gap. This supports investigating shared or overlapping geometry under a new identity. It does not prove why the learned charts separate the targets, establish a general limit on windows, or justify a new selector from these outcomes.

Validity, mechanism, utility and promotion remain separate. The result explains a tested tradeoff; promotion and confirmation are not assessed.
