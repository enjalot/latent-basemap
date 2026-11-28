---
title: "Training maps that preserve local size"
description: "The benefit repeats, but its cost depends on the model and the population being inspected."
series: "Research explorations"
order: 2
tags: [research, explorations]
---

Ordinary UMAP emphasizes local neighborhood relationships. The apparent size of a region is not a direct estimate of its density in the original encoder space. We tested a local-scale adjustment to make relative neighborhood sizes more faithful.

The full-strength recipe improved local-size correlation but could hurt continuity. A weaker version offered a better compromise in the 2M 3D experiment. On 10,800 fresh queries against the original 250K reference, radius correlation increased from 0.571 to 0.653. B250 improved by 0.57 percentage points and continuity also improved. The source and sparse-neighborhood guards passed.

## What happened at four million training points

We trained matched ordinary and half-strength 3D heads on 4M points. Development screening passed. Fresh confirmation repeated the density benefit, but B250 fell by 0.67 percentage points across sparse deciles 8–10 and by 1.29 points in the sparsest decile. Those losses exceeded the recorded margins.

The 2M and 4M experiments therefore support different operational decisions. Increasing training support did not give us a uniformly better version of the same recipe.

## Could we weaken the adjustment where it hurts?

A September 13 follow-up continued the 4M half-strength head for another 40,000 updates in three matched arms: unchanged half strength, quarter strength, and a taper that weakened the adjustment for the sparsest 30% of training rows. All three reset the optimizer and used the same learning rate. Neither treatment met the required improvement in sparse-neighborhood B250 against the unchanged continuation.

| Treatment versus unchanged continuation | Sparse B250 change | Paired 97.5% interval |
| --- | ---: | ---: |
| Quarter strength | +0.106 percentage points | −0.336 to +0.542 |
| Sparse taper | −0.152 percentage points | −0.567 to +0.263 |

The target was a gain of at least 0.5 percentage points with an interval above zero. Neither passed. Training sparsity and evaluation sparsity also describe different populations; a taper defined on the training graph does not directly identify every vulnerable evaluation query.

There was another useful tradeoff. Even the unchanged continuation increased overall B250 from 0.7576 to 0.7741, while continuity fell from 0.8717 to 0.8650 and radius correlation from 0.6423 to 0.6283. The other continuations showed the same broad pattern. More recall did not amount to an improvement on every quality axis, and the matched control prevents crediting that recall gain to the new scale adjustments. These are development comparisons with one training seed, not fresh confirmation. [Card053 results and audit](https://github.com/enjalot/latent-labs/blob/main/logs/process/2026-09-13_card053-result.md).

:::figure{id=exploration-reference-curves}
### Testing the same heads against a much larger reference
Choose the new full-encoder heads above. All four have complete 103.8M-image projections. Their full-reference B250 differences remain uncertain on the 900-query panel, despite the earlier 2M fresh-query success at 250K.
:::

The CLIP transfer test also found a tradeoff. Half-strength scaling improved its local-size correlation but exceeded a source-retention margin. The audited quarter-strength follow-up also failed its recorded screen: its radius-correlation gain was 0.0136, below the 0.03 target, and its continuity and one source-level comparison failed retention guards. These are single-seed operational examples, and the existing density/continuity guards remain part of the record.
