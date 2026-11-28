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

:::figure{id=exploration-reference-curves}
### Testing the same heads against a much larger reference
Choose the new full-encoder heads above. All four have complete 103.8M-image projections. Their full-reference B250 differences remain uncertain on the 900-query panel, despite the earlier 2M fresh-query success at 250K.
:::

The CLIP transfer test also found a tradeoff. Half-strength scaling improved its local-size correlation but exceeded a source-retention margin. The audited quarter-strength follow-up also failed its recorded screen: its radius-correlation gain was 0.0136, below the 0.03 target, and its continuity and one source-level comparison failed retention guards. These are single-seed operational examples, and the existing density/continuity guards remain part of the record.
