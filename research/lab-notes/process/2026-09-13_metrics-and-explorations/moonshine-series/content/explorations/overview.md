---
title: "Research explorations: building useful large maps"
description: "A running account of the experiments, the measurements, and the remaining failure modes."
series: "Research explorations"
order: 0
tags: [research, explorations]
---

The practical target is a map that makes a very large collection useful to explore. We want to train on a manageable sample, project the rest efficiently, and understand what the layout preserves before asking people to trust it.

The September 12 research window produced a confirmed 2M scale-aware 3D candidate, a bounded update policy that passed fresh image tests, and complete 103.8M-image comparisons. It also produced failed experiments. Larger support, stronger density preservation, and smaller neural heads each came with tradeoffs.

## Reading the evidence

Start with [how we measure quality](/explorations-measuring-quality). A neighborhood-recall result, a density correlation, and a movement limit answer different questions. None of them measures all the things a reader might infer from a picture.

[The scale experiments](/explorations-local-scale) explain why the 2M result survived fresh-query confirmation while the 4M result did not. [Following the same neighborhoods](/explorations-neighborhood-shape) shows how encoder neighborhoods stretch in different heads. [Collapsed outputs](/explorations-collapsed-points) isolates an exact architectural failure that can look like an unusually dense cluster.

[Growing a map](/explorations-growing-maps) separates coordinate movement from changes in the neighbors a reader encounters. The image and language results differ, which matters for the pipeline we build.

These articles are an internal research preview. The active research window now runs through September 13 at 23:50 UTC. The next measurement review will add versioned comparisons; earlier experiment thresholds and verdicts remain recorded.
