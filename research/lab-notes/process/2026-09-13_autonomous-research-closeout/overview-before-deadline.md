---
title: "Research explorations: building useful large maps"
description: "A running account of the experiments, the measurements, and the remaining failure modes."
series: "Research explorations"
order: 0
tags: [research, explorations]
---

The practical target is a map that makes a very large collection useful to explore. We want to train on a manageable sample, project the rest efficiently, and understand what the layout preserves before asking people to trust it.

The extended research program has found two improvements that survived fresh-query tests with a 250K reference: a milder local-scale correction in a 2M-trained 3D head, and a different negative-sampling continuation policy. A separate bounded coordinate-update policy also passed fresh image tests. These are specific, tested improvements; larger support, stronger density preservation, and smaller neural heads each came with tradeoffs.

The full-corpus comparisons impose a substantial limit. At 103.8M reference points, the uniform-negative head recovers only about **8% of a query’s 15 true encoder neighbors among its nearest 250 map points**. Allowing a much larger inspection budget helps, but changes the task. The map remains useful to investigate as an overview; these measurements do not establish reliable tight-neighbor browsing at full density. See [the reference-size and distance comparisons](/explorations-measuring-quality) for the measured limits.

The band investigation also separates several phenomena: coherent thin connections, exact collapsed outputs, flattened local clouds, and competition from a dense reference population. We have not established one cause for every visible band, or that training size alone explains the apparent reduction in the 12M map.

Read [the research summary](/explorations-research-summary) for the confirmed improvements, final full-corpus limits and accounting.

## Reading the evidence

Start with [how we measure quality](/explorations-measuring-quality). A neighborhood-recall result, a density correlation, and a movement limit answer different questions. None of them measures all the things a reader might infer from a picture.

[The scale experiments](/explorations-local-scale) explain why the 2M result survived fresh-query confirmation while the 4M result did not. [Following the same neighborhoods](/explorations-neighborhood-shape) shows how encoder neighborhoods stretch in different heads. [Collapsed outputs](/explorations-collapsed-points) isolates an exact architectural failure that can look like an unusually dense cluster.

[Growing a map](/explorations-growing-maps) separates coordinate movement from changes in the neighbors a reader encounters. The image and language results differ, which matters for the pipeline we build.

These articles are an internal research preview, updated through the completed full-reference audit. The two additional continuation seeds both improved small-panel multiscale overlap, but one missed the required practical gain, so the combined replication gate failed. At full reference density, neither seed establishes a uniform-sampling advantage within 250 inspected points. A separate fixed-camera diagnostic measures an additional loss when the 3D heads are viewed in 2D. Earlier thresholds and verdicts remain recorded; no public map default has been replaced. The authority window ends September 13 at 23:50:55 UTC.
