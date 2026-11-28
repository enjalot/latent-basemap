---
title: "Following the same neighbors through a map"
description: "Keeping point identities fixed helps distinguish an elongated layout from an ambiguous neighborhood."
series: "Research explorations"
order: 3
tags: [research, explorations]
---

A band between clusters can have several explanations. Some points may have coherent neighbors along a real continuum. A projection may also stretch a compact encoder neighborhood, join unrelated regions, or send distinct embeddings to the same coordinate.

The comparison below keeps membership fixed: one query and its 15 closest neighbors in the original DINO encoder space. It shows where the same points land under nine trained heads. The 900 queries were selected by source before this analysis, rather than selected for looking like bands.

:::figure{id=exploration-neighborhood-clouds}
### Comparing identical encoder neighborhoods
Select a query or click the population plot. The star is the query; neighbor numbers stay consistent across views. Rotate a 3D view to distinguish viewing angle from concentration in the full three-dimensional map.
:::

## What these shapes show

Concentration is the largest covariance eigenvalue divided by total cloud variance. Near one means that most variation lies along one direction. Participation rank summarizes how evenly variance is distributed; it is not an estimate of the corpus's intrinsic dimension.

At the full reference, the encoder clouds have mean concentration 0.215. The mapped clouds have means around 0.85–0.89. Much of their variation is concentrated into a single map direction. The encoder's leading two or three principal components retain only about 36% or 47% of its cloud variance, which also shows how much a tiny display must omit.

The paired 12M versus 6M differences in concentration have confidence intervals that include zero. This panel does not establish that the larger heads reduce elongation. The existing heads also differ in training history. Shape concentration alone cannot identify semantic indecision or estimate how common visible bands are.

Our selected qualitative cases give complementary evidence. One coherent region preserved encoder neighbors well despite its threadlike appearance. Other spatially intermediate points did not belong clearly to either visually selected endpoint group. That is why we keep encoder relationships, map geometry, and image interpretation separate.

[Exact collapsed outputs](/explorations-collapsed-points) provide a more decisive mechanism for one subset of suspicious map structures.
