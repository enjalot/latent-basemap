# Literature map for structured basemap architectures

October 30, 2026. The table gives entry points into the primary literature and the researcher reading records. Each record distinguishes a paper's method/results from our proposed transfer. Source-domain scores are not basemap measurements. The twelve new concise notes are also indexed in the [main literature review](../../README.md).

| Research question | Primary entry point | What can transfer | What does not follow |
| --- | --- | --- | --- |
| Can a hierarchy allocate computation inside the network? | [Adaptive Neural Trees, 0296](../../markdowns/0296-adaptive-neural-trees.md) | Composed path transformations and separate resident/active capacity accounting. | A hard route preserves source neighbors or supplies spatially accessible windows. |
| Does attention help before compression? | [Numerical feature embeddings, 0297](../../markdowns/0297-numerical-feature-embeddings.md) | Compare backbones with matched input representations; feature processing can help MLPs too. | Semantic embedding axes behave like meaningful table columns, or gains require attention. |
| Can a learned solver place points? | [SMACOF, 0298](../../markdowns/0298-smacof-majorization.md) | A majorizer can give controlled internal updates with an explicit finite derivative. | Lower internal stress implies better source-neighbor order or convergence of a finite unroll. |
| Can sparse local coefficients increase effective detail? | [K-Planes, 0299](../../markdowns/0299-k-planes.md) | Bilinear lookup, multiresolution features and active versus resident parameter separation. | Projected embedding coordinates have physical locality or adequate joint support. |
| Can a spatially varying metric improve routing and charts? | [Geometric metric learning, 0300](../../markdowns/0300-geometric-metric-learning.md) | Distinguish local tensors, intrinsic distance computation and displayed coordinates. | A positive metric or a fixed path integral is an injective or isometric coordinate map. |
| Can compositional addresses support many reusable views? | [Successive refinement, 0301](../../markdowns/0301-successive-refinement.md) | Separate a coarse description from refinements and state the distortion criterion. | Finite greedy prefixes attain rate–distortion limits or preserve neighborhoods. |
| Can an internal operator improve learned geometry? | [Monotone equilibrium networks, 0302](../../markdowns/0302-monotone-equilibrium-networks.md) | Separate a well-posed internal problem, its numerical algorithm and its derivative. | A stable learned memory graph has semantic geometry or six steps equal an equilibrium. |
| Can complementary maps recover relationships one map loses? | [Multiple maps t-SNE, 0303](../../markdowns/0303-multiple-maps-tsne.md) | Complementary views can represent different affinity structure. | Aggregated affinities or oracle view choice are usable single-view placement results. |
| Can chart weights share a compact parameterization? | [LoRA, 0304](../../markdowns/0304-lora.md) | Low-rank weight differences and exact merging into fixed inference weights. | Pretrained language-model adaptation predicts from-scratch local geometry, or merged chart tables have no storage cost. |
| Can explicit coordinates remove path ambiguity? | [Invertible residual networks, 0305](../../markdowns/0305-invertible-residual-networks.md) | Bounded residual maps and explicit forward/inverse stability conditions. | Invertibility preserves neighbor ranks or survives a dimension-reducing display head. |
| Can bounded region summaries choose a useful map? | [Deep Sets, 0306](../../markdowns/0306-deep-sets.md) | Permutation-invariant aggregation with an explicit information interface. | A small summary is sufficient, or a region selector attains a pointwise oracle. |
| Can factorized features share detail across windows? | [TensoRF, 0307](../../markdowns/0307-tensorf.md) | Learned factorization, interpolation and explicit rank/storage tradeoffs. | Semantic chart modes inherit spatial locality or useful low rank from radiance fields. |

## Full reading records

| Track | First-round source record | Second-round source record |
| --- | --- | --- |
| P1 | [Latent atlas](tracks/p1-latent-atlas/sources.md) | [Conditional hierarchy](tracks/p1-latent-atlas/round2-sources.md) |
| P2 | [Anchor attention](tracks/p2-anchor-attention/sources.md) | [Full-input feature views](tracks/p2-anchor-attention/round2-sources.md) |
| P3 | [Unrolled correction](tracks/p3-unrolled-placement/sources.md) | [Landmark majorization](tracks/p3-unrolled-placement/round2-sources.md) |
| P4 | [Joint code/decoder](tracks/p4-multiscale-decoder/sources.md) | [Projected fields](tracks/p4-multiscale-decoder/round2-sources.md) |
| M1 | [Curved geometry](tracks/m1-curved-geometry/sources.md) | [Metric fields](tracks/m1-curved-geometry/round2-sources.md) |
| M2 | [Transport/flows](tracks/m2-transport-flow/sources.md) | [Compositional codes](tracks/m2-transport-flow/round2-sources.md) |
| M3 | [Spectral fields](tracks/m3-spectral-operator/sources.md) | [Conditional internal operator](tracks/m3-spectral-operator/round2-sources.md) |
| M4 | [Chart transitions](tracks/m4-covering-atlas/sources.md) | [Complementary views](tracks/m4-covering-atlas/round2-sources.md) |

The associated proposal, math, tiny CPU receipt, frozen manifest, independent review and researcher response give claim-level provenance. Revisions supersede a recipe without overwriting its original. A literature capsule is a short entry point, not a substitute for the derivations or subsequent objections.

## Shared theory and scope

[Capacity theory](capacity-theory.md) checks the assumptions behind compositional approximation and statistical regression results before applying them to a relational basemap objective. [Window resolution](window-resolution.md) derives payload and local-exposure arithmetic under explicit fixed-partition sampling models. [Density and capacity](density-and-capacity.md) separates learned function accuracy from added-reference competition. [Geometric ceilings](geometry-ceilings.md) explains why an obstruction on a common query/reference set is not automatically a ceiling for the held-out benchmark. These notes have separate independent audits in [reviews](reviews/).

The original JEM prompt remains represented by [0290](../../markdowns/0290-jem-patch-self-supervision.md) and the earlier [cross-domain exploration plan](../../../guides/plan-basemap-cross-domain-exploration-20261026.md). This architecture program extends that exploration; it does not turn patch-level image results into a theorem about persistent semantic maps.

## Later-round primary reading records

| Track | Round3 | Round4 |
| --- | --- | --- |
| P1 | [Sources and scope](tracks/p1-latent-atlas/round3-sources.md) | [Sources and scope](tracks/p1-latent-atlas/round4-sources.md) |
| P2 | [Sources and scope](tracks/p2-anchor-attention/round3-sources.md) | [Sources and scope](tracks/p2-anchor-attention/round4-sources.md) |
| P3 | [Sources and scope](tracks/p3-unrolled-placement/round3-sources.md) | [Sources and scope](tracks/p3-unrolled-placement/round4-sources.md) |
| P4 | [Sources and scope](tracks/p4-multiscale-decoder/round3-sources.md) | [Sources and scope](tracks/p4-multiscale-decoder/round4-sources.md) |
| M1 | [Sources and scope](tracks/m1-curved-geometry/round3-sources.md) | [Sources and scope](tracks/m1-curved-geometry/round4-sources.md) |
| M2 | [Sources and scope](tracks/m2-transport-flow/round3-sources.md) | [Sources and scope](tracks/m2-transport-flow/round4-sources.md) |
| M3 | [Sources and scope](tracks/m3-spectral-operator/round3-sources.md) | [Sources and scope](tracks/m3-spectral-operator/round4-sources.md) |
| M4 | [Sources and scope](tracks/m4-covering-atlas/round3-sources.md) | [Sources and scope](tracks/m4-covering-atlas/round4-sources.md) |
