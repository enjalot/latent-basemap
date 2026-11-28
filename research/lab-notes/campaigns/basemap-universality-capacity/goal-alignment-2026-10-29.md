# Universality means a reusable 2D/3D map

**Owner clarification, October 29, 2026.** This supersedes the application recommendation and proposed next-batch priorities in the [completed-batch review](checkin-review-2026-10-29.md). The measurements and their uncertainty are unchanged. This is a planning correction; the first batch remains closed and no new batch has started.

The intended deliverable is a frozen mapping from an existing encoder's embeddings into one persistent **2D or 3D coordinate system**, trained on a limited sample and useful on a much larger unseen population. The research should determine how far that generalization extends, what resolution the map preserves, which regions fail, and what training support, capacity and work are needed to improve it.

The [original planning record](../../../logs/process/2026-10-27_basemap-universality-planning.md) describes the starting question as whether disjoint million-point training samples already represent a hundred-million-point population, and why 2M-to-4M gains seemed small. The [plan](../../../guides/plan-basemap-universality-capacity-20261027.md) and [handoff](../../../guides/handoff-basemap-universality-capacity-20261027.md) broadened that into distinct generalization, capacity, coverage and density questions. They also included compact retrieval as an application contract. I incorrectly let that additional contract drive the recommendation after seeing the positive 16D result. Dynamic neighbor lookup, source reranking and freshly arranged local views do not establish the map the owner is asking for.

**The map contract**

For a fixed encoder and declared population, a point's coordinates must come from the frozen preprocessing, model and coordinate frame. Adding other records, changing insertion order or mapping a different batch must not redefine its location. No corpus-neighbor lookup, per-query optimization or new local layout is needed to determine where a new point belongs. A viewer can still fetch tiles or records already placed on the map; those lookups do not define the geometry.

This distinguishes stable insertion from faithful generalization. A frozen pointwise function can assign coordinates to arbitrarily many inputs and keep old coordinates fixed while assigning some unseen regions poorly or crowding many different neighborhoods together. Stable coordinates alone are therefore not the scientific success criterion.

Here “unseen” means excluded from basemap training under the frozen family roles. Exposure in the existing encoder and MONET PCA remains inherited and must be reported separately.

Two scale axes remain separate:

| Axis | Experiment | What it answers |
|---|---|---|
| Distinct training support n | Change training examples while holding model size and work fixed, with target/sampler diagnostics. | Has the model learned enough of the population, including difficult or rare regions? |
| Mapped population R | Freeze the model and grow the unseen/reference population from 1M through 4M/16M to the eligible corpus. | Does the same geometry retain useful resolution as more points occupy it? |

Nearest-neighbor computations remain useful **evaluation instruments**. They measure which source relationships the map itself preserves; they do not become a substitute placement or interaction system. Report multiple neighborhood scales, false-neighbor severity, tails, regional coverage and global relationships. Do not equate poor exact-neighbor recovery with useless overview geometry, or assume a visually stable overview is semantically faithful.

**How the completed work fits**

- The 1M/4M × small/medium **2D fits**, fitted/unseen profiles, source-region diagnostics and full density ladders directly address the goal. These remain the main evidence.
- The **16D controls** help diagnose the tested output/optimization constraint. Better 16D recovery with nearly the same body shows that useful relationships can be represented under the tested higher-dimensional recipe. It does not demonstrate successful 2D/3D generalization, prove that better 2D objectives cannot work, or establish an irreducible limit. Existing 16D outcomes are enough to motivate a direct 3D comparison; new 8D fits are no longer a first priority.
- Native insertion, approximate-source warnings and compact retrieval retain their scoped findings, but their query-time dependencies give them a different map contract. They are auxiliary comparisons, not the default next product or the definition of success.

The strongest existing scale warning is concrete. B250 measures how many of the source's 15 nearest neighbors appear among 250 map neighbors. For the 4M-trained medium MONET 2D model, it falls from 62.819% at 1M **clean unseen** references to 6.725% at 69,722,800 clean references. Following the original 1M targets in that larger clean population gives 2.454% recovery, so changing source-neighbor identities is not the only cause. At 92,722,800 **serving** references, which can include training members, B250 is 5.625%. These are the same 1,024 fixed development queries and the registered CPU density path. They show a fine-neighborhood limitation at scale, not that the function failed to produce coordinates or that every coarser map relationship is lost. [Complete density profiles](density-report.md) · [Paired changes](density-paired-report.md)

**Revised next-batch priorities**

| Priority | Investigation | Discriminating observation |
|---|---|---|
| 1 | Make the existing 2D results an explicit generalization-versus-density table, then add matched **native 3D** small-body 4M fits in both spaces. Keep the map frozen across density tiers, preserve the existing 2D controls, and qualify insertion/frame invariance. | Does one extra display dimension extend the population/resolution range in both spaces? Measure gains and losses at actual map distances, without reranking or fresh layout. Two 3D full-fit bounds can initially use the slower measured small 16D stage plus 25% headroom: about 3.7 GPU-stage hours for the pair, before projection/evaluation. |
| 2 | Run a bounded **fixed-size coverage intervention in 2D** in both spaces: one source/training-only selection policy against the existing random-sample control, with the same support count, body, graph-construction policy and update schedule. | Can the same number of examples teach the frozen map previously poorly represented regions? Retain natural-population and equal-region results and count harm to common regions. Selection/graph construction needs a separate cost pilot and role audit before admission. A small-body 4M adaptation must be labeled separately from the original medium-body 2M U5 card. |
| 3 | Keep the registered **2D negative-window question** as a bounded mechanism investigation. Use matched learning curves to decide whether a work continuation is more informative; do not repeat an unchanged recipe or infer saturation from a scheduled endpoint. | Does changing the sampler improve unseen placement without adding examples, explaining part of the apparent training-size plateau? The existing two-space prefix pilot has a 2.106 GPU-stage-hour bound but does not complete the original full-horizon 2M/4M control. |
| Later, conditional | Forecast the reserved **MONET 8M training-support** comparison and any larger 2D/3D capacity/work continuation once the preceding contrasts justify them. | Does more independent support improve the failed regions or full-density resolution after work/sampling confounds are made explicit? The 8M fit, graph, memory and exposure costs have not been admitted. No claim of sample sufficiency beyond 4M is warranted. |

This replaces the earlier default of four 3D/8D fits, a sampler probe and extended 16D density evaluation. Extra 8D fits, further 16D density evaluation, search/reranking products and dynamic local-view prototypes move out of the first tranche. A specific unresolved 2D/3D mechanism could justify a later higher-dimensional diagnostic under a new identity.

The earlier 24-hour/12 GPU-stage-hour/180 CPU-core-hour/6 GiB proposal remains an **unapproved planning envelope**, not a runnable allocation. The revised roster needs a fresh aggregate forecast, especially for new coverage graphs and dense 3D evaluation. It is not valid to transfer the old forecast unchanged or promise all conditional work within it. Resource-limited comparisons remain unresolved. Independent seed/draw replication stays deferred under the owner's exploratory preference, so population/fit-robustness claims remain limited.

**The result to bring back**

For each frozen 2D/3D model, report training support, capacity, work, unseen population size, preserved relationship scales, regional failures, uncertainty and placement cost. Identify the tested population/resolution ranges supported by the evidence. Any new absolute adequacy threshold must be stated prospectively; do not retrofit one to exposed development results or call relative improvement an adequate universal map.

The question is: **How many unseen points, from which parts of this embedding population, can this fixed 2D/3D map represent faithfully, at what resolution—and what intervention expands that range?**

The [prior recommendation and linked documents](/data2/latent-basemap-research/universality-capacity-20261028/post-closeout/goal-realignment-20261029-v1/before-v1.json) were archived before this correction. Original plans, scientific registrations, scores, confirmation protections and first-batch accounting are unchanged.
