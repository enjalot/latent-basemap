# Card042 — four-map decomposition of population relocation

Issued 2026-09-12 17:02 UTC after audited Card041, before computing the missing fourth map or B2000 edge probabilities. CPU-only,8GiB,two threads,30minutes per scoring/audit stage. NoGPU, model training, gate revision, new model selection or fresh reserved panel. Root owns code and interpretation.

Card041 proves that relocating Chinese references is sufficient to lower Vietnamese B2000 in a composed map whose non-Chinese coordinates are unchanged. This alone does not distinguish incoming non-neighbor competition from true Chinese neighbors moving out of reach. Do not call that distinction established.

For each original image/Jina instrument, build the complete2×2 comparison of frozen/anchored outputs by declared population, using exactly Card041's arrival labels and cached coordinates:

- TT: every population frozen.
- TN: only arriving population uses anchored outputs (Card041 routed).
- OT: only non-arriving population uses anchored outputs (the one new composition).
- ON: every population uses anchored outputs.

Apply the same rule to references and queries. Non-arriving includes diagnostic diffusion in DINO; old-quality aggregation remains the five real cohorts, with diffusion reported separately. Reuse all existing coordinates verbatim, without alignment, source-dependent offset fitting or interpolation.

Recompute/reuse exactFP64 B250/B2000 truth-edge inclusion probabilities only under matching coordinate/ID/helper identity. At each budget, decompose the ON−TT recall change into the two simple population changes and their interaction: I=ON−TN−OT+TT. Also report the symmetric allocation to arriving relocation, .5*((TN−TT)+(ON−OT)), and to non-arriving relocation, .5*((OT−TT)+(ON−TN)); these sum exactly to ON−TT. This is an algebraic attribution for these fixed inference interventions, not a causal decomposition of how training learned the parameters.

For each old quality query in the TT→TN contrast, partition the truth15 by arriving/non-arriving reference labels. Report each partition's contribution to recall change, normalized by15 so the pieces sum to total change. Non-arriving truth coordinates and old-query coordinates are fixed here: changing their inclusion probability therefore identifies a threshold/rank-competition effect from the relocated arriving references. The arriving-truth contribution combines movement of those true neighbors with changed rank competition; do not call it exclusively one mechanism. Report gains/losses separately and the fraction of queries with each sign.

Report every original cohort, arriving aggregate, old equal-cohort aggregate and arriving-to-non-arriving B250 recovery. No selective omission of Vietnamese, Japanese or any other cohort.2000 paired query-resampling intervals(seed42042), explicit group counts; all original old-cohort sizes are equal, so pooled old averages equal equal-cohort averages. Query intervals do not measure trained-seed uncertainty. No significance claim from point estimates alone.

Required checks: every routed/nonrouted coordinate equals its correct cached branch; all model/instrument/metadata/cache hashes and upstream041 audit agree; exact edge-probability means reproduce existing matching041 recalls; independent full-reference distance/tie spots at both budgets; all factorial identities, truth-partition additivity and reported intervals audited. Preserve intermediate arrays and geometry provenance. This diagnostic may motivate a later separately admitted conditional update against frozen old landmarks; it does not launch that update itself.

Prospective numerical clarification,17:07UTC before any Card042 output: sign fractions and positive/negative parts treat absolute effect<=1e-12 as numerical zero, so floating cancellation is not counted as a changed query. Raw means, paired intervals and additive identities retain unrounded values. This tolerance is many orders below a single truth-edge recall increment.
