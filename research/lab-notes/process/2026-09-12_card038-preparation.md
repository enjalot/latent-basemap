# Direct compact graph training: a different test from teacher distillation

**Machine:** GSV. **Assets:** [protocol](2026-09-12_autonomous-24h-followups/card038-direct-compact-graph.md), [root readiness](2026-09-12_autonomous-24h-followups/card038-root-readiness.md), [conditional release](2026-09-12_autonomous-24h-followups/card038-release.json); `gsv:/data/latent-basemap/sandbox/card038-code/`.

At15:17 UTC, root conditionally queued Card038 after the existing4M/projection/confirmation and grouped-objective work. It trains a2048-width model for60K updates and a1024-width model for180K, both directly against the same300K graph with the promising half-strength local-scale kernel in3D. The compact60K snapshot is a fixed diagnostic; compact180K is the sole prospective candidate.

The smaller architecture has4,332,803 parameters versus14,170,627. Three times its updates approximate the wide model's linear arithmetic budget, but actual GPU time and projection speed must be measured. To qualify, compact180K must preserve recall, source/sparse cohorts, continuity and local-scale correlation, and project at least twice as fast under matched strictFP32 warm inference. This would license further confirmation, not replace a public model.

Runtime20052ac is committed and pushed in an isolated branch. CPU foundation, resume-schema, projection, benchmark-contract and1,445 metric/audit checks pass. A copied bootstrap seed was corrected before outcomes; failed logs remain on GSV. Actual-device resume/equivalence tests and full300K throughput admission have not run. The unchanged fits, all attempts, benchmark and setup must fit5400seconds and the existing hard window end.

A read-only observer records attempted and successful pair exposure separately. Model-dependent ranked negative IDs cannot be identical across widths; attempted positive-edge probes should match. This clarification was frozen before GPU work.
