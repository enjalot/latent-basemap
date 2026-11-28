# Card021: a small output correction repairs within-pile ordering on development data

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card021-scoring/`; [score](2026-09-12_autonomous-24h-followups/card021-score.json), [review](2026-09-12_autonomous-24h-followups/card021-score-independent-review.md).

The fixed 1% blend of the original 12M teacher with the leaky-ReLU continuation passes its development gates. Against the equally weighted ordinary-continuation blend, expected B15 within the preselected 88-point exact pile improves .12987 (95% CI [.10513,.15411]). Common retrieval, source and sparse guards pass; teacher-relative native movement mean .00269 and p99 .00997 pass. The independent audit passes 3,494 checks.

All 88 outputs become distinct after FP32 serialization. However, median pair distance is only .000476, about 0.0000184 of the teacher RMS radius. This is a local ordering repair, not a demonstrated visible global band repair. It requires two heads; end-to-end inference cost has not been benchmarked. It is not deployed.

A fixed new-query confirmation plan is frozen before sampling: 250K new teacher-only probes, the complete all-off failure cohort if at least 40 queries, and a predetermined 10K general panel. No blend-weight search or extra sampling if that cohort is too small. The separate 10K arrival reserve remains unopened. See the [confirmation plan](2026-09-12_autonomous-24h-followups/card021-confirmation.md).
