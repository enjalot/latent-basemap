# Card032: full-corpus reference-density audit admitted to GPU canary

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card032-density/`; [frozen protocol](2026-09-12_autonomous-24h-followups/card032-reference-density.md), [release](2026-09-12_autonomous-24h-followups/card032-launch-release.json).

The audit freezes 900 fresh complementary-corpus queries, 100 per source, and an independent nested uniform reference permutation. Reference sizes are 250K, 1M, 4M, 16M and 103,815,850: the complete corpus excluding the 900 queries. All query and reference memberships were selected before candidate outputs. CPU preparation took 17.1 seconds and approximately 6.7 GiB peak RSS.

Fixed arms are the existing 6M/12M PCA768 heads in 2D/3D and the independently confirmed 12M 2D output repair T+.01*(leaky−T). New full-corpus coordinates preserve the historical artifacts; no public default changes. Encoder nearest-neighbor truth uses full 1536-dimensional normalized vectors, with that distinction from the heads' PCA inputs made explicit.

The GPU stage streams raw inputs, maintains exact FP32 top-neighbor candidates for each reference tier, and writes resumable coordinate chunks. A real device/model/checkpoint canary and measured full-work admission must pass before the full run. Cap is one GPU hour, global VRAM below 30 GiB and process RSS below 32 GiB. Every processed raw chunk and coordinate chunk is hashed. A subsequent independent CPU audit scans the complete raw corpus for one fixed query per source and checks all recorded raw chunk hashes.

A separate bounded-memory FP64 retrieval helper avoids the shared helper's large reference-ID dictionary. Its 525 CPU checks cover random, tied and large-offset 2D/3D geometry, direct scalar retrieval/radii, checkpoint identity/output corruption rejection and nested reference membership. Scoring reports fixed inspection budgets and a fixed corpus fraction, per-source results, paired full-corpus comparisons and changing encoder neighbors. There is no post-hoc promotion threshold in this measurement study.

Queue after the active Card024: 029 → 031 → 030 → 032. Root owns all code, releases and scores. This protocol is motivated by corrected metric literature notes 0004/0075 and the gap between sample-reference recall and full-corpus browsing.

## 12:36UTC prelaunch audit addition

A separate CPU auditor recomputes full-reference FP64 distances and tie counts at all five tiers for three predetermined, source-spread queries per head. It also checks all aggregates and independently regenerates the five primary paired intervals. A complete five-tier synthetic run passes1,424 checks; altering a query recall while updating its file hash and aggregate is rejected by direct distances. This supplements the planned independent full-corpus encoder scan. Its code and canary are bound into the release before GPU launch. No query, model, metric or threshold changed.
