# Card049 — conditional CLIP transfer of half-strength local scaling

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/card049-code/` (81732ef, pushed), `gsv:/data/latent-basemap/substrates/card049-clip-scale/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card049-release.json`. [Prospective protocol](2026-09-12_autonomous-24h-followups/card049-clip-scale-transfer.md), [CPU readiness](2026-09-12_autonomous-24h-followups/card049-root-readiness.md).

## 20:14 UTC — prepared, conditionally queued; GPU unrun

Three fresh300K/60K/3D heads test ordinary, half-strength and source-shuffled half-strength radii on the existing Monet CLIP512 embeddings. No reembedding is required. This tests transfer to a cheaper input pipeline; it does not rank CLIP against DINO on semantic quality or establish image/text alignment. The same original300K training IDs,250K reference,10660 queries and1800 continuity panel are retained, with newly computed CLIP graph/truth/radii/deciles required before fitting.

Only half-strength is a prospective candidate: radius Spearman gain≥.05 over ordinary with positive paired interval, positive interval against shuffled, plus both-controls continuity, source recall and sparse-decile guards. Single seed, development screen. No public demo replacement.

CPU input build52.797s/2806.637MiB RSS,131 checks;805 additional CPU scorer/independent-audit/data/config controls pass. These include corrupt-CI rejection, both-controls AND, sparse guard, original row/source joins and fresh initialization. No actual device behavior has been certified yet. Runtime81732ef is isolated, committed and pushed; core/sampler unchanged. Separate source-pinned CPU scorer/auditor are archived here.

Existing033→029→032→035→037→034→038→040 work has priority. Card049 requires a whole3600s remaining reserve after040, then actual graph,512-D resume/intervention canary and full300K cost checks. Three unchanged60K doses or honest stop;1100s/arm,3600s total including graph/prep/failures, globalVRAM<30GiB/RSS32GiB, original01:52:44UTC hard deadline. GPU remains occupied by033 while this preparation runs.

Provenance corrections are explicit: original input-build source/protocol/manifest are preserved; the current manifest corrects only a130→131 check count. Preflight length changed2500→3500 before anyGPU work to cross the real epoch boundary. This changes no training dose, quality gate or cap. Existing CLIP pool alignment is reused from provenance, not independently rederived from upstream shards.
