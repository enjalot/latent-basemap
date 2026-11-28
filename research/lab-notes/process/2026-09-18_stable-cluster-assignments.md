# Stable cluster assignment continuation — September 18, 2026

**Machine:** GSV

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-stable-assignments-20260918/`

Owner requests quantitatively compared clusters for BL, Jina and MONET DINO/CLIP, with incoming-point assignment and stable IDs while display UMAP is fine-tuned. Visualization belongs to another agent. This is a new clustering task; the old autonomous program, watcher dispatch and scheduled wakeups remain stopped.

The design freezes source representation, clustering/analysis transforms, assigner and calibration independently of display coordinates. Display-only updates must cause zero assignment churn for unchanged IDs/vectors. Encoder, cluster model or calibration changes require new versions and measured migrations. Noise, parent-only and invalid-input outcomes remain explicit.

Official HDBSCAN documentation confirms strengths and fixed-cluster approximate prediction; native noise is not merely a confidence cutoff, and scores are not calibrated semantic probabilities. Pinned EVoC exposes per-layer memberships and strengths but no public predict/transform method; new-point inference needs a separately qualified source-space assignment path. Prior confident omitted-group failures remain required regression cases.

Created `gsv:/home/enjalot/code/latent-labs/guides/plan-stable-cluster-assignments.md` and `gsv:/home/enjalot/code/latent-labs/guides/cluster-assignment-pack-contract.md`; current direction is linked from the older hierarchy plan. Initial goal: a reviewed 1M-scale pack per selected representation, then measured streaming validation before 30M Jina and 103.8M MONET. Compare centroid routing, EVoC, and HDBSCAN on a frozen analysis representation at matched coverage/granularity. No new visual implementation.

Metadata-only inventory inspected small manifests and NPY headers/file lengths. BL has 1,080,814x1,152 SigLIP vectors and 1,080,814x512 CLIP vectors; equal row counts do not prove identical ID order. Jina has 310 shards totalling30M rows x768. Six 2D/3D map manifests have expected declared populations and available coordinate header dimensions. DINO manifests retain a stale CLIP schema string, so binding must use actual encoder/checkpoint/vector provenance. Family, prompt, valid-vector and exact source-ID joins remain pending. No vector payload scans, numerical fit/scoring or GPU job was run for this preparation.

## Owner selection: British Library CLIP

Owner confirmed BL means British Library and selected CLIP. The first BL target is 1,080,814 thumbnail embeddings, 512 dimensions, from openai/clip-vit-base-patch32 at `gsv:/data2/monet/bl-clip/`. The producer preserves segment order and sorted filename stems; ID, segment and validity headers all contain 1,080,814 rows. Binding receipt: `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-stable-assignments-20260918/bl-clip-binding.json`. Header checks do not certify ID uniqueness, book families, mask contents or map joins; these remain pending. SigLIP is retained only as an inventoried alternative. No fit or watcher was started.

## Autonomous execution completed — 2026-09-18T11:02:15.456813-04:00

Owner authorized carrying the scoped plan through to visualization readiness.
Release: `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-stable-assignments-20260918/handoff/catalogue.json` (33 packs), report and integration guide:
`gsv:/home/enjalot/code/latent-labs/guides/cluster-visualization-handoff.md`.

- 27 comparison packs: BL CLIP over all 1,080,814 points; Jina and MONET CLIP/DINO over matched 1M samples. Three 100K discovery fits per method/domain. Frozen centroid hierarchy, native EVoC layers with qualified source-space assignment, and HDBSCAN discovery with qualified source-space assignment.
- Six additional centroid packs cover the complete 30M Jina and 103,816,750 MONET populations (CLIP and DINO), with complete and supported variants. Full exports took 205.2, 373.1 and 639.6 seconds respectively, including streaming and writing both variants; exact values remain in receipts. No full-corpus density-fit or density-assignment claim.
- Every full source join and shard checksum audited; MONET provenance IDs unique across all 103,816,750 rows. Every shared 1M sample label is identical in full-corpus exports, for all six centroid variants. Incoming API replay, batch-size changes, fresh-process inference, malformed vectors, changed known vectors, model hash guards and CPU-versus-GPU export parity passed.
- Native analysis-UMAP transform changed leaf labels by 18.75% BL / 3.91% Jina / 12.11% CLIP / 10.55% DINO on 256 batch canaries. That path was rejected for stable incoming inference. Frozen source-space five-neighbor assignment replaces it; known native labels/noise are retained.
- Delivered-label quality uses 10K heldout rows, 2K queries and exact cosine 15NN. All-query/assigned-query/macro/chance-adjusted metrics, group sizes, three-seed refit ARIs, language/source cohorts and threshold sensitivity are included. Fine refits are not stable enough to promise unchanged labels after retraining.
- Missing-teacher-group support removal produced 0–6.77% acceptance across eight tested assigners, versus 32.92–78.84% after matched random reference removal. This is support evidence, not semantic novelty qualification. Every calibrated_confidence field remains null.
- 25,142 blinded representative/diverse/boundary review examples delivered. BL EVoC coverage heavily favors covers (94.6%) over medium illustrations (19.9%) and plates (22.5%). Jina multilingual exclusions are contiguous 1024-row blocks, not certified document families.
- Incoming 1024-point CPU batches: warm centroid calls approximately 6–21 ms, density calls 39–165 ms. Fresh-process model timings and peak host RSS are saved; filesystem cache was uncontrolled. Peak GPU memory was not continuously measured.

Storage exhaustion during initial preparation was resolved by moving only this task's outputs to `gsv:/data2/latent-basemap-research/clustering-stable-assignments-20260918/` and preserving the original root as a symlink. Initial import, JSON serialization, pack syntax, premature audit and read-only array errors remain in receipts and accounting; successful successors are explicit. Jina's globally increasing multilingual chunk index was corrected before model fits. No old costs or historical outputs were discarded.

Recorded GPU stage wall: 1477.99 s. Recorded CPU stage wall: 5682.48 s; this includes overlapping orchestration/dependency waits and must not be called CPU compute time or total elapsed program time. Systemd CPU usage and peak host memory are available in the handoff cost inventory. Old-program costs remain separate.

All task jobs were finite. No prior notification watcher or old research program was restarted. September weekday 2–7 PM Eastern GPU policy and both leases were enforced. The release is ready for visual semantic review; full-corpus density rollout, genuinely novel distributions, nested discovery-size refits and cross-version lineage remain future work.
