# Card 005 — DINO image-source arrival (standing backlog item 2)

Execution authority: previously requested owner image fine-tuning backlog,
verified in backlog-owner-authority.json (first-party Sep4 instruction; later
Sep9 reiteration of useful idle-GPU work). This is independent of completed
cards 003/004. Codex's earlier no-extra-arms language did not revoke the owner
mandate. This card permits only this bounded image experiment once the CPU
readiness receipt meets the checks below; no further owner confirmation needed.

Hard cap 6 GPU-hours, including graph/transform GPU occupancy, within the current
window ending 2026-09-11T00:52:05Z. Keep total occupied cards 003/004/005 <=14h
as an additional conservative ceiling; log actual occupancy separately from caps.
One GPU-heavy job under common flock; respect live leases, aggregate VRAM<=30GB,
MemoryHigh 40GiB/Max 48GiB. Scoring threads<=4, prep<=8; disk headroom checked.
Checkpoints and per-stage deadlines required. No seed sweep or larger-scale arm.

## Question and data

Can a trained global image map incorporate newly admitted synthetic-source
images while preserving real-source placement and useful neighborhoods?
This is an operational source-arrival test; source labels alone do not prove
all images are real/synthetic or establish a universal synthetic-sink theory.

Use existing MONET DINOv2-1536 columns and persistent MONET row IDs; no redundant
embedding/download. T0: deterministic 2M rows from the prereg listed real-photo
source labels (verify literal labels first). New tranche: deterministic 400K
rows across available specified synthetic flux/z-image labels. Final training
set T0 union tranche = 2.4M unique rows (genuine row-count addition). Fix exact
source mixture/seed before training; exclude common sealed reference/query IDs
from BOTH draws, preserve identity maps/hashes. Do not silently drop a specified
source or change dimension to make a job fit; report an actual readiness gap.

Existing mixed-source head is NOT a real-only T0 control. Reuse a checkpoint
only if its draw and preprocessing satisfy exact T0 requirements. Otherwise
train T0 once. Full 1536 space, identical L2 normalization for all heads and truth;
no fresh PCA basis per arm. Reuse established champion training machinery.

## Four controls and matched updates

1. Train real-source-only T0 (<=1.5 GPUh), freeze weights + native coordinates.
2. From independent identical copies of T0, run anchored and unanchored updates
   on the same final 2.4M graph, identical random streams/LR/step budget, differing
   only by anchor loss (<=1 GPUh each). Fix 140000 attempted steps, batch 16384,
   one heuristic lambda .02, anchor_hold_fraction .05, holdout_fraction .10
   before evaluation. Record successful optimizer steps/AMP skips as well.
   Global-ID join to FINAL-local anchors, targets from trained T0, not fresh-final.
   Verify all target identities/exclusions and exact native scale, never a
   prefix assumption. CPU 1536 loader/forward/gradient validation before updates.
3. Fresh-final champion on the same 2.4M draw/graph (<=1.5 GPUh), unless a
   checkpoint with exact verified provenance already exists. This is a quality
   reference, not evidence that the shorter update uses identical training dose.
4. Remaining <=1 GPUh for graph construction/projection/readiness. Stop on cap;
   incomplete controls cannot be promoted or replaced by unsupported claims.

Freeze config/anchor strength/metrics before update results. Persist interim
checkpoints at an early/midpoint budget if existing trainer safely supports
this; useful for CPU dose diagnostics later, not additional training arms.
Use durable sequencing, exit on failed stages, distinguish complete experiment
from promotion. Do not wait for arbitrary watcher ticks when the next stage is ready.

## Evaluation and decisions

Use the same fixed common DINO reference and excluded held-out queries for ALL
four models, B250/B2000 recall of high-D 15-NN. Verify evaluator embedding space,
source coverage, query/ref IDs and normalized truth (do not compare different
per-snapshot truth instruments). Report source cohorts, balanced and natural
query-weighted aggregates separately, query-bootstrap intervals, per-query arrays.

Predeclared operational promotion gates, not literature constants:
- Synthetic-query aggregate B250 gain>=.03 over frozen, paired query CI>0;
  report each arriving source separately and any degradation.
- Real-source query mean loss<=.005 and worst source loss<=.01 at BOTH budgets.
- Anchor-heldout old-row displacement mean<=.01 and p99<=.05 of FIXED full-T0
  centroid-centered p90 radius; also report p95, active/all rows and wholly unseen
  real seal queries separately. Same holdout identities for both update arms.
  Rotation/translation only, fit on active old anchors and evaluate holdout;
  no scale adjustment and no radius redefinition per arm.

Record fresh-gap recovery at each budget as point estimates, direct anchored
versus unanchored contrasts (no universal dominance from a subset of metrics),
and cross-source true-neighbor recovery for all 4 heads with conditional-query
counts and both per-query and edge-weighted summaries. Dense 2D blobs are a
forensics observation, not automatically encoder failure or bad map quality.
Use source-specific tightness/cosine checks and thumbnails if already local.

Overall fail remains fail if any gate fails; no posthoc relaxation or weight
sweep. Single update/seed supports an operational example, not repeated-growth
reliability. If ordinary fine-tuning matches the useful benefit, credit no unique
anchor effect. After this bounded card, report costed next decision; no automatic
launch of scale/seed backlog from unused time.

## Readiness receipt and completion

Runner persists item2-readiness.md (or named equivalent): literal source counts,
existing DINO paths and ID layout, T0/control availability, evaluation exclusions,
RAM/VRAM/disk estimate, pipeline/canary validation, budgets. If a prerequisite is
absent or safe execution cannot fit 6 GPUh, stop with exact gap, not a fabricated
ready status. If checks pass, proceed within this card immediately.

Deliver card005-image-arrival-review.md + versioned per-query and movement arrays,
models/manifests/lineage/reload checks, exact measured stage time and gate verdict.
Meaningful reports via native queue only; no ACK loop. Historical BACKLOG.md points
here; do not silently re-run completed scale-ladder entries.

Live execution card: `gsv:/data/latent-basemap/sandbox/overseer-codex/card-005-image-arrival.md`.
Status: `gsv:/data/latent-basemap/sandbox/overseer-codex/runner-status.md`.
