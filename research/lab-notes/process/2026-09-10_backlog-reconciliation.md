# Completed embeddings were mistaken for failures; image backlog restored

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/watcher-backlog-drain-stale.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/backlog-jina-completion-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/backlog-owner-authority.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/backlog-reconciliation.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card-005-image-arrival.md`.

Watcher found the background embedding drain repeatedly returning "all shards
done" but treating unchanged output count as OOM/no-progress. Log shows 75
consecutive false failure cycles; last reported production was September 6.
This affected background progression between scheduled jobs, not continuous
GPU inactivity for 3.5 days: scheduled experiments did run during this interval.

Independent source/output audit confirms 119 shards across 21 specified corpora,
65,959,540 rows: 25,959,540 fineweb-edu + 20 languages ×2M. All NPY headers match
source parquet row counts, 768 columns, float16. No missing/header-invalid files;
this was not a full finite-value/content audit. Pile/RedPajama are outside this
particular embedder's declared corpus list; their presence does not establish
scope creep by this script. Runner owns the completion-detection/status fix.

The watcher called item 2 "ready" based on a preregistration label, but its actual
prerequisites/control lineage still need verification. Item 3's 2M/6M/12M DINO
ladder has already been performed elsewhere and must not be replayed as TODO.

First-party owner session records confirm standing instructions to keep useful
GPU work moving, explicitly including image fine-tuning (Sep4), and to embed
Jina instead of idling (Sep9). The more restrictive Codex-only "no extra GPU"
closeout wording was not an owner revocation of that earlier authorization.
Corrected the operational interpretation without requesting duplicate approval.

Issued bounded card 005 under that standing image backlog: existing full-DINO1536
assets, 2M real-source T0 + 400K synthetic-source arrival, frozen/anchored/unanchored/
fresh controls. CPU readiness/canary must establish exact source counts, sealed
exclusions, input/anchor identities and memory before GPU execution. Cap 6 GPUh,
with cards 003/004/005 together conservatively<=14GPUh and original 24h deadline.
No redundant DINO download, automatic scale replay, or seed-replication filler.

The new image card carries forward the Jina lessons: fixed evaluation truth and
radius, old anchor holdouts distinct from wholly unseen queries, paired controls,
cross-source recovery with support counts, and quality/movement gates kept honest.
Preregistration alone does not prove readiness; actual start/status belongs in
the runner receipt. Report a concrete prerequisite gap if it cannot execute.

## Card 005 data readiness reviewed

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/item2-readiness.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card005-input-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card005-readiness-review.md`.

Independent audit confirms 19,344,847 DINO1536 pool rows, including 16,854,836
rows in the five designated real-source labels and 2,490,711 in the three
synthetic-source labels. No download or re-embedding needed. No verified
real-only T0 or exact 2.4M final checkpoint exists; plan needs two fresh trains.
The 1060 diffusion-aesthetic diagnostic queries remain separate from these groups.

Seal indices are pool positions, not values from the persistent MONET ID column.
All validation source labels match the pool at those positions; 100 spread
reference vectors and 100 validation vectors match bitwise. Reference/validation
indices have zero overlap. Actual training-draw exclusion checks must still run
when the draws are built; availability alone does not establish exclusions.

Readiness memory wording corrected: 7.37GB is final FP16 feature payload, not
peak VRAM. Reusing all-array FP32 normalization/copies could approach 44.2GB
before graph and Python overhead. Runner instructed to use bounded normalization
and consistent preprocessing, retaining the 48GiB host/30GB VRAM caps.

The 3.6 GPUh estimate is provisional. Existing full-DINO 2M summaries report 3.50h
for 2D and 1.77h for 3D; older recipe/residency/concurrency differences prevent
direct extrapolation. New grouped/reuse throughput must be checked early in T0
against the planned step count and 1.5h stage deadline. Preserve checkpoints and
report an actual timing gap rather than silently extending the cap.

1536 canary code accepts the dimension override, but wrote into the old
Card 004 receipt and omitted dimension metadata. Requested a separate Card 005
receipt with run/config provenance; do not overwrite historical experiment
receipts. Freeze actual source mixture/counts before T0 training. Existing
preregistered gates unchanged; no new permission required for these engineering
corrections inside Card 005.

Embedding drain live fix is confirmed: 06:14:24 log records explicit no-pending
completion and quiet exit, ending false failures. BACKLOG item 1 now marked DONE;
runner asked to update stale item 2/3 descriptions as well.
