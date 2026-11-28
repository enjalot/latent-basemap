# Card018 — take the useful3D local-scale tradeoff to2M training rows

Issued September12,2026,03:35UTC by Codex under the owner's autonomous24-hour authority. Queue after the repaired Card016 retry; Card017 continues unchanged. GPU cap5 hours (18,000seconds), including canaries, retries and endpoint writes. No new embeddings or neighbor search. Hard stop September13,01:52:44UTC. CPU preparation/scoring are independent; no additional approval required.

## Evidence and question

Card015 passed its prospective screen and309-check independent audit: local radii in3D improved radius correlation.07367, with continuity change−.00030 and all source/sparse recall guards passing. The corresponding2D interventions failed their useful-tradeoff screens. Test whether the3D benefit survives a materially larger practical training set. This is scale transfer of a selected development recipe, not independent method replication or a claim of band removal.

## Fixed support, radius construction and graph

Reuse the existing2M real-only DINO1536 T0 substrate and its saved15 real-neighbor lists. Actual source counts are laion1,020,427; coyo421,074; commoncatalog242,053; megalith183,728; cc12m132,718. This draw is naturally weighted, unlike the balanced300K pilot. All treatment comparisons within this card share exactly the same draw; cross-card changes cannot isolate training-size alone.

Data: `substrates/dino-arrival-t0/substrate.f16.npy`, `draw_idx.npy`; neighbors: `sandbox/dino-arrival-t0/knn_indices.npy` and `knn_dists.npy`. Bind file hashes and exclusion of eval-common-v2 reference/query and fresh reserved10K. Build a directed **binary fixed15** graph from these neighbor IDs, excluding self and requiring15 unique neighbors/row. Do not silently reuse the51M-edge fuzzy-symmetrized graph. This preserves the300K pilot's directed graph recipe. The existing neighbor list is reused as a fixed substrate; report its original search provenance and independent exact-panel recall. The inspected image_map_pipeline.knn implementation exhaustively merges GPU inner products over all database chunks, using stored fp16 features cast toFP32; this is an exhaustive finite-precision search, not an IVF approximation. Its historical execution/TF32 provenance is distinct from a new exact-panel audit.

Saved distances are cosine distances. Compute radius as `sqrt(mean(2*d_cos))`, divided by the2M training95th percentile. This is the RMS unit-sphere Euclidean radius used in Card015, not RMS cosine distance. Audit the distance convention and resulting radii against normalized stored full-D vectors on a fixed1,024-row panel. Require95th-percentile relative radius discrepancy<=.001, with zero-radius cases reported separately. Numerical floor1e-6 after normalization; stop if more than.1% of rows require it. Persist raw/normalized radius arrays, per-source distributions, hashes and exact data-identity joins. No evaluation-derived radius normalization.

## Two matched fresh3D heads

- **ordinary3d:** original UMAP kernel, no local radius factor.
- **actual3d:** the already validated `d²/(r_i*r_j)` local-scale kernel, radii detached.

Both start from the same frozen Card0153D initialization (parameter-order warm hashb261492f84aa24bd, named-state hash5544a31160054bcc). Full1536-D input, same architecture, constantLR.001, batch16384, positive fraction.10, rank-negative window500K (25% ofN), seed42, exactly **400K successful updates**. This scales positive-pair draws per training row approximately with the300K/60K pilot. No replay/anchors/derivative loss, no new learning-rate sweep, no shuffled2M arm: the matched shuffle already established the location-specific pilot signal.

Use full feature precision/residency common to both arms, expected device_fp16, explicitly verified. No grouped/reuse or int8 change unless a separate prospective numerical admission is written before training. AggregateVRAM<30GiB and hostRSS<48GiB. Per-arm timeout<=8,500seconds; a measured throughput preflight must fit both400K arms plus preparation/reserve inside the18,000-second cap. If it cannot, stop admission and record the cost before any common-dose revision; do not silently truncate.

Save inference snapshots at50K/100K/200K/300K/400K plus resumable model/optimizer/RNG/loader checkpoints at50K intervals and epoch boundaries. Bind full external experiment identity (arm/radii/input/graph/init/dose/precision/code) into the existing admission-aware checkpoint field. Require a real device resume twin with radii active and wrong-arm/wrong-radius rejection before production. A pure hash assertion cannot substitute for the resume canary. Keep isolated executable source fixed throughout both arms.

## Prospective development gate

Use the original eval-common-v2 250K reference, all nine query cohorts, full-D encoder-k15 truth, fixed encoder-radius deciles and1800-point continuity panel. Project both models using the same normalized FP32 input contract and true3D distances. Persist query/reference IDs, coordinates, ranks, per-query scores, source/decile summaries and paired uncertainty.

Actual versus ordinary must have radius-correlation gain>=.05 with positive paired95%CI; continuity loss<=.005; equal-nine B250/B2000 loss<=.005; each source loss<=.01; original sparse deciles8–10 aggregate loss<=.005 and each decile loss<=.01 at both budgets. Report the insensitive severe-join count descriptively; it is not an effective safety or deployment certificate. Use2,000 source-stratified paired query bootstraps. There is one primary treatment. The reused original2D T0 can be an operational comparator only: its fuzzy graph, optimizer/dose/residency differ and it is not an equal-recipe dimensionality control.

## Confirmation and demo decision

If the development gate fails, preserve the negative and do not open the fresh reserve for this candidate. If it passes and the independent audit agrees, Codex selects the actual3D endpoint and permits **one** confirmation against ordinary3D on the untouched Card012 reserved10K real-image panel, with the same fixed250K reference. First verify zero training/support overlap and record that this confirmation covers real sources only. Freeze exact query truth and a1K source-balanced continuity panel before projecting either head. Confirmation requires a positive radius-correlation difference with pairedCI>0, real-source mean recall losses<=.005 and each source<=.01 at both budgets, and continuity loss<=.005. The.05 practical effect threshold applies to development; confirmation tests the selected direction and quality guards in its different real-only population. No recipe changes after reading confirmation.

Only after these checks consider projecting the full103.8M corpus through both3D heads for an explicitly experimental visual comparison, costed and logged separately. Passing does not certify every point, unchanged coordinates, rare-class semantics or universal improvement. A larger3D map is not evidence that a2D display has resolved every overlap.

### Pre-data numerical admission clarification

The independent stored-neighbor audit uses the first128 positions of the fixed1,024-row radius-audit panel, with exhaustive blocked CPU search against all2M normalized stored full-D vectors and identity self exclusion. Require mean recall@15>=.98 before admitting the reused graph. This is fixed before computing the audit, distinct from the scientific quality screen; record tie/numerical differences.
