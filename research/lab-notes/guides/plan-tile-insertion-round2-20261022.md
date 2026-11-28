# Tile insertion and hierarchy continuation

**Date:** October 22, 2026. **Status:** completed October 23 at 04:11 UTC, before the original window expired. This continues the original window through October 23 17:41:40 UTC (1:41:40 p.m. Eastern), with new fits ending at 14:41:40 UTC. Costs carry forward from the first round; cumulative ceilings remain eight GPU-job hours, 120 CPU-core hours and 15 GiB of outputs.

The first round found useful fixed-owner coordinate-plus-insertion layouts at 262K, while the shared neural residual failed the required 2M/8M comparisons. This round tests whether the positive placement method scales, how much coordinate learning adds to insertion, and whether deeper ownership layouts add useful detail. Existing parent models, source truth and first-round evidence remain fixed.

**Delivery:** [Audited findings, figures and result tables](/data2/latent-basemap-research/tile-zoom-round2-20261022/delivery/README.md). The final manifest records exact cumulative costs and all terminal receipts. The frozen execution plan remains in the campaign registrations.

## Main scale comparison

Use OpenAlex DenseOn and MONET DINO PCA768, their accepted 2M parents and full 2M training graphs. Compare the frozen parent, unchanged parent training coordinates with insertion, and learned tile-contained training coordinates with the identical insertion procedure. The primary level is the existing fine dyadic level 3. Train one 2D coordinate residual per training row for 16,384 updates, equal to the per-level dose of the prior two-level large experiment. Use Adam at 0.01 with cosine decay, seed 42, the qualified UMAP kernel and tile-only context. The overview and owner paths remain fixed.

Evaluate all 4,096 exposed development queries against 8M unseen references, 10M mixed references and the separate fixed 1M panel. Place both unseen queries and unseen references with the same procedure against frozen training coordinates. Exact source truth is reused only for identical populations. Source training anchors are a separate search and cannot be replaced by evaluation truth. Report the insertion gain over the parent and the learned-coordinate gain over insertion separately.

## Placement cost qualification

First qualify a cached training-context implementation against the previous full 256-step arithmetic path on both conditions, both context arms and both original levels. Require bitwise coordinate equality, matching diagnostics, permutation independence, single-record witnesses and containment. Canonical arithmetic batches remain 1,024 rows.

At actual 262K support, compare 16, 64 and 256 insertion steps and a zero-step uniform mean of same-owner source anchors, using unchanged parent coordinates and the previously learned tile-only coordinates. The mean is a separate baseline with identity fallback when no same-owner anchor exists. Screen all 4,096 queries against the same 262K references. The common schedule is the lowest-cost choice passing on both datasets and both coordinate contexts: paired 95% lower bounds for the difference from 256 steps must be at least −0.25 pp B15, −0.5 pp B250 and −0.5 pp B2000. Report the existing parent-retention guards for every variant. If no shorter choice qualifies, use 256 steps. Do not choose a separate schedule from each condition's best score.

Benchmark exact training-anchor search on actual 2M support before full placement. Use normalized FP32 source vectors, fixed padded query batches and stable-ID tie order. Qualify top-k selection against exhaustive stable sorting, synthetic collisions and full-support FP64 witnesses. Cache anchors across methods and dimensions. Record arithmetic and throughput; do not silently substitute approximate anchors.

## Deeper and adaptive owners

At 262K, compare uniform dyadic levels 3, 4 and 5, then an occupancy-only adaptive quadtree. Starting from level 3, split the largest training cell until the occupied-leaf budget of uniform level 5 is exhausted, with a maximum depth of 6. Never exceed that leaf budget; report any unused capacity. Derive every split from training overview coordinates before opening new quality outcomes. Each final detail map has two coordinate scalars per training row and 4,096 optimization updates, seed 42. Retain the same tile-only objective and selected insertion schedule.

Report full-population retrieval separately from own-leaf and neighboring-leaf eligibility, keeping the unrestricted source-neighbor denominator. Measure coverage tails, empty-anchor fallbacks, boundary and interior errors, occupied cells, wall accumulation and exported identity. For adaptive comparisons, common retention boundary cohorts use the original level-3 grid; actual adaptive-boundary diagnostics remain separate. Every point has one owner path and one cached position per layout independent of the viewport.

## Boundary interaction experiment

At 262K and fixed level 3, run a 2×2 coordinate-fit experiment: within-tile versus full source-graph positive edges, crossed with local negatives versus 25% global/75% local negative pairs. Keep 1,638 positive and 14,746 negative pair evaluations per update, 4,096 updates, and normalize each batch's total positive and negative weights to the same fixed totals. Thus changing context no longer changes overall positive/negative strength. Use identical tile-only insertion and the selected step count for all four fits. Evaluate the factorial contrasts and all parent/retention comparisons.

## Promotion and reserve

For 2M/8M, require at least +0.5 pp B15 and a positive paired-family interval against the relevant control. Insertion is compared with the parent; learned coordinates are compared separately with insertion-only. Retention requires B2000 and supported-cohort B250 lower bounds at least −3 pp, and a zero-B250 fraction increase upper bound at most 0.02. Apply retention at 8M and 10M; retain the fixed-1M regression report. Require zero owner escapes and no lost/duplicated IDs. These offline layouts report preprocessing/storage cost; a neural-forward latency ceiling is not appropriate to cached tile loading.

Small hierarchy promotion requires at least +1 pp B15 with a positive interval against the current fine coordinate method and the same retention guards. Conditional follow-ups, after reserving the mandatory large work, are a second optimization seed for a passing result, a 2M check of the best hierarchy, then insertion on the accepted OpenAlex 3D parent using shared source anchors. No new neural architecture search or distillation is part of this window.

## Execution and delivery

Reserve the first two hours for cost qualification and launch the required large jobs as soon as dependencies permit. Run independent CPU scoring alongside GPU work. Use subsequent capacity for the small hierarchy and boundary experiment, then gated replication/3D. Stop fits at the original hour-21 cutoff and reserve the last three hours for scoring, audits, figures, tile artifacts and a research decision. Reduce optional work before compromising the required 2M comparison. Numerical failures retain their outputs and costs; retries use new job revisions.

The remaining budget at registration is approximately 5.91 GPU-job hours, 89.10 CPU-core hours and 4.56 GiB. Retain the existing 24-thread/88-GiB host reservations, GPU leases, 30-GiB VRAM ceiling and disk/RAM floors. Reuse immutable datasets and truth through references instead of duplicating corpora. Protected/test roles remain closed. All intervals are conditional development evidence; optimization-seed repeats do not replace parent-seed replication.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/`, `gsv:/home/enjalot/code/latent-basemap/experiments/tile_zoom_round2_20261022/`.
