# Card089 prospective quality protocol

Root decision protocol, written before Card089 GPU exposure or outcomes. No GPU release is implied. Runtime compatibility and measured admission remain separate prerequisites.

## Population and controls

Use the unchanged common-v2 250,000 reference IDs and 10,660 exposed development queries, fixed 1,800-query geometry panel and original query encoder-radius deciles. Preserve exact query/reference and query/training exclusions. Use the established normalized FP32 CPU projection path and verify historical coordinate identity. No fresh confirmation panel is accessed.

Arms are original023 (`original`), historical075 uniform finish (`historical_finish`), Card086 `all_one`, and two new continuations `reciprocal` and `rank_count_control`. Card086 baseline reuse requires the separately frozen historical source/data/recipe audit and actual-device state compatibility. A missing or incompatible baseline stops this protocol; it cannot be silently substituted.

## Single candidate, conjunctive primary claim

Only `reciprocal` is a promotion candidate in this experiment. Require BOTH:

1. Mean per-query inverse-k R_NX AUC gain versus matched `all_one` at least 0.005, with paired 95% interval lower endpoint strictly positive.
2. Mean AUC difference versus `rank_count_control` with paired 95% interval lower endpoint strictly positive.

The second comparison tests benefit beyond favoring an equal count of nearer-ranked neighbors in each row. Both comparisons must pass to support the combined claim; neither can substitute for the other. Use the same 2,000 paired within-source bootstrap draws of the fixed panel for both contrasts, seed 89089. These are conjunctive tests for one candidate, not selection of whichever treatment happens to pass. Rank-control results remain descriptive.

## Retention guards

Against EACH of `all_one`, `rank_count_control`, `historical_finish` and `original`, reciprocal must satisfy every guard:

- Mean R_NX AUC loss at most 0.005.
- Disjoint-pair encoder/map distance Spearman loss at most 0.01.
- Encoder/map 15-neighbor radius Spearman loss at most 0.01.
- Mean continuity and trustworthiness at k15 loss at most 0.005 each.
- At BOTH B250 and B2000: equal-nine-source recall loss at most 0.005 and EACH source loss at most 0.01.
- At BOTH budgets: pooled query sparse-deciles 8–10 recall loss at most 0.005 and EACH of these deciles loss at most 0.01.

These are point-estimate engineering retention screens, not confidence-bound proofs of non-inferiority. Report paired intervals separately. Nonfinite required inputs or metrics stop scoring rather than omit guards. A positive targeted effect cannot rescue a failed retention guard. Training-radius strata in the graph diagnostic are distinct from these query evaluation deciles.

## Audit and interpretation

Independently recompute all 1,800 co-ranking AUCs, tie-aware continuity/trustworthiness, source/decile aggregates, conjunctive gates and both primary bootstrap intervals. Check full-250K direct-distance recall on the fixed 18-query panel for every arm and all six inspection budgets, with deterministic/tie bounds. Bind source, runtime/admission, model, instrument, projection, coordinate and per-query hashes. Device/training validity is separate from quality scoring.

This is an exposed-query, single-initialization continuation screen. Reciprocal graph membership is not a semantic correctness label. Keeping all edges preserves graph support, not projected topology or neighborhood quality. Neither training-graph fragmentation nor a successful weighting screen establishes the cause of visible bands. No fresh-training, full-corpus or public-replacement claim follows without separate evidence.
