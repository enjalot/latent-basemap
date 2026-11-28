# Card088 prospective quality protocol

Frozen before any Card088 GPU exposure or outcomes. Root owns this scorer and independent numerical audit. This specifies the draft's previously explicit requirement to freeze exact guards; it does not change any earlier card's decision.

## Population and comparison

Preserve the existing common-v2 250,000 reference IDs and10,660 development queries across nine source cohorts, with the fixed1,800-query geometry panel and original encoder-radius deciles. Exclude query/reference overlap and query/training overlap exactly. Projection uses the established normalized-FP32 CPU path, matching both historical control coordinates byte-for-byte; no alternative truth, reference size, query deletion or fresh-seal access.

Arms: original023, historical075 uniform finish, NEW original15-only control `original15`, and NEW half-near/half-extra45 treatment `mixture`. Both new arms start from original023 and train60K successful positive-LR updates; historical075 is only an external practical comparator because the replacement sampler and endpoint shape differ.

## One primary decision

Mixture minus NEW original15 mean per-query inverse-k R_NX AUC must be at least0.005, with the lower endpoint of its paired95% bootstrap interval strictly greater than zero. Use2,000 paired within-source replacement draws of the fixed panel, seed88088. There is one prespecified primary treatment contrast. Other differences and intervals remain descriptive.

## Retention, all required

Against EACH of original15, historical075 and original023, mixture must satisfy:

- Mean R_NX AUC loss at most0.005.
- Disjoint-pair encoder/map distance Spearman loss at most0.01.
- Encoder/map15-neighbor radius Spearman loss at most0.01.
- Mean continuity and trustworthiness at k15 loss at most0.005 each.
- At B250 AND B2000, equal-nine-source recall loss at most0.005 and EACH source loss at most0.01.
- At BOTH budgets, pooled sparse-deciles8–10 recall loss at most0.005 and EACH of these three deciles loss at most0.01.

All are conjunctions; no primary success can bypass a retention failure. These are recorded point-estimate engineering screens, not confidence-interval proofs of non-inferiority. Paired intervals are reported separately. Nonfinite required input or metrics fail closed, not an omitted guard. Distance-regret/shape/collapse summaries are descriptive only and cannot rescue a failed primary.

## Independent audit and limits

Recompute all1,800 co-ranking AUCs independently using rank-interval prefix sums, tie-aware trustworthiness/continuity, all source/decile summaries and guard conjunctions, and the2,000 primary bootstrap draws. Audit direct distances against the full250K reference on the fixed18-query panel per arm and all six inspection budgets, including deterministic/tie bounds. Bind scorer, helper, model, runtime/admission, instrument, coordinate and per-query hashes. Full trainer/device validation remains a separate admission prerequisite.

This is an exposed-query, single-initialization continuation screen. It cannot establish fresh-training superiority, semantic relevance, full-corpus quality, or readiness to change public defaults. A successful screen can motivate a separately authorized fresh confirmation or scaling test. Neither is part of this scoring protocol.
