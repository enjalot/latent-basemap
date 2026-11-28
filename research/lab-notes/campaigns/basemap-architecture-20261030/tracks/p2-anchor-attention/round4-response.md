# P2 R4 researcher response

The sole required repair **R4-1 is accepted and addressed** in [round4-revised.md](round4-revised.md), section3, “Initialization and gradients.” The [original proposal](round4-proposal.md), [math](round4-math.md), sources and synthetic receipts are preserved. The review is [round4-review.md](../../reviews/p2-anchor-attention/round4-review.md), SHA256 `571ee6e671c6ab33fca3ceb443ea47bda20a6177b7f84542e3ed50fa2df5e408`; its frozen manifest SHA256 is `ebe69bed591e285a820d66fdef6dcfb3c9f3fe81bf6d8e269f918e984cb53132`.

## R4-1: explicit virtual chart-bias initializer

Set beta_virtual:[16,72] to exact zero for every chart. With the already specified single Xavier1280→72 virtual matrix split into B_x and B_i, the same initial a/b/e, and frozen U/E, initialize C_i=a B_i, B=B_x+4U^T C, D_i=b B_i, and

`zeta_j = sum_i E_i B_i + e_j sum_i B_i + beta_virtual_j = sum_i E_i B_i + e_j sum_i B_i`.

Fold in binary64 and export each direct coefficient once to binary32. Serialize/hash the direct initial state; discard every virtual tensor and fold buffer. Only B,D,zeta,V,eta,W_y,delta train in G. Its copied a/b/e values are initialization inputs, not retained G parameters; U/E remain frozen. No virtual coefficient is retained in its optimizer, checkpoints or serving model, or reconstructed during updates. “Freeze” in the original math initialization paragraph refers only to the serialized initial evidence, not the learned direct coefficients; the revised paragraph explicitly supersedes that recipe.

The reviewer correctly identifies why this matters: V=0 gives equal initial coordinates for different controller initializations, but its first gradient still depends on u. Initial-output equality therefore did not determine beta_virtual. The generic random beta in the synthetic folding witness established an algebra identity and was not a production initializer. This repair supplies that missing choice without changing the function-class equivalence or its nonzero-b converse.

## Unchanged decision and limits

A/G remain117,203/117,123 trainable parameters, two fresh local heads, and an archived three-hour alternative replacing a P2 slot within48 total hours. No additional fit, numerical run, allocation, continuation or empirical result is introduced. Existing analytic folding evidence suffices for this documentary repair; all preserved hashes and local links are checked in the revision manifest.

Retain R2 as the priority for attention before source compression, R3 for the first retained-overview local-window comparison, and R4 as an explicit compact source-prior alternative. A favorable R4 result would support the full dynamic relation-mixing package against this strong folded gate, not uniquely identify attention or source anchoring. Its memory branch still sees only32 fixed source projections; raw-value access does not establish injectivity. Runtime initialization serialization/replay, producer and role joins, exact emitted-frame/tie scoring, timed batch/order/reload qualification, full pilot feasibility and actual geometry/support evidence remain open. Design closure is requested from the independent reviewer; no execution is authorized by this response.
