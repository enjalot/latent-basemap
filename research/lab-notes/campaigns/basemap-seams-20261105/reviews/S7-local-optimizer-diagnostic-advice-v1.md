# S7: a local optimizer diagnostic is more informative than a coefficient sweep

**Yes—this is worth one bounded diagnostic**, provided it tests the actual AdamW step and independent same-law losses, rather than treating gradient cosine as an explanation. Moments, clipping, decay and finite-step curvature can change the tradeoff implied by raw gradients. No new fit or coefficient search is needed.

Use both sources/dimensions and the **parent, OWN endpoint and CROSS endpoint**, each with its native optimizer history. Freeze 64 **full shared-step packs** containing all 16 owners, and 64 independently drawn evaluation packs. Reuse the exact events across all policies/states; retain the original graph weights, radii, ordered packed arithmetic and counterfactual-positive/global-negative law. Evaluate all three losses on the evaluation pack before and after:

1. Base-only.
2. 80% base + 20% added-owned.
3. 80% base + 20% added-cross.

Restore the saved state before every branch and pack; discard each one-step result. This is 2 × 2 × 3 × 64 × 3 = **2,304 one-step branches**, not a 64-step continuation. Keep learning rate, AdamW moments/counts and clip=1. The component gradients are observations; the branch should use its actual native objective backward.

The minimal outputs are component norms/cosines, actual update norm and clipping factor, gradient–actual-update projections, and **all three independent evaluation-loss changes**. Preserve per-pack paired records and owner contributions. A cheap optional radius change from those same endpoint outputs could describe an immediate contraction tendency, but its repeated-occurrence weighting is not full-map geometry.

The most informative contrast is CROSS-mixture versus OWN-mixture **at the same model and optimizer state**. Cross-loss improvement accompanied by base-loss harm at the common parent supports a local objective/optimizer conflict present before continuation. A pattern confined to endpoints is state-dependent; it does not separate changed weights from optimizer history. The base-only branch helps distinguish ordinary drift from the extra-stream tradeoff.

Negative cosine alone is insufficient if the actual independent base loss is not harmed. Conversely, harmful finite updates with benign cosine leave preconditioning, scale, clipping and curvature as possibilities. No local conflict would weaken that immediate explanation only: it would leave cumulative training dynamics, sampling, weights/radii, capacity and mismatch between fuzzy losses and retrieval open. Absolute OWN and CROSS loss values describe different conditional tasks and should not be compared as equal difficulty.

This is a local diagnostic conditional on fixed states and training events—not long-horizon causal mediation, unseen-data validation or an application benefit. Do not introduce a new pass threshold, reset/swap optimizer controls, coefficient matrix or development selection. Full cross-source S7 utility remains outside this advice. Genuine learned multiscale sharing remains a separate question.

Exact current registration, fit/parent/restart and geometry metadata bindings are in the adjacent JSON. No numerical work was launched. The manager retains the resource decision; any later diagnostic needs its own finite measured execution plan. Actual inspection/publication CPU is charged once in [the advice accounting record](/data2/latent-basemap-research/seams-20261105/accounting/S7-local-optimizer-diagnostic-advice-v1.json), excluding earlier reviews and disclosing unmetered model/tool overhead.
