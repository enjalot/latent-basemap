# Card069: train the compressed 3D readout

Registered 2026-09-13 before new fitting or quality outcomes. Owner window ends 2026-09-13T23:50:55Z.

Card067 gave a positive but below-threshold 8D neighborhood gain: inverse-K R_NX AUC +0.01885 (95% CI [0.01513,0.02257]), B250 +0.01976, with global CPD loss 0.03627. Its training-only PCA3 readout lost that neighborhood benefit. Card067 remains failed. Card068 found approximately equal warm projection speed; neither result establishes a deployable 8D view.

Hypothesis: the learned 8D hidden representation may provide a useful initialization for a trainable 3D map, even when its static linear readout is insufficient. This is our exploratory follow-up, not a literature-established dimension-annealing method.

## Matched comparison

Two 3D heads continue for exactly 60,000 successful positive-LR updates. `continued` starts from Card065 random3D endpoint; `compressed` starts from Card067 eight endpoint with its frozen training-only PCA3 readout folded into the final linear layer. Preserve all hidden tensors. Folding is W3=U.T@W8, b3=(b8-center)@U, evaluated in FP64 then stored FP32. Verify actual forwards against the existing readout, including an independent GPU test. No additional output rescaling: PCA compression and its coordinate scale are the declared treatment. Both parents received 60K graph updates; this compares two complete warm-start recipes, not isolated hidden features or equal sampled negatives.

Same 300K fixed15 graph, full Card013 radii, rank window 75K, seed42, batch16384, pos fraction .1, constant LR 1e-4, new AdamW optimizer (wd .01), clip1, device_fp16. Both get the same extra dose and optimizer restart. Core unchanged. Retain 20/40/60K snapshots and real step/epoch resume checkpoints. Only endpoints are primary. No auxiliary losses. Initial 3D Card065 endpoint is also a descriptive cost baseline and retention guard.

## Prospective screen

Single primary: compressed minus continued inverse-K R_NX AUC >= .01 with source-stratified paired 95% CI strictly positive (8000 resamples, seed69069). This is a new 3D continuation experiment with its own practical improvement bar; Card067's .03 gate is unchanged.

Against BOTH continued and original3D: equal-nine B250/B2000 loss <= .005, each source <= .01; sparse deciles8-10 pooled loss <= .005, each decile <= .01; T15/C15 loss <= .005; radius Spearman and disjoint-pair global CPD loss <= .01; mean R_NX AUC must not fall below original3D. Same exposed development queries, fixed 250K reference, 1800-point co-ranking panel, exact tie-aware recall, retained per-query arrays. Guards are point-margin screens, not confidence-bounded noninferiority. Independent arithmetic/distance audit required. No fresh confirmation or public replacement in this card.

## Resources and admission

Both arms plus GPU canaries, actual full-graph preflight, attempts and controller overhead must fit 3600 exclusive GPU seconds; each arm cumulative <=1500 seconds. Measured full-dose admission, no truncation. Both GPU leases, global VRAM <30GiB, host MemoryMax16GiB, two CPU math threads. Owner rolling ledger and deadline enforced on every stage; checkpoint on schedule for recovery. CPU scoring/audit separately bounded to 1800s each. Prepare/scorer sources frozen and hashed before training. Failed canaries or missing metrics stop; false scientific gates are honest completed experiments.
