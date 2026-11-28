# Card024: does learning the contrastive normalization improve the map?

Issued September 12, 09:07 UTC under the owner's autonomous window. Three fresh 300K / 2D / 60K-update arms, GPU-stage cap 7200 seconds including canaries, preflight and failed attempts. Hard end September 13 01:52:44 UTC. Preparation can overlap active Card023 and Card022 preparation; root owns admission and queue order. This is a new objective-family pilot, not an extension of a failed preservation arm.

## Evidence and motivation

The radius interventions improve their targeted geometry but repeatedly trade away sparse-neighborhood quality. Hard collision negatives also lost recall. Rather than add another point-specific repulsion rule, test the global normalization of the pair classifier. Damrich et al.'s ICLR 2023 contrastive-neighbor work and the authors' PyTorch implementation distinguish UMAP pair classification, fixed-normalization NEG, and learned-normalization NCE. Our current ranked negatives and distance-dependent weights are outside that paper's plain estimator, so they must be disabled in ALL new matched arms. This is an explicitly simplified controlled family, with the current Card013 champion retained only as a practical external benchmark.

Primary sources: https://openreview.net/pdf?id=B8a1FcY0vi ; https://github.com/berenslab/contrastive-ne/blob/master/src/cne/cne.py . Source copies and hashes are retained in overseer-codex/cne-source. Do not copy a README formula without verifying the implementation: its documented Z_bar/neg_spec relation is inverted relative to process_spec_param; implementation has neg_spec = m*Z_bar/n**2. Our exact nonself ordered-pair noise below uses N*(N-1).

## Matched family

Use original Card013 fixed 300K full-D DINO draw, binary directed fixed15 graph and fresh 2D initialization (named SHA 589895f037d406ae). All three arms: same model architecture, FP16 device inputs, batch16384/positive fraction .1, seed42, constant LR .001, exactly60000 successful positive-LR updates, fresh AdamW with the parent's model weight decay. SAME uniform nonself noise sampler and graph-positive stream; NO rank-window weighting, fneg, anchors, replay, shape/radius/derivative terms, mid-near or density/correlation losses. Verify each row has 15 outgoing positives; noise includes actual graph neighbors because its role is noise, not a claim that every pair is a true nonneighbor. Three inference snapshots20/40/60K and genuine resumable step checkpoints.

Use qhat(d)=1/(1+a*(d^2)^b), with the parent's a=1.9328,b=.7905. All branches share the same finite distance/zero-gradient guard, documented and scalar-tested. Average loss over the same positive and noise slots, without separate class balancing.

1. `umap_uniform`: binary cross entropy with probability qhat, preserving the parent's probability clamp where needed.
2. `neg_fixed`: stable binary-logit loss with logit=log(qhat)-beta and beta fixed at0; equivalent probability qhat/(qhat+1).
3. `nce_learned`: identical logit loss, beta starts at0 and is learned. It is equivalent to beta=logZ+log(m)-log(N*(N-1)) for uniform ordered nonself noise, where m is the ACTUAL noise/positive slot ratio (not rounded to9). Initial beta and all model weights therefore exactly match `neg_fixed`. Use AdamW scalar group at LR.001, zero weight decay, same successful-step clock. The scalar is not an input-dependent density correction or a learned sampling distribution. Do not silently clamp/retune beta; nonfinite or ill-conditioned execution stops and is recorded.

This comparison isolates learned versus fixed normalization within the matched NEG/NCE pair. The UMAP comparison changes the classifier family. None alone reproduces the authors' full library or establishes an exact nonparametric t-SNE objective in our network.

## Validation before GPU production

Independent scalar/logit loss and gradient checks at near/mid/far distances; NCE beta-gradient finite-difference check; beta0 reproduces NEG exactly in loss and MODEL gradients; frozen scalar receives no updates; scalar zero weight decay verified. Toy noise probabilities and observed full-graph nonself sampling validated. Exact warm weights and sample/RNG streams match across arms; matched initial logits for NEG/NCE.

Default-off core path must remain bitwise identical. Isolate runtime, freeze loaded module hashes, bind mode/kernel/actual class ratio/beta initialization/data/sampler/seed/dose into admission and resume. Real-device mid-epoch resume twins must recover both model and scalar, optimizer groups/moments, scaler, schedule, RNG and loader state; wrong family or scalar configuration must reject before state restoration. Save scalar trajectory, gradient norms and exposure; no scientific result from a silently inactive scalar or bypassed branch.

Measure throughput and admit all three full60K arms within remaining cap and deadline, no automatic dose truncation. Per-arm cumulative cap1800s including checkpoint/endpoint work; shared cap7200s. Both GPU leases, global VRAM<30GiB, processRSS<48GiB. CPU scoring separately, frozen before training.

## Prospective quality and attribution

Primary candidate is NCE. Require equal-nine B250 gain >=.01 with positive paired95%CI versus BOTH UMAP-uniform and NEG-fixed. Require B2000 loss<=.005, every source B250/B2000 loss<=.01, sparse deciles8–10 mean loss<=.005 and each decile<=.01, continuity loss<=.005 against BOTH controls. Also require B250/B2000 mean and corresponding source/sparse/continuity retention against the existing Card013 ranked/fneg baseline. This prevents promoting an improvement that only repairs a weak new control. Use original250K common reference, full-D k15 truth and fixed panels/deciles, exactFP64 low-dimensional retrieval/ties and source-stratified paired2000-query bootstraps. No threshold changes after results.

Report all arms versus all controls, fixed budget and actual wall cost. NEG improvements are descriptive; do not retrospectively make NEG the primary candidate. Report local shape and radius as diagnostics, not extra routes to promotion. Fresh confirmation reserves remain closed unless the primary candidate passes an independent audit. Single training seed, development data; no stability or visible-band-removal claim.

10:06UTC prospective implementation clarification before any GPU run: positive PERM batches have1638 positives and14746 noise slots (m=9.002442); the final epoch block has414 positives (m=35.618357), epoch pooled ratio9.004891. Preserve these sampling semantics and record actual successful slot counts; beta is a constant classifier intercept, not an assertion of identical per-batch noise prior. No tail drop, rebalancing or beta offset. NEG/NCE use unclipped -log1p(a*guarded_radial)-beta; only UMAP retains the probability clamp. Scalar gradients are unscaled and finite-checked separately, model norm clipping remains unchanged, scalar has no gradient clipping. Root took over runtime repairs after runner session limit.
