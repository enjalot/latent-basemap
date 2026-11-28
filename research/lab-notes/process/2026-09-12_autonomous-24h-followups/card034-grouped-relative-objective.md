# Card034 — grouped relative-neighbor prediction versus pair classification

Issued by root September12 12:30UTC within the owner's current24h autonomous authority. CPU preparation may proceed independently. GPU release is NOT yet given: root must audit implementation, freeze scorer/calibration and fit the whole unchanged pilot into the remaining window after the existing queue. Candidate cap7200 GPU-stage seconds including canaries/preflight/attempts, each arm1800 cumulative seconds; deadlineSeptember13 01:52:44UTC. No public default change.

## Evidence and question

Card024 learned normalization improves B250 recall, yet fails continuity against fixed normalization. Its152.48-fold coordinate expansion is not itself a numerical failure: Damrich et al.2023 report large parametric NCE/InfoNCE embeddings and compensating learned normalization. Our exact classifier after RMS matching is 1/(1+0.000356+1.94691*d^(1.581)), close in functional form to UMAP's1/(1+1.9328*d^(1.581)); optimization paths are still different. Do not claim a causal mechanism from this algebra.

The next distinct question is whether predicting a positive neighbor RELATIVE to competing candidates gives a better quality/compute tradeoff than independently classifying each pair. InfoNCE cancels a common additive logit offset within a group, so no global scalar is needed. This does not guarantee bounded coordinate scale or better global topology. Primary sources: https://arxiv.org/abs/2206.01816 (Eq4 and parametric discussion); https://github.com/berenslab/contrastive-ne/blob/master/src/cne/cne.py . Our generalized UMAP kernel and whole-pool grouped noise differ from the authors' Cauchy/in-batch implementation.

## New matched grouped sampler and three fresh arms

Reuse exact Card013300K full1536 DINO stored inputs, binary directed15 graph,2D architecture and fresh initialization589895f037d406ae. Three arms: grouped_umap, grouped_nce, grouped_infonce. Same seed42, constantLR.001, AdamW model weight decay.01, model grad-norm clip1, FP16 device bank/AMP, exactly60000 successful positive-LR updates. All earlier interventions off: ranked/fneg/tanh, anchor/replay/derivative, local scale, shape floor, activation changes, mid-near and density/correlation.

Each update consumes the next block of up to1638 graph-positive edges from a shared deterministic PERM stream. For EACH positive head i and tail j, draw exactly9 iid noise tails uniformly from allN-1 IDs except i, with replacement; actual graph neighbors and j remain eligible noise. A final short epoch block stays short and still has exactly9 noise tails per positive. Therefore all three new arms see identical positive groups and exactly9:1 exposure, including epoch tails. This is a NEW grouped sampling recipe; do not claim the new controls reproduce Card024's independently sampled noise heads or its fixed-size epoch tail.

Compute each group's head once and the10 candidate tails in one forward batch (head reuse is shared by every arm). Preserve gradients through the shared head; do not detach or silently change dropout/batchnorm behavior (architecture has neither). Save sampler digests, ordered group/row identities and actual positive/noise exposure at fixed early/middle/final probes. Use an independent noise generator and save all generator/permutation/cursor states.

Let phi(d)=1/(1+a*(d^2)^b),a1.9328,b.7905, using the existing verified finite distance/zero-gradient contract identically across arms.

- grouped_umap: mean binary cross entropy for one positive and9 noise slots using phi; preserve the current UMAP probability clamp.
- grouped_nce: mean stable binary-logit loss, logit=log(phi)-beta. Beta starts0, own AdamW LR.001/zero weight decay, finite unscaled scalar gradient; preserve the Card024 scalar convention.
- grouped_infonce: mean over groups of logsumexp(log(phi) for all10 candidates)-log(phi_positive). NO extra learned scalar, no false-negative filtering, no omitted positive in denominator, no additional temperature.

Before any GPU production, freeze ONE multiplicative InfoNCE loss coefficient to match initial MODEL gradient scale to grouped_umap. Use16 predetermined CPU64-group batches drawn only from the training graph, actual storedFP16->FP32 inputs and the shared initial weights; coefficient = sum of per-batch UMAP global-L2 model gradient norms / sum of InfoNCE norms. Record every norm and the coefficient; fail on nonfinite/zero values. This is a declared optimization-scale calibration at initialization, not a quality-based tune or equality of later gradients. Keep NCE's existing scale unchanged. Production/scalar canaries must use this exact coefficient. No retuning after outputs.

## Implementation and verification

Prefer a self-contained experimental trainer using the existing model architecture and saved-checkpoint export, in a NEW isolated worktree. Do not edit active Card029/030/032/033 runtimes or the live core. If reusing core hooks instead, default-off equivalence and true runtime isolation remain mandatory. Every scientific setting, data/init/calibration/runtime hash and sampler/arm identity must bind resume.

Independent CPU checks: loss/gradient against explicit scalar group calculations; beta0 NCE/fixed-logit equivalence; InfoNCE additive-logit-offset invariance and group-permutation invariance; wrong positive index/pairing changes loss; gradients include the shared head; repeated head forward and shared-head forward give identical accumulated gradients; noise is uniform nonself on a small exhaustively enumerated fixture; genuine final short group obeys9:1; three arms use identical sample streams.

Mandatory real-device full-data canaries: each intervention active; exact initial weights; continuous versus genuine mid-epoch resumed training bitwise equal, including an epoch boundary and NCE scalar/Adam/scaler state; wrong objective, coefficient, seed, data or scalar identity rejects before restore. Save20/40/60K snapshots and genuine step+epoch checkpoints. Completion verifies60K successful positive-LR steps (AMP skips separately charged), finite positive constant LR, all checkpoints/snapshots, full optimizer/scaler/RNG/loader state, real9:1 exposure and runtime hashes. No accepted manifest-only completion.

Measure full training path at two doses with checkpointing to separate setup; include graph/PERM setup, checkpoint/endpoint work and conservative reserve. All3 unchanged60K arms must fit7200seconds,1800s/arm, globalVRAM<30GiB,RSS<48GiB and remaining owner window. Both leases; CPU scoring outside lease. No automatic reduced dose, alternate seed or added noise-count sweep.

## Frozen primary and guards

Only grouped_infonce is a prospective candidate. Original250K common reference,10660 queries, exactFP64/tie-aware low-D recall, original full-D15-neighbor truth and encoder-radius deciles/1800 continuity panel. Primary B250 equal-nine gain>=.01 with source-stratified paired95%CI lower>0 against BOTH newly matched grouped_umap and grouped_nce. Require equal-nine B2000 loss<=.005, every source B250/B2000 loss<=.01, sparse8–10 mean loss<=.005 and each sparse decile<=.01, continuity loss<=.005 against BOTH. Require the same practical retention guards versus original Card013 baseline, at both budgets. AND every gate; single seed/development only. NCE is a control, not an alternative promotion route.

Report all three controls, actual inference/model-forward work and wall cost; output RMS, radius/shape and all prior024 comparisons are descriptive. Scale-invariant retrieval improvements do not by themselves establish removal of visible bands or stable updates. A complete pass and independent audit are required before any fresh confirmation or larger allocation.
