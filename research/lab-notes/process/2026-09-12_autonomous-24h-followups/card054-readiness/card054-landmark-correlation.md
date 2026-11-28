# Card054 — landmark distances as a global constraint

Reserve pilot under the existing autonomous window ending 2026-09-13 01:52:44 UTC. CPU preparation first, after053 for GPU; no displacement of existing jobs. Two matched30K continuations must fit actual device throughput, a2400s card maximum,1000s per arm, remaining deadline, globalVRAM30GiB and RSS16GiB. Require1800s remaining before cost admission; otherwise stop without training. Charge canaries/preflight/retries/controller. No automatic dose shortening.

## Why this comparison

LMC (Gildenblat and Pahnke,2026; https://link.springer.com/article/10.1007/s10044-025-01585-9) correlates point-to-landmark distances. Card052 instead targets fixed PCA coordinates. This is a proposed neural minibatch adaptation, not the paper's coordinate optimizer, inverse-correlation weight or MiCS objective. Parametric UMAP already supports global correlation; we do not claim novelty. Our prior optional correlation branch had numerical failures and mixed-precision distance concerns, so it stays off.

## Fixed neural pilot

Same original300K DINO1536 graph, full local radii and original015 full3D60K parent as052. Two optimizer-reset continuations: ordinary and LMC. ConstantLR.0001,seed42,exact30K successful positive-LR updates, batch16384,pos.1,rank75000,fneg1,tanh4,binarytargets,deviceFP16 graph training. Save5K/15K/30K inference and true step checkpoints plus genuine epoch checkpoints.

Training-only pool200K rows,seed54054. Pick64 landmarks uniformly from its100K-row complement,seed54055. Bind ordered local/global IDs, exact stored FP16 inputs, full teacher/parent/runtime hashes. CPU FP64 Euclidean distances on the exact stored inputs are cached as FP32; no additional renormalization. No landmark overlaps a pool row or any heldout reference/query.

At each successful-update index s before its next attempted update, choose256 pool rows with replacement using a separate CUDA generator reset to seed54056+s. Retries after an AMP skip intentionally reuse that index's LMC sample. This stateless schedule resumes without hidden sampler state and must not consume graph or global RNG. Project the256 rows and64 landmarks through the current student in strict FP32, with gradients to BOTH sets of outputs. Compute Euclidean distances using sqrt(squared-distance+1e-12), flatten the256x64 matrix and minimize minus its Pearson correlation with the cached high-D distances. Use centered FP32 arithmetic; if either variance<=1e-12, return a differentiable zero and record the degeneracy. No inverse-correlation reweighting.

Freeze weight0.02 before outcomes. This bounded loss scale is a single pilot choice, not gradient matching or an optimized coefficient. Record raw/weighted loss, correlation, gradient diagnostics, attempted exposure and degenerate counts. New default-off callback is isolated to054's frozen runtime; existing core correlation, replay and all other auxiliary treatments remain off. Normal inference has no landmarks or added network layers.

## Prospective score and selection

Score original parent and both endpoints on original250K reference/10660 development queries. Primary LMC versus ordinary CPD gain>=.03 and positive paired95% interval,2000resamples seed54054, on the same900 disjoint pairs frozen before052 outcomes (seed52053 on fixed1800 panel). This is not fresh evaluation or independent evidence from052's panel; report it as development.

AND source/quality guards against BOTH ordinary and originalparent: equal9 B250/B2000 loss<=.005, every source<=.01, pooled sparse deciles8–10 loss<=.005 and each<=.01, continuityloss<=.005, radiusSpearmanloss<=.01. No post-hoc different strength or snapshot candidate. Full-pair CPD/linear reconstruction may be descriptive, not an independent-pair confidence interval. A pass licenses fresh confirmation only, not a public replacement or a band-removal claim.

## Required canaries

Independent CPU distance/row joins and scalar Pearson, finite gradient to both endpoints, zero-variance behavior, wrong pairing sensitivity and frozen selections. Actual GPU before/after epoch and midstep resume twins for both arms, wrong bank/weight/arm identity rejection, distinct exposed intervention and graph/global RNG unaffected. Full300K500/3500 timing with checkpoints must admit both unchanged30K doses. Loaded source isolation and all model/sampler/optimizer checkpoint fields remain mandatory.
