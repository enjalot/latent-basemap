# The 2M finishing gain is limited to part of the quality panel

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card073-scoring/`, `gsv:/data/latent-basemap/sandbox/card075-code/`, `gsv:/data/latent-basemap/sandbox/card075-train/`. [Archived scores, source, protocols and receipts](2026-09-13_card073-result-and-negative-policy/).

Card073's two arms completed the exact 60K successful extra updates from identical Card023 2M half-scale 3D parent tensors. Fresh AdamW, constant LR 1e-4 versus 1e-3. Both exports and resumable checkpoints passed strict validation; independent numerical score audit passed 1,464 checks. GPU occupancy 2,221.53 seconds, below the 3,600-second cap. **Overall gate FAIL; no promotion.**

| Metric | Original parent | High-rate finish | Gentle finish |
| --- | ---: | ---: | ---: |
| Equal-nine B250 | 0.76006 | 0.75930 | 0.77186 |
| R_NX AUC | 0.27591 | 0.27225 | 0.27444 |
| Trustworthiness@15 | 0.83778 | 0.83195 | 0.82797 |
| Continuity@15 | 0.86879 | 0.86691 | 0.86801 |

Gentle versus high-rate AUC gain is +0.00219, paired 95% CI [-0.00115, 0.00559]: below the +0.01 point bar and not established above zero. Gentle AUC also misses the required +0.005 gain over the parent. B250 improves 1.18 percentage points over the parent, CI [0.947, 1.413] percentage points, but T15 loses 0.00981 and breaches its 0.005 retention margin. That is a point-margin failure, not an independently established significance claim for T15. The 250K recall reference and 1,800-point co-ranking panel answer different questions. One trained pair and exposed queries do not establish seed robustness. Prior070's small-head positive finding remains valid within its failed practical screen; it does not establish transfer to2M.

## Next admitted work: one new negative-policy arm

Revisited the [Damrich–Hamprecht primary paper](https://papers.nips.cc/paper/2021/hash/2de5d16682c3c35007e4e92982f1a2ba-Abstract.html) and existing literature note0199. Sampling affects the effective objective, which motivates a policy test rather than another finishing-rate sweep. Earlier024/034 compared simplified fresh2D objective families; this new test is a matched2M3D continuation with the other terms held at their current recipe.

Card075 reuses the validated073gentle endpoint as control and trains ONE new uniform-negative arm from the same original023parent: LR1e-4,60K successful updates,fresh optimizer,same graph,radii andbatch. Disabling rank-window sampling ALSO removes its base negative multiplier `(2W/N)^.75`, which was approximately0.59460. Distance-band extra weighting and tanh cap remain. Rank-refresh RNG consumption changes too. This is a combined sampling/weight policy test, not an isolated claim about the sampling distribution, and not a reproduction of classicalUMAP. Uniform noise includes true graph neighbors; it is not ground-truth dissimilarity.

CPU sampler check8/8 and gate check5/5 PASS. Device midpoint/epoch resume and identity-rejection check9/9 PASS, plus exact-parent/FP32/AMP readiness. Full2M500/3500-step timing, with separately measured checkpoint serialization, projects1,184.35seconds for the complete60K arm plus an additional120-second reserve. Peak preflight globalVRAM8.46GiB. One-arm cap1,500seconds, whole-card cap2,400 including preparation/failed attempts/controller overhead. Both GPU leases, MemoryMax32GiB and the23:50:55UTC owner deadline bind. New runtime branch `card075-uniform-noise-policy` committed/pushed `a54b05f`; no core edit. Production began08:23:34UTC. Frozen scoring and independent audit automatically follow strict completion, with one terminal native wake. Primary and guards are fixed before outcomes; no public replacement from the trainer.

The [measurement article](http://gsv.local:5194/explorations-measuring-quality) now includes073 and explicitly separates recall gains from the failed broader-quality screen. Build, native route/reload and1100/400/320-pixel checks PASS. Local source commit `ce73f8b`, archived here. First browser invocation lacked the existing external `libasound` library path and failed before opening the article; rerun with the already-installed browser library path passed, no product-code workaround.

A parallel review of the old tangent failure found it already reconciled with an audited six3D-head FP64 successor. All canonical source/result hashes still match. Three2Dheads remain excluded for coordinate-fidelity reasons; originalv1 remains failed. No duplicate scan and no stronger semantic/band-causality claim.
