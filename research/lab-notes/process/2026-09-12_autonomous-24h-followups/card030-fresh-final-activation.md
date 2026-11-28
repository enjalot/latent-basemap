# Card030: prevent inactive output regions during fresh training

Issued September12 10:33UTC under the autonomous window endingSeptember13 01:52:44UTC. Root owns preparation/launch/scoring. GPU cap3600seconds including canaries, preflight and output writes, each production arm<=1500seconds. Both leases, globalVRAM<30GiB, hostRSS<48GiB. Queue after029 when admitted; CPU work overlaps earlier GPU stages. No automatic larger run or slope sweep.

## Why this differs from the failed repair

Card019 changed the final hidden activation of an already-trained12M PCA head. It restored distinctions in a measured inactive region, but both continuations lost global quality relative to the original teacher. Card021's tiny output composition recovered local order without a large global loss. Neither result establishes whether a map trained with a nonzero negative slope from the start would be better. This is the remaining architectural question, with no second model required at inference.

The measured all-inactive final ReLU region motivates this pilot. Lu et al.2020 [primary paper](https://arxiv.org/abs/1903.06733) studies network death and initialization; He et al.2015 [primary paper](https://arxiv.org/abs/1502.01852) studies learned rectifiers and rectifier-aware initialization. Our one fixed final-layer LeakyReLU is neither paper's method, and their classification/theoretical results are not evidence that it improves map quality. The coherent gym connector has nonzero derivatives; do not claim this explains every band. Existing local-scale, mid-near and collision-negative failures remain unchanged.

## Two matched fresh heads

Use original Card013/Card010300K full-DINO1536 substrate, directed fixed15 graph and its exact random initialization: `init-card010.pt` fileSHA7d313c265cb659c954951d79ec395fa4d267f0f34a0bfb6aafe0dd23d5985825, actual parameterSHA589895f037d406ae. Fresh optimizer in both arms,2D output. Full same champion architecture, kernel(a1.9328,b.7905), batch16384, positivefraction.10, ranknegative75000, fneg1, neg_tanh4, constantLR.001, seed42, EXACT60000 successful positive-LR steps. No replay, anchors, local radii, shape floor, derivative or modified contrastive loss.

- relu: original final hidden ReLU.
- leaky: same final hidden layer with fixed negative slope.01.

All other activations and weights initially identical. Keep the original initialization even though it was designed for ReLU: this tests the isolated activation change under our existing recipe, not joint activation/initialization tuning. New matched ReLU is the primary comparator; the already-exposed Card013 baseline is a practical secondary control and drift check. Save20K/40K/60K snapshots and genuine step/epoch checkpoints. Bind stateless activation/slope, data/init, exact runtime and recipe into admission and resumable identity.

Reuse Card019's already-validated activation hook in a NEW isolated checkout. Require actual CPU save/load plus default-ReLU equivalence, changed negative-branch gradients, device activation divergence, real mid-epoch resume twin and wrong-activation rejection. Strict completion validation must inspect optimizer moments/counters, scaler/scheduler, all RNG states and actual loader continuation state, not only inference snapshots. Preflight actual fullgraph throughput; stop if unchanged2x60K dose plus prep/reserve cannot fit the cap. No shortened dose after outcome access.

## Primary question and guards

Original eval-common-v2 common250K reference, all10660 quality queries, full-D encoder15-neighbor truth; identical per-head input normalization and directFP64 low-dimensional retrieval. Primary: trained leaky equal-nine B250 gain>=.005 versus newly-trained ReLU AND source-stratified paired95%CI lower bound>0 (2000 draws,seed30030). This small practical bar reflects a same-parameter-count, single-forward architecture change; it does not revise any earlier gate.

Require B2000 equal-nine loss<=.005; all9source losses<=.01 at both budgets; original sparse8–10mean loss<=.005 and each decile<=.01; original1800query continuity loss<=.005. Also retain original Card013 baseline under these same practical guards. No absolute coordinate-stability claim for independently trained maps. The fresh029 query set remains unopened by this pilot.

On the fixed2048 uniform band panel and88 previously selected pile rows, report exact output multiplicities, final all-inactive counts, original encoder-neighbor recall and local covariance ratios under the SAME full-D input recipe for both heads. These are development diagnostics, not independent promotion routes. A zero baseline failure count is uninformative for prevention; eliminating equality alone does not pass. Benchmark actual single-head projection separately from training occupancy. Only a complete primary+guard pass and independent audit warrants a separately capped2M follow-up.
