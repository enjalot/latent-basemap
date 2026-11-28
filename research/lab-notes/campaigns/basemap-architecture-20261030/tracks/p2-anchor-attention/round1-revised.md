# P2 revised — gated anchor features and a test of dynamic latent mixing

**Status: revised research proposal, not execution admission.** This replaces the prospective experiment in [round1-proposal.md](round1-proposal.md), which remains frozen. It answers the [independent review](../../reviews/p2-anchor-attention/round1-review.md). Evidence boundary: **2026-10-30 03:36 UTC**, incorporating [the coordinator update](../../evidence/context-update-0336.md); this is not a claim that later live reports remain pending. No GPU, corpus, trained-model, queue, controller or protected numerical-role work was performed. New numerical checks are tiny synthetic CPU calculations only. The original [primary-source bibliography](sources.md) and [math note](math.md) remain historical supporting artifacts; where their prospective recipes differ, this revision governs.

The useful architectural opportunity is a **persistent pointwise map with a supervised 32D internal geometry and reusable named local charts**. Anchor-conditioned features and learned pooling might make this affordable. The narrower attention hypothesis is that **one dynamic eight-slot self-attention block improves this map over a parameter-matched residual joint MLP receiving the entire same slot interface**. The first cross-attention is exactly fixed-query gated pooling. A third direct-code MLP tests the whole feature/pooling package. Neither comparison establishes a general expressive separation from MLPs or kernel models.

## 1. Evidence, contract and scope

The large MONET model's 307-record final-ReLU collapse motivates a smooth residual stem and direct input path, not attention by itself. The matched small native-3D gains at clean1M are already positive in both spaces: B15 +3.237 pp MONET and +2.075 pp OpenAlex. They support a 3D endpoint, not an attention forecast. Dense MONET fine recovery remains low. Fitted higher-dimensional t-SNE/UMAP window results are objective/dimension diagnostics, not evidence of neural unseen generalization. Direct source-relation losses and chart IDs change the inconsistent-teacher-coordinate assumption; they can still fail through an inadequate surrogate or insufficient support.

The relevant existing neural routing context is the **retained A4M small neural 2D overview**: clean1M, 16-window source15 coverage 79.60% OpenAlex and 91.16% MONET, mean loaded rows 62,515 and 62,540. Its 64-window coverage/payload is 68.90%/15,666 and 86.65%/15,699; registered overlap raises these to 77.68%/28,984 and 91.58%/28,982. At 256 windows the corresponding coverage is 56.11% and 79.61% before overlap. These are contextual A4M results; P2's fresh A1M controls supply the matched comparisons.

The native 65,536-support atlas uses a different insertion contract and clean262,144 population. Its overview coverage, 192 MiB support and roughly 106/171 ms warm insertion times must not be transferred to neural routing. New MONET local3D-minus-local2D B15 +3.024 pp and global-root dimension B15 +4.110 pp at that population are separate dimension contrasts, not local3D beating global3D. No later unpublished or pending result is needed to choose this proposal.

**F:** `f_theta(x)` returns one frozen global 3D coordinate. **A:** `g_theta(x,j)` returns a frozen coordinate in named chart `j`, plus a frozen routing/frame convention. Both are pointwise in the arriving record. There is no attention over arbitrary arrivals, source-neighbor retrieval, live occupancy rebalance, moving memory or arrival optimization. Permutation equivariance of an arbitrary-batch Set Transformer would not suffice: adding a record can change every output. The set processed here consists only of features constructed from **one** record.

## 2. Exact architecture and the clean three-arm roster

All arms receive the same canonical `x: [B,768]`. A common stem uses affine `768→256`, SiLU, then two blocks `h←h+SiLU(affine256→256(h))`. The initial code is

`u0 = affine256→32(h) + affine768→32(x)`.  

The direct path bypasses one known dead-feature route; it does not guarantee injectivity. All learned root and fixed-ID chart coordinates factor through `u0`, so their input Jacobian has rank at most 32 where differentiable. If two inputs have identical `u0`, these coordinates and the arm's own code-based route are identical. The separate common source-centroid router in §6 reads canonical x directly and need not share that collision; it does not restore information to either learned coordinate function.

| Stage | A: dynamic latent mixer | B: primary full-interface control | C: direct-code contextual control |
|---|---|---|---|
| Stem and `u0` | Same module shapes and initial bytes | Same | Same |
| Anchor feature bank | 64 codes `c:[64,32]`, labels `e:[64,16]`; relation features `[u0−c,(u0−c)^2,sum((u0−c)^2),e]:[B,64,81]`; shared SiLU MLP `81→64→64` | Same | Absent |
| Initial read | Eight learned slots `[8,64]`, two-head pre-LN cross block to `[64,64]` tokens; result `Z1:[B,8,64]` | Same | `u0→affine32→128→SiLU→affine128→512`, reshaped `[B,8,64]` |
| Mixer | One two-head pre-LN SAB, `Z2:[B,8,64]` | `v=flatten(LN64(Z1)); Z2=Z1+reshape(affine32→512(SiLU(affine512→32(v))))` | No further mixer |
| Code and root | `p=affine512→32(flatten(Z2))`; `y=affine128→3(SiLU(affine32→128(p)))` | Same | Same |
| Root parameters | **462,371** | **462,339** | **452,579** |

Each attention block has Q,K,V,O affine maps `64→64`; head width 32; a residual FFN `64→128→64` with SiLU. Cross blocks have separate query, key/value and FFN LayerNorms; SAB has attention-input and FFN LayerNorms. Residual order is `Z'=Q+attention(LN(Q),LN(KV)); Z=Z'+FFN(LN(Z'))`. There is no dropout or BatchNorm. The token MLP has SiLU after both affines. There is no final coordinate activation. This explicitly binds a small implementation detail previously left implicit.

B's replacement has **33,440 parameters**: 33,312 in its two affines plus 128 in shared width-64 LayerNorm. A's SAB has 33,472. B preserves the complete `Z1` through its residual; it has no irreversible `64→8` per-token compression. Its residual map can nevertheless become noninjective. C's replacement processor has **70,272 parameters** and receives all the information available to A/B's anchor bank. It is 2.12% smaller overall. This is one concrete comparable MLP, not an optimality theorem.

**Shared means identical initialization, not frozen identical features.** A/B start with byte-identical stem, `u0`, anchors, labels, token MLP, initial slots, cross block, final code projection and root decoder. C shares all modules it possesses. End-to-end training lets these common front ends diverge. A versus B estimates the effect of the mixer intervention **including the upstream adaptation it causes**; it does not hold realized learned tokens fixed. If that distinction later matters, a frozen-feature diagnostic is a separately funded intervention, not an unreported interpretation of this comparison.

Anchor codes initialize from `u0` of 64 deterministically selected training IDs, shared by A/B; they subsequently become independent parameters. They are not certified source landmarks and no training source vectors remain in the exported model. Named module seeds determine Xavier-uniform affine weights with zero biases; LN scale/bias are one/zero; slot and label parameters use Normal(0,0.02). All shared tensors are copied from one initialization artifact and hashed before fitting. Model-specific mixer initialization is declared, not claimed equivalent.

The earlier compressed-token control and altered-stem MLP are removed from the initial roster. They remain possible cost-frontier designs, not attribution controls. The attention-only `lambda=0` arm is removed rather than expanding the roster: it cannot establish an architecture-by-objective interaction without a corresponding B arm. Every retained arm uses the same auxiliary objective.

## 3. What the attention computes exactly

### Fixed-query cross-read equals normalized gated pooling

For one head, let `t_k=LN(T_k(u0))`, and let the initial slot query be `q_s=LN(L_s)W_Q+b_Q`. At frozen inference `q_s` is constant. With `K_k=t_k W_K+b_K`, `V_k=t_k W_V+b_V`, define

```text
g_s = W_K q_s^T / sqrt(32)                # [64]
a_sk = exp(t_k g_s) / sum_l exp(t_l g_s)
o_s = (sum_k a_sk t_k) W_V + b_V.         # [32] per head
```

The key bias adds the same scalar to all logits for a slot and cancels. The affine value projection commutes with weighted pooling because weights sum to one. The output projection, constant slot residual and rowwise FFN preserve the identity. Eight slots and two heads are **sixteen normalized learned scalar gates** over input-dependent token features. Each gate is a tokenwise numerator/denominator sum followed by division. The gate rankings may change with `u0` because the token features change; this is not a claim that rankings are fixed across records.

The initial read remains useful adaptive pooling, but it does not require online comparisons with a separately varying query. A and B deliberately retain it. Only A's subsequent SAB forms `q_s(Z1_s)·k_t(Z1_t)` between input-dependent summaries. This tied bilinear score and normalization are the dynamic mixing hypothesis. A joint MLP sees the same `Z1` and can approximate such interactions; no finite-parameter expressive or learning-efficiency separation is established. The [GATv2 paper](https://arxiv.org/pdf/2105.14491) concerns a different static-additive-score limitation and provides no theorem selecting A over B.

### Anchor features are a structured quadratic bank

Write the first token affine's weights on signed, squared, total-distance and label features as `A_io,B_io,gamma_o,E_lo`. With `D_io=B_io+gamma_o`, its preactivation is exactly

```text
v_ko(u) = sum_i D_io u_i^2
        + sum_i (A_io - 2 c_ki D_io) u_i
        + b_o - sum_i A_io c_ki + sum_i D_io c_ki^2
        + sum_l E_lo e_kl.
```

Thus the feature stage is an anchor-conditioned diagonal quadratic bank followed by shared nonlinearities. The signed differences alone recover `u0`; the summed square is redundant with the individual squares. More tokens add computation and a parameter-sharing bias, not new source information. C tests whether this structured expansion plus gated pooling earns its cost over a direct function of `u0`. If A and B both beat C, the test still cannot separate the quadratic bank from pooling; it supports the package, not either component alone.

### Fixed-memory alternative remains exactly an MLP/kernel layer

For the original minimal model, `softmax(qK^T/tau+b)V` with affine `q=xWq+bq` is exactly a factored affine–softmax–affine layer. Its logit weight rank is at most the query width. Also

`q·k/tau+b = -||q-k||²/(2tau) + ||q||²/(2tau) + ||k||²/(2tau)+b`.

The query-only term cancels, giving a normalized Gaussian RBF with center amplitude `exp(||k||²/(2tau)+b)`. Equal amplitudes require tying `b=-||k||²/(2tau)`. The Jacobian is `V^T(diag(a)-aa^T)K/tau`; missed key directions, equal values and saturated weights can all collapse distinctions. This form gets no additional compulsory fit. Self-attention entirely among fixed memory parameters can be compiled offline; attention to retrieved source neighbors has index/search costs and a different deployment contract. These alternatives remain viable when their actual kernel, bypass or lookup benefit is the question.

Set Transformer's learned-seed pooling followed by SAB ([§3.2, equations 11–12](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf)) is the closest pattern here. [Perceiver](https://proceedings.mlr.press/v139/jaegle21a/jaegle21a.pdf) motivates a small latent processing interface, but its large-input advantage does not automatically justify expanding one 32D code into 64 tokens. [Perceiver IO](https://arxiv.org/html/2107.14795v3) motivates requested chart queries; it does not prove atlas quality.

## 4. Bound training recipe and successful-event replay

This is a fresh shared recipe, not a claim to replicate an incumbent's adaptive-negative trainer. The source support is the declared existing **A1M training-family role**, with its existing graph, preprocessing and exclusion manifests. No new corpus or source graph is requested. All manifest identifiers and software/build fingerprints must be materialized before a future pilot; absence blocks admission, not license to improvise after outcomes.

**Input APIs.** `place_canonical(x768, chart_id)` accepts the exact canonical FP32 output of the versioned existing preprocessing pipeline and applies no second PCA or additional normalization. `place_raw(raw_encoder_vector, encoder_fingerprint, chart_id)` applies that preprocessing exactly once, then calls the canonical API. OpenAlex and MONET have separate immutable fingerprints; wrong dimensions/fingerprints are errors. MONET's raw 1536D PCA wrapper and canonical 768D path must agree exactly on the canonical tensor. Root, `p`, memberships, requested chart coordinates and displayed frame coordinates are all qualified outputs.

**Loss.** Both display and 32D code use `s=sum((z_i-z_j)^2)`, `q=clamp(1/(1+s), 1e-7, 1-1e-7)`, and binary BCE. Use FP32 distance, kernel, log and reduction arithmetic; clamp has zero derivative outside its interval. A zero pair distance has zero coordinate gradient. Reject nonfinite intermediates; do not silently turn NaNs into apparently valid events. This is the explicit `a=b=1` radial recipe, not every current trainer kernel. Root loss is `mean_events(BCE3 + 0.25*BCE32)` with one fixed multiplier for A/B/C. No arm-specific loss calibration enters training. A fixed multiplier can favor a particular optimization regime, so all conclusions remain conditional on it.

Each scientific batch has **16,384 ordered pair events: 1,638 positive and 14,746 negative**. Positive graph edges are sampled with replacement proportional to their frozen existing edge weights, then receive label 1; this is weight-as-sampling, not double weighting. Uniform negatives draw nonself endpoint pairs from the A1M training IDs and receive label 0. They are not filtered by the learned map. An occasional source neighbor can consequently receive a negative label; log this known surrogate noise. All loss sums divide by the total scientific event count, not a varying microbatch size.

`events(seed, successful_update_id)` deterministically produces the ordered IDs/labels using a versioned counter-hash sampler and frozen canonical ID/edge ordering. Initialization seed is 2026103001, root events 2026103002, chart events 2026103003, router construction 2026103004, and training/validation ID selections 2026103005 with separate role tags. Counter draws hash UTF-8 protocol/version and role tags plus little-endian uint64 seed, update, event, endpoint and rejection-attempt indices. Uniform integers use rejection sampling; positive edges use a canonical float64 cumulative distribution and a 53-bit uniform variate. Positive events precede negative events in each batch. The source edge-weight bytes, sampler implementation, seeds and manifests are hashed. Every complete event batch contributes to a cumulative SHA256 witness; save it at each checkpoint, together with the first/last batch hashes and fixed selected intermediate witnesses. Matching a successful count without matching this exposure is insufficient.

Use FP32 parameters, gradients and Adam moments, **no AMP and no TF32**. Attention logits divide by `sqrt(32)`, with max-subtracted softmax; LayerNorm epsilon is **1e-5**. AdamW uses `lr_max=1e-3`, betas `(0.9,0.999)`, epsilon `1e-8`, weight decay `1e-4` on affine weight matrices only; no decay on biases, normalization, anchors, labels or initial slots. Clip the global gradient norm to 1.0 after accumulating the complete batch. Warm up linearly for 4,096 committed updates; then cosine-decay to `1e-5` at the fixed horizon **650,874**, with no restart at short checkpoints. Learning rate is a function of the attempted batch's **successful-update ID**. Continuing a prefix restores parameters, optimizer, scheduler, sampler, counters and relevant RNG states exactly.

```text
s = committed_updates
E = events(event_seed, s)                 # retain unchanged until commit
for attempt in {0,1}:                    # at most one deterministic replay
    restore last committed parameters, optimizer and counters
    zero_grad()
    for consecutive event slice of E:    # fixed order, registered slice size
        evaluate endpoints pointwise; accumulate sum(loss)/16384
    if any loss/gradient/gradient_norm is nonfinite:
        restore committed state; continue
    clip_norm; tentative AdamW step at lr(s)
    if parameters or optimizer state are nonfinite:
        restore committed state; continue
    commit E hash and exposure counts; s += 1; break
if neither attempt commits: abort this paired comparison at last common prefix
```

The second attempt uses the **same** arithmetic and events; it is a diagnostic replay, not a hidden precision, clipping or learning-rate rescue. It is likely to repeat deterministic failures. No event is consumed on failure; no skipped batch is relabeled as success. A scientifically different rescue requires a new registered recipe and matched restart, outside automatic continuation. A successful arm can retain its longer checkpoint, but paired claims use only the common committed event prefix. Count all failed work against the budget.

The initial 512-event microbatch limits the maximum independently evaluated endpoints to 1,024 per slice; the full update still has up to 32,768 endpoint occurrences. No dropout allows duplicate endpoint evaluation to represent the same mathematical map. Before the timed pilot, a bounded cost-only probe tests common slice sizes `{512,1024,2048,4096,8192,16384}` for 32 updates each, rejecting sizes above the memory cap. Choose the valid size minimizing projected total A/B fit time, with ties favoring the smaller size; C must use that size or be omitted. Record the size before fresh fits start. Accumulate slices in ascending event order, with each slice sum divided by 16,384. Endpoint deduplication or a different accumulation order is not silently enabled midrun. All probe work is charged, and final fits restart from the shared initialization. This procedure admits a feasible implementation from cost information only, without using quality results.

## 5. Geometry and utility gates that rescaling cannot satisfy

The old primary “10% lower raw pair loss” gate is withdrawn. With `q=1/(1+s)`, one positive at squared distance 1 and nine negatives at squared distance 4 have mean BCE 0.2701439142. Multiplying all codes by two reduces it to 0.2155059509, **20.23% lower with identical ranks**. A correspondingly scaled distance router also makes identical assignments. Raw loss alone therefore establishes surrogate fit/calibration only.

**Primary code-geometry endpoint.** On a predeclared exposed-development panel of 4,096 queries and 16,384 separate reference records, compute source and code neighbor overlap at `K={64,256,1024}`. Keep the same IDs, source metric, exclusions and distances across arms. For `M` eligible references and `Q_K` the mean overlap fraction, use `R_K=(Q_K-K/M)/(1-K/M)` and the equally weighted mean of these three `R_K` values. Complete cutoff ties are retained; fractional membership summing to K in each space gives expected overlap under independent tie breaking, and tie sizes/full-tie-expanded diagnostics are also reported. This avoids an arbitrary stable-ID tie advantage. A ≥**1.0 pp** A-minus-B improvement with paired query-family 95% interval excluding zero is the registered scale-invariant mechanism gate. Report K=15 and 4096 as additional diagnostics, not opportunities to replace the primary score. A pure positive scalar rescaling leaves this endpoint unchanged.

**Loss diagnostics.** Freeze validation pair IDs before outcomes. Report unweighted means for positive, near-negative and other-negative strata and the explicit 1,638:14,746 mixture. “Near” means source similarity above a fixed training-calibration 99th percentile among uniform negative events, not an assertion of exact source-neighbor rank. Also fit one positive scalar per model on **training-calibration pairs only**, selecting the least BCE among `scale=2^(i/8), i=-32,…,32`, with ties choosing the scale closest to one. Report the frozen scalar's heldout BCE, its strata and whether the fit hit a grid boundary. This diagnostic does not change deployed coordinates or select a quality checkpoint.

**Actual 3D utility.** On the same predeclared 4,096 queries and clean1M full reference population, require a useful A-minus-B B15 margin **+0.5 pp**, with paired interval excluding zero, while the lower interval bounds at B250/B2000 exceed **−1 pp**, and the upper zero-B15 harm bound is below **+1 pp**. The three relative full-population budgets (.01%, .1%, 1%) must each exclude worse than −1 pp harm. Predeclared sufficiently supported source-region and support-distance cohorts must exclude B15 harm worse than −2 pp; small cohorts remain uncertain rather than silently excluded. Both 81,920 and 163,840 checkpoints are reported; the second is the primary screen endpoint, and first-checkpoint-only success is not a pass. If only the smaller pre-outcome horizon is affordable, it is a shorter, explicitly weaker screen.

Retain complete ties, exact distinct-input collisions, zero/inverse-budget tails, false-neighbor severity, fitted/unseen separation, RNX/trustworthiness/continuity diagnostics and source-region cohorts. The code rank panel is an exposed development diagnostic, not a protected confirmation role. Query-family uncertainty conditions on the fitted model and population; it is not seed robustness. A code-geometry pass without a 3D utility pass leaves the user's map objective unmet. A 3D pass without the code gate can still be a useful map, with the stated coarse-geometry explanation unsupported.

Training exposure audits report distinct positive/negative endpoints, repeated mass, source-region coverage and per-anchor usage. Target ≥90% of training support receiving positive events and ≥80% in every sufficiently populated frozen training cohort. Failure leaves support adequacy unresolved; it does not establish an architecture-family negative.

## 6. Atlas experiment: common route and events, separate own-route question

The shared chart decoder is unchanged: concatenate `p:[32]` with a requested chart embedding `[16]`, affine `48→64`, cross-attend to that point's `Z2:[8,64]`, then affine `64→3`. Its **37,187 parameters**, including 16 embeddings, are the same in A and B. Both arms therefore retain an attention chart decoder. This tests the effect of root representation/mixer choice on a common decoder, **not an attention-free atlas**.

The causal chart experiment freezes both root encoders. Build **one common training-only source-centroid router**, independent of either learned root: fit 16 Euclidean centroids in the existing canonical 768D input on the same deterministic 65,536-ID subset of A1M training support, k-means++ with fixed seed and at most 20 Lloyd iterations. Tie by immutable centroid ID; empty clusters retain their previous centroid. Export the resulting 16 centroids and their squared norms. These are trained centroid parameters, not a source-neighbor index or a retained list of support vectors. The common rule is nearest-two membership and nearest-one default chart; it never rebalances with arrivals. Its ≈48 KiB centroid state and ≈24,576 leading distance-dot-product FLOPs/point are charged to **both** deployments. A weak common route would limit the atlas result; it is not assumed to improve coverage.

For common chart training, restrict the same existing positive graph to endpoints with a common membership. Sample eligible original edges proportional to original weight; select one common chart uniformly. Thus each edge's total positive mass is counted once, rather than duplicating it for every shared membership. Negative events first draw a chart from the fixed eligible-positive chart-mass distribution, then two nonself training members uniformly from that chart. Use the same 1,638/14,746 counts, loss kernel, chart-event sampler, successful replay and shared chart-decoder initialization in A/B. Root/encoder parameters stay frozen. Chart fits use 65,536 successful updates, the same optimizer settings with a separate chart schedule of 1,024 warmup updates and cosine decay to `1e-5` at 65,536. There is no auxiliary p loss during frozen-encoder chart fitting. Each chart must have at least 1,024 distinct eligible positive endpoints before fitting and at least 80% of its training members must receive positive supervision by the registered endpoint. A failed threshold is an explicit support-limited chart cell, not a dropped hard region; no eligible positive edge makes its fit invalid.

| Contrast | Route/candidates | Training chart events | Meaning |
|---|---|---|---|
| A versus B global | Entire same reference population | None | Dynamic root mixer intervention, including learned upstream adaptation |
| Each root/all → root/common window | Identical common router | None | Filtering/coverage effect |
| Each root/common window → its chart/common window | Same exact eligible records | Same chart events across A/B | Local decoder geometry conditional on that route |
| A-chart versus B-chart, or their geometry increments | Identical common router and endpoint exposure | Identical | Effect of the root representation on the same attention-decoder recipe |
| A-own versus B-own code routers | Different frozen learned-code routers; declared payload curves | **No own-router decoder fits in this roster** | Whole routing-system coverage/loading, not chart geometry or isolated attention |

Own-code routing is separately measured with training-only centers at `J={16,64,256}`, nearest-one and nearest-two candidate memberships, and actual loaded-row distributions. Compare coverage-versus-payload curves only on their common observed payload domain; an unequal-load result is not called matched. Do not interpolate a favorable target after inspecting recovery. Report the fixed policy points, and declare a desired payload target before outcomes if a single comparison is needed. The retained A4M neural tree is contextual because its support differs; a fresh B router is the matched A1M baseline. Larger J changes chart count, occupancy and exposure; fixed J=16 at clean1M does **not** establish useful local resolution at 100M.

For every view retain full-reference source truth and `1−R_B=(1−C)+(C−R_B)`, with C, R, exclusion and geometry loss separately. Do not redefine truth inside a chart. Report loaded-row p50/p95/p99, occupancy, retained/excluded edge mass, boundary/interior cohorts and duplicate cache bytes. Per-chart similarity frames fit only training support and then freeze; raw within-chart ranks are invariant to a nonzero similarity scale. Frame alignment can differ across arms because their roots differ; it is a display convention, not hidden neighborhood improvement. Report raw/displayed overlap disagreement and interpolation at `t={0,.25,.5,.75,1}`. Default chart changes can be discontinuous at frozen boundaries even though a fixed `(x,j)` output is persistent.

## 7. Complete cost and deployment account

All FLOPs below count leading matrix multiply-add arithmetic only, not softmax, normalization, nonlinearities, routing, preprocessing, loading, indexing or rendering. They are derived counts, **not timings**.

| Root | Parameters | FP32 parameter bytes | Ordinary FLOPs/point | Folded fixed-query export FLOPs/point |
|---|---:|---:|---:|---:|
| A | 462,371 | 1,849,484 | 4,064,000 | 3,146,496 |
| B | 462,339 | 1,849,356 | 3,588,864 | 2,671,360 |
| C | 452,579 | 1,810,316 | 901,888 | Same |

A's SAB uses 540,672 FLOPs; B's replacement uses 65,536. Equal parameters are not equal compute. Frozen-query folding saves 524,288 score FLOPs and 393,216 value-read FLOPs in A/B. It folds query/key factors into sixteen gates and applies value maps after pooling. Original factorization still affects training. Floating-point reassociation need not preserve byte equality: a folded export is a **separately versioned map**, requiring its own complete numerical/quality qualification, not a drop-in claim of unchanged coordinates. The primary future scientific path is the ordinary implementation. No saving from compiling the quadratic feature bank is assumed.

One chart adds 188,800 FLOPs and 148,748 parameter bytes to each root; a jointly requested second chart with shared dynamic K,V adds 57,728 FLOPs. Thus A root+one chart is 499,558 parameters/1,998,232 bytes and 4,252,800 ordinary FLOPs. The common source-centroid router adds 49,152 centroid bytes, 64 norm bytes and frame/ID metadata; optional own-code centers are separately charged. MONET's existing 1536×768 FP32 PCA adds 4.5 MiB plus mean/state. There is no corpus source-vector or neighbor index in placement state.

The relation-token tensor alone is 16 KiB/endpoint. At 16,384 pairs and 32,768 independent endpoint occurrences it would occupy **512 MiB**, before the `[64,81]` relation tensor, QKV, FFN saves, gradients, optimizer, buffers and workspace. A 512-event accumulation slice has at most 1,024 endpoints: 16 MiB of tokens, but **not** a 16 MiB complete training-memory claim. Measure actual peak allocated/reserved GPU memory and CPU loader RSS at the final cost-admitted slice size, unique endpoint counts, forward/backward wall time, and successful events/sec. Training optimizer/gradient state is roughly 16 bytes/parameter before activations. Any caching, recomputation or deduplication becomes an explicit cost/implementation variant.

Persistent root+two-chart coordinates use 36 bytes/record; two uint8 chart IDs plus uint64 stable ID give **46 bytes/record before index/container overhead**, versus 20 for root+ID. Recomputing local coordinates requires the input vector to be available and incurs serving cost. Root-only retrieval, chart candidate indexes, transfer and rendering remain separate measured costs.

Export tests cover raw/canonical APIs; root, code, memberships, all 16 requested chart outputs and frame-transformed outputs; singleton, reordered, repeated, mixed-batch, boundary and reload cases. Freeze weights, preprocessing, router, tie rules, frames and library/kernel configuration. Exact batch/order persistence must pass on the **actual** serving path. A fixed internal chunk shape may pass; if it does not, use the qualified canonical per-record path and charge that latency. Do not substitute a numerical tolerance for the exact contract or time an unqualified fast path. Folded and ordinary export comparisons additionally report numerical drift and quality under their distinct version IDs.

Future timing begins at the declared raw encoder output and includes normalization/PCA, model loading where appropriate, root, route and requested charts. Report cold/warm B=1,32,256,1024 plus catalog placement throughput; measure both complete API and attributed components. CPU clustering, event construction/hashing, projection, frame fits, source truth/profile work, checkpoint/coordinate bytes and failed attempts are charged. This session measures none of these corpus-serving quantities.

## 8. Six-hour future card with pilot-first admission

The requested maximum remains **6 GPU-stage hours inside the entire 48-hour portfolio**, with ≤40 CPU core-hours and ≤1 GiB retained *new* artifacts forecast, not guaranteed. Existing referenced assets are not counted as newly produced but their dependencies remain disclosed. Scratch peaks and free-space floors require admission. Latent arrays for a million records are not silently retained; charts recompute frozen root activations unless a separately charged cache is admitted.

Before quality results, a cost-only pilot uses scratch copies of the declared training recipe: 512 warmup and 4,096 timed successful updates per admitted arm, complete event slices and loss/gradient accumulation, plus export checks. Pilot work counts against the six hours; no development metric is inspected. Discard its weights and restart scientific fits from the shared initial artifact. The pilot reports per-arm rates, actual working set, loader cost and projection estimates. Admit only if predicted total is within the card with a 20% rate/overhead allowance and memory stays below 80% of available GPU memory. Inadequate admission is not an attention failure.

**Initial card: at most 2 hours, OpenAlex.** Reserve 0.15 h qualification/pilot, 1.20 h fits, 0.35 h projection/profiles and 0.30 h overhead/failure allowance. A/B at 163,840 each require about **75.85 successful updates/s** at a common aggregate-rate approximation; adding C requires 113.78/s. Actual prediction is `sum_arm(updates/rate_arm)`, not the average of reported rates. Two checkpoints are 81,920 and 163,840. If the pilot cannot fit C, drop C **before outcomes**. If A/B at 163,840 cannot fit, predeclare the common 81,920 endpoint; if even that cannot fit, stop the card as resource-limited. Do not keep one arm's longer work and call it matched. No fourth root fit or unilateral lambda-zero arm is admitted.

**Conditional card: at most 4 additional hours.** A useful root result or a specific unresolved mechanism/utility tradeoff can justify continuing; an unchanged dominated pair does not automatically consume it. Reserve 2.70 h root fitting, 0.70 h paired charts, 0.40 h profiles and 0.20 h qualification/failure allowance. The primary root priority is the **same A/B pair**, not whichever contextual arm happened to win. Continue the OpenAlex pair to 650,874 with the saved full-horizon schedule, then fit both MONET prefixes to 163,840 if the measured card permits. With both OpenAlex 163,840 prefixes already available, those priorities require respectively **974,068** and **1,301,748** remaining updates: equivalent common rates 100.21/s and 133.92/s within 2.70 h. Full MONET 650,874 endpoints would require 2,275,816 remaining updates overall, or **234.14/s**, and are **not promised** by the smaller-prefix forecast.

Paired common-router chart fits at 65,536 updates each need about **52.01 updates/s** in the 0.70 h chart slot, including frozen-root forwards. They run only if both global representations are valid and the measured complete remaining budget permits them. If costs exceed admission, preserve the primary equal-event global comparisons, omit the third contextual root first, then defer charts/extra transfer depth rather than starving one architecture. Record unexecuted cells as such. No full 69.7M projection, seed sweep, 2D×3D grid or promotion claim is included. The exact reduced roster and common horizons are frozen from cost information before their relevant quality outcomes, with all changes logged.

## 9. Interpretation and residual objections

- **A beats B in 3D and scale-invariant code geometry at acceptable measured cost:** evidence for this dynamic latent mixer over this residual MLP under this fixed feature, objective, support and training recipe. Upstream adaptation is part of the intervention; it is not a universal attention advantage.
- **A and B match, both beat C:** structured anchor features plus pooling remain useful as a package. Dynamic self-attention has not earned its cost. A/B versus C alone does not isolate gates from features.
- **C matches or dominates:** prefer the simpler tested direct-code model. This does not exclude all other attention forms or a different objective.
- **Raw or scalar-calibrated loss improves without ranks/coverage/display:** report surrogate fit/calibration, not map geometry.
- **Charts improve root/common-window geometry:** evidence for a reusable chart decoder under the fixed router; cross-arm differences concern the root representation because both decoders use attention. Own-router gains are coverage/loading tradeoffs unless separately controlled.
- **Invalid serving parity, incomplete common work, inadequate support or exceeded resources:** keep that mechanism unresolved. Do not convert missing work into a family negative.

The remaining material risks are empirical: 32D early compression may lose rare directions; normalized gates may saturate or duplicate; the fixed surrogate may underuse code dimensions; local decoder capacity may be insufficient; common routing may exclude important source edges; actual kernels may make tiny attention costly; and 16 charts do not settle resolution at full-population scale. Exact identities settle what the architecture computes, not whether it learns a useful basemap. No promotion is assessed by this development screen.

