# P2 round 1 independent adversarial review

**Recommendation: repair then test.** The proposed map is implementable under the frozen pointwise and named-chart contracts. I found no mathematical blocker to those contracts and no erroneous fixed-memory identity. The present experiment can compare two architecture packages, but it cannot yet support the strongest explanation that useful gains arise from dynamic relational attention. The first cross-attention is exactly fixed-query gated pooling; the only subsequent dynamic token mixer is the eight-slot SAB. The main MLP control changes the information bottleneck as well as the mixer. Those are repairable attribution problems, not a rejection of attention or learned charts.

**Reviewed artifact:** [round1-proposal.md](../../tracks/p2-anchor-attention/round1-proposal.md), frozen at `2026-10-30T03:19:58.555171+00:00`, with [math.md](../../tracks/p2-anchor-attention/math.md), [sources.md](../../tracks/p2-anchor-attention/sources.md), and [round1-manifest.json](../../tracks/p2-anchor-attention/round1-manifest.json). I independently checked all five file hashes against that manifest; they match. Proposal SHA256: `5d9d4b47bda99ac3b2661cae966391a0deeae7d15cbbe368c7a1ab12b295c9f9`.

This review was independent of other researchers' proposals. It used repository instructions, the common/reviewer briefs, public primary papers, the specified public campaign reports, and read-only model/trainer source. No GPU, trained model, corpus array, source-graph reconstruction, protected numerical role, queue/controller edit, or child agent was used. The only numerical work was [reviewer_checks.py](reviewer_checks.py), a tiny pure-Python synthetic check with [results](reviewer-checks.json), one thread, nice 19, explicit empty CUDA visibility, a 512 MiB address-space limit, and a ten-second CPU limit. Its observed maximum RSS was about 11.3 MiB. Its results establish algebra and counterexamples, not corpus performance.

## What the proposal actually computes

The main root first compresses a canonical 768D input to `u0(x) in R^32`. Sixty-four learned anchor codes and labels turn that same code into 64 nonlinear 64D tokens. Eight fixed initial slots pool those tokens, one latent self-attention block mixes the eight resulting summaries, and a 32D code plus nonlinear decoder produces a 3D overview. The code has an auxiliary source-pair loss. A later frozen nearest-two-center rule determines membership in sixteen named charts; a chart-conditioned attention decoder reads the same point's latents to produce a local 3D coordinate.

The plausible mechanism is **a structured nonlinear basis followed by learned gating and a small interaction module**, optimized jointly for source relations and display placement. The anchor coordinates become free model parameters after initialization. They are neither certified source landmarks nor a query-time neighbor support set. Every output depends on the source input through the same 32D bottleneck. More anchors and 512 latent entries add nonlinear computational capacity, not independent information about the input population.

The root satisfies F mathematically: `f_theta(x)` never attends to other arrival records. A requested chart satisfies the proposed A contract: `g_theta(x,j)` uses the same frozen parameters, router, chart embedding and frame. Persistent state comprises preprocessing fingerprints and tensors, network weights, anchor/slot/label parameters, sixteen router centers, chart embeddings and transforms, versioned IDs, and the separately charged placed-record/index payload. The optional chart ID is a real inference input. The API needs to distinguish raw encoder output from already canonical 768D input so MONET PCA is applied exactly once.

No source-vector store or source-neighbor search is needed to determine a location. Display retrieval and tile/index state remain serving costs. The default chart can change abruptly across a fixed routing boundary, although a fixed `(x,j)` coordinate stays fixed. Two memberships do not establish continuous chart transitions. The proposal correctly plans seam and overlap measurements and does not claim a global metric from concatenated chart coordinates.

## Independent primary-source audit

I read the relevant source equations and assumptions rather than relying on the submitted bibliography. The following are the claims that matter to this design.

| Primary source and exact location | Verified result and limit for P2 |
|---|---|
| [Set Transformer](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf), sections 3.1–3.2, equations (6)–(12), Property 1 | `H=MAB(I,X)` is input-dependent, so permutation equivariance does not establish persistence under additions. More directly relevant to P2, equations (11)–(12) define learned-seed pooling followed by SAB. P2's encoder is an adaptation of this PMA-plus-SAB pattern with a rowwise token encoder and pre-LN blocks. It is not an ISAB over independently supplied source records. |
| [Perceiver](https://proceedings.mlr.press/v139/jaegle21a/jaegle21a.pdf), section 3.1, especially the complexity derivation on paper page 4 and footnote 1 | Learned initial latents read the input and become input-dependent activations. `O(MN+LN^2)` suppresses channel dimensions. Its large-input benefit does not automatically apply to creating 64 redundant tokens from a 32D vector; that expansion is P2's new inductive-bias hypothesis. |
| [Perceiver IO](https://arxiv.org/html/2107.14795v3), sections 3.1–3.2 and Figure 3 | Output-specific queries can use learned identifiers and input features. This supports a chart-conditioned decoder interface. It neither proves a useful atlas geometry nor supplies independent outputs if the encoder itself is rebuilt over changing arrival sets. P2 avoids the latter dependence. |
| [Transformer Dissection](https://aclanthology.org/D19-1443.pdf), section 2.2, equation (2) | Normalized nonnegative affinity weighting is a kernel smoother formulation. The submitted Gaussian identity is independently correct, including the key-norm amplitude correction. It must not be described as an equal-amplitude Gaussian unless the bias is tied appropriately. |
| [How Attentive are Graph Attention Networks?](https://arxiv.org/html/2105.14491v3), definitions 3.1–3.2, Theorems 1–2, equations (6)–(7) | GAT's additive score gives a query-independent ranking of a fixed key set; a joint nonlinear scorer changes that limitation. P2's initial queries are fixed while all keys depend on `u0`. It is a different information setting. The GAT result supplies neither a separation from fixed-query gated pooling nor an advantage over an MLP receiving `u0`. |
| [The Lipschitz Constant of Self-Attention](https://proceedings.mlr.press/v139/kim21i/kim21i.pdf), section 3, equation (7), Theorem 3.1 | The unbounded-domain result uses input-dependent token variance. It does not contradict the submitted fixed-K,V bound. Bounded inputs and finite LayerNorm epsilon permit finite bounds for the proposed smooth root on a compact domain; hard chart selection remains discontinuous. |

These checks substantiate the submission's main source cautions. I did not independently re-audit the Hopfield storage-capacity proof, the pure-attention depth-contraction proof, or the three official implementation blob hashes; no favorable verdict here relies on those secondary-to-this-design claims. The submission explicitly limits their transfer, which is appropriate.

## Key derivations and counterexamples

### The fixed-query cross-attention is exactly gated pooling

Let `t_k=LN(T_k(u0))`. In one head the initial query for slot `s` is the frozen vector `q_s=LN(L_s)W_Q+b_Q`. Write

```text
K_k = t_k W_K + b_K
V_k = t_k W_V + b_V
g_s = W_K q_s^T / sqrt(d_head)
a_sk = exp(t_k g_s) / sum_l exp(t_l g_s)
o_s = (sum_k a_sk t_k) W_V + b_V.
```

The key bias contributes the same scalar to every logit for a slot and cancels. The value affine can be applied after weighted pooling because the weights sum to one. This is an exact identity, including the learned projections and fixed query normalization. The output projection, constant slot residual, and rowwise FFN preserve it. Two heads and eight slots give sixteen learned scalar gates. Each gate can be expressed as a sum of tokenwise numerator/denominator features followed by division; no independent query-to-key comparison is needed online.

This is still a useful learned attention-pooling operation. Renaming it does not invalidate it. It does identify the causal question: whether adaptive weighting of the per-point feature bank helps, and whether the subsequent dynamic SAB adds anything beyond a joint residual MLP on the pooled summaries. The first stage alone cannot substantiate the latter claim. The reviewer check reproduces the cross-read with a maximum absolute difference of `1.11e-16` in a small synthetic example.

### Anchor tokens are an exact structured feature expansion of one code

For any known anchor `c_k`, the signed-difference part already gives `u0 = delta_k+c_k`. Even the mean signed difference gives `u0 = mean_k(delta_k)+mean_k(c_k)`. The squared-distance scalar is the sum of the coordinatewise squares and adds no information.

More strongly, let `A` multiply signed differences, `B` multiply squared differences, `gamma` multiply total squared distance, and `E` multiply labels in the first token affine. For output channel `o`, define `D_io=B_io+gamma_o`. Its preactivation is exactly

```text
v_ko(u) = sum_i D_io u_i^2
          + sum_i (A_io - 2 c_ki D_io) u_i
          + b_o - sum_i A_io c_ki + sum_i D_io c_ki^2
          + sum_l E_lo e_kl.
```

Thus it is an anchor-conditioned diagonal quadratic bank, followed by the stated nonlinear layers. No corpus relations are discovered during placement. The small check agrees to `1.11e-16`. This equivalence does not prove that a small ordinary MLP learns the same function efficiently; it supplies the strongest simpler explanation and an implementable comparison.

The Jacobian of every root/chart output with respect to `x` factors through `J_u0,x`, so its rank is at most 32 wherever differentiable. If `u0(x1)=u0(x2)`, all overview coordinates, routes and named-chart coordinates coincide. The large latent array cannot repair that collision. This is an empirical risk of the chosen bottleneck, not evidence that 32 dimensions are inadequate for these source populations.

### The submitted compressed-token control is not information matched

Its shared `64 -> 8` linear projection has a nullspace of dimension at least 56 on the token interface. For a fixed projection `P`, any token perturbation `v` with `vP=0` is invisible to the subsequent joint MLP, although a full-width attention value read can retain it. The synthetic witness uses a projection onto the first eight coordinates and changes only coordinate nine of one token. The compressed arrays are identical; a uniform full-width value read changes from zero to `1/64`.

This witness is about the interface. It does **not** prove that the actual learned 32D token manifold intersects a harmful null direction, or that a trained MLP cannot arrange its token features to survive compression. Conversely, the fact that the compression is learned does not establish that it is harmless. The attention-versus-MLP package contrast alone cannot distinguish a useful attention operation from this bottleneck choice.

### Pair loss can improve without better geometry

For `q(s)=1/(1+s)`, take a validation event stream with one positive at squared distance 1 and nine negative events at squared distance 4. Scaling all codes by two changes its mean BCE from `0.2701439142` to `0.2155059509`: a **20.23% improvement**. Every neighbor ranking is unchanged. A correspondingly scaled distance-based router also makes the same assignments.

Consequently, a 10% heldout pair-loss reduction is evidence about the surrogate, not by itself the proposed coarse-geometry mechanism. This counterexample exceeds the planned threshold without improving the relevant ordering or coverage. It is synthetic; it is not a claim about the fitted P2 model.

### Other mathematical checks

The submitted fixed-memory Jacobian `V^T(diag(a)-aa^T)K/tau`, the norm bound using `||diag(a)-aa^T||_2 <= 1/2`, the Gaussian amplitude correction, the batch-equivariance counterexample, and `R_B <= C` are correct under their stated assumptions. The BCE derivative `d ell/ds = b(t-q)/s` is correct for the specified unguarded radial kernel at `s>0`; it is not the derivative of every optional trainer kernel or of clipped regions.

The actual trainer's `core.py` uses a finite-gradient zero-distance guard and then clips `q` to `[1e-7,1-1e-7]`. At an exact negative collision the radial gradient is zero; clipping also creates flat regions. A completely constant code/display map is therefore not guaranteed to escape through this loss. A smooth activation/input skip changes one known failure path but is not a collision-prevention theorem. This is consistent with the proposal's cautious claim and should remain explicit in implementation qualification.

## Severity-ranked objections and required repairs

IDs below are stable for the researcher response and closure review. High means the current contrast does not support the intended causal interpretation; it does not mean the architecture family is impossible.

| ID | Severity and category | Objection | Concrete repair and closure evidence |
|---|---|---|---|
| **R1** | **High — mechanism attribution** | The first cross-read is exactly fixed-query gated pooling, and the tokens are a feature bank of `u0`. The current prose partly recognizes pointwise equivalence but does not isolate the proposed dynamic relational benefit from gated pooling plus ordinary mixing. The GAT citation does not establish that separation. | Add the exact pooling and token-expansion derivations; name the narrow hypothesis. Preserve the cross-read and replace only SAB with a parameter-matched residual joint MLP. Include this as a primary comparison, or explicitly limit conclusions to the whole architecture package. Close with implementable equations, shapes, counts and an outcome interpretation that distinguishes gating, dynamic latent mixing and generic capacity. |
| **R2** | **High — comparison validity** | The principal joint MLP has an extra learned `64 -> 8` per-token bottleneck. A gain over it could be a compression-placement effect. The plain residual MLP changes the stem and does not directly test whether the entire anchor expansion is worth its cost. | Do not rely on the compressed control alone. Use the full-interface SAB replacement in R1, and add or substitute the direct-`u0` control below. Retain the compressed control only as a disclosed efficiency frontier point. Clarify whether shared front-end tensors mean identical initialization or frozen identical features; independently trained front ends will diverge. Close with a roster that has one primary clean contrast and equal support/events/objectives. |
| **R3** | **Medium — invalid mechanism endpoint** | A 10% reduction in uncalibrated 32D pair loss can be achieved by rescaling without changing ranks or routing. A global average can also conceal differences between positive, near-negative and far-negative events. | Report the same loss on fixed event IDs with explicit reductions and strata, plus a training-only scalar-calibration control. For a geometry claim require a registered rank or coverage-versus-payload measurement in the code; keep 3D utility separate. A raw loss win alone must be labeled better surrogate fit/calibration. Close by revising the mechanism gate and its null interpretations. |
| **R4** | **Medium — atlas attribution** | Each root creates its own router, retained chart-positive set and within-chart negative distribution. Within each router, `root/same window -> chart/same window` properly isolates that chart's geometry. The difference between architectures' chart scores or geometry increments still mixes routing, support and supervision. Also, both arms retain an attention chart decoder, so this is not an attention-free atlas baseline. | For the causal atlas comparison use one training-only common router and an identical chart-event schedule for both frozen root representations. Their own routers can be compared separately for coverage/payload, with optional own-router fits labeled whole-system results. Alternatively scope all cross-router results to system tradeoffs and make no attention-specific chart claim. Close with a route/geometry/event contrast table and explicit decoder labels. |
| **R5** | **Medium — cost and serving risk** | Arithmetic counts are mostly correct, but the first read admits material export simplification. Training working-set and time forecasts are not established by a B=1,024 token example or by parameter count. The deeper fit envelope implies substantially higher mean update throughput than the initial screen. | Report compiled and uncompiled arithmetic separately, measured complete serving costs when future execution is admitted, and actual pair-batch/endpoint memory. Make the future cost-only pilot a prerequisite to the four-arm/full-horizon roster, with a predeclared reduced roster that preserves the primary comparison. Close this design review with explicit throughput/memory targets and fallback order; actual wall-time closure remains future work. |
| **R6** | **Medium — implementation/work validity prerequisite** | A common counter-based event stream plus equal successful-update counts does not guarantee equal successful event exposure if AMP overflows or nonfinite steps consume different events. The precise kernel/guards, attention temperature, LayerNorm epsilon, learning-rate indexing and continuation policy remain admission-time placeholders. | Bind the full recipe before outcomes. Index scientific event batches by successful-update ID and retry a failed batch under a registered policy, or disclose differing successful event sets and narrow the comparison. Hash shared module initialization and event-prefix witnesses. Bind raw/canonical input APIs, precision, epsilon, kernel and clipping; qualify singleton/reorder/mixed-batch/reload for every actual serving output. Close with an executable-level contract, not an extra corpus experiment in this research session. |

No additional fatal objection is assigned to the empirical unknowns. Whether `u0` preserves rare source directions, whether learned anchors cover useful regimes, whether attention trains more efficiently, whether the auxiliary objective helps 3D, and whether the shared chart decoder has enough capacity all remain legitimate future questions. The negative result of one bounded recipe would not resolve these families.

## Concrete controls that fit the architecture

**A. Full proposed root.** Keep the proposal's 462,371 root parameters and all common upstream/downstream modules.

**B. Same gated pooling, residual joint MLP instead of SAB.** Keep `Z1` in full `8 x 64` form. Replace the entire SAB by

```text
v = flatten(LN64(Z1))                     # 512, LN affine shared over slots
Z2 = Z1 + reshape(Linear32to512(SiLU(Linear512to32(v))))
```

The full `Z1` remains available through the residual, with no irreversible per-token compression. This does not guarantee that the learned residual map is injective. Its MLP has 33,312 parameters and LayerNorm has 128, for **33,440**, versus **33,472** in the SAB. The resulting root has **462,339 parameters**, only 32 fewer than A. Its matrix arithmetic is 65,536 FLOPs versus the SAB's 540,672; root arithmetic before fixed-query compilation is **3,588,864 FLOPs**. Equal parameter count does not make this equal compute. This control tests the benefit of the dynamic latent-attention block over one precisely specified nonlinear residual mixer; a win remains limited to that comparator.

**C. Direct-code contextual control.** Retain the exact stem, `u0`, final `512 -> 32` code projection and root decoder. Replace anchor codes/labels, token MLP, initial slots and cross/self blocks by `32 -> 128 -> 512`, with SiLU and a linear 512D output reshaped to the common latent interface. This processor has **70,272 parameters** and the whole root has **452,579**, 2.12% below A. It receives all the information used by the attention branch. Its comparison asks whether the structured anchor/gating expansion earns its cost; it is not a theorem that one such MLP is optimal.

Both replacements are implementable, preserve the 512D interface for later chart decoding, and fit the proposal's approximate parameter-matching tolerance. The current compressed-token MLP can remain a cheaper alternative, but it should not carry the whole attention attribution argument. A no-auxiliary arm answers a separate objective question. If the claim becomes an architecture-by-auxiliary interaction, it needs the corresponding no-auxiliary MLP arm; an attention-only lambda-zero arm is insufficient for that interaction.

## Cost, state and serving audit

I independently recomputed the stated affine/LayerNorm component counts. The following totals agree under the described implementation:

| Model/component | Parameters or leading FLOPs | Audit |
|---|---:|---|
| Minimal F model | 3,642,339 parameters; 14,569,356 FP32 bytes | Consistent with the current width-1024 residual-bottleneck body and replacement heads. |
| Main root plus shared chart decoder | 499,558 parameters; 1,998,232 FP32 bytes | Correct; sixteen embeddings do not imply sixteen full decoders. |
| Main root alone | 462,371 parameters | Correct after subtracting the chart branch. |
| Main root, ordinary attention evaluation | 4,064,000 FLOPs/point | Correct leading matrix arithmetic, excluding elementwise operations, normalization and softmax. |
| Main root plus one chart | 4,252,800 FLOPs/point | Correct as written. |
| Additional second chart with shared K,V | 57,728 FLOPs/point | Correct for jointly evaluated charts with cached dynamic K,V. |
| Root with frozen-query gate folding and value projection after pooling | 3,146,496 FLOPs/point | Algebraic export opportunity under the same counting convention; not a measured implementation or latency. |

The compiled root saving is 524,288 FLOPs for folded fixed-query scores and 393,216 for projecting values after pooling. The weights' training factorization can still matter to optimization. Algebraic equality does not establish byte equality under reassociated floating-point operations; a compiled path needs its own frozen export and qualification. The token quadratic identity provides another possible implementation change, but no performance saving is assumed here.

Router/frame state of roughly 3 KiB is credible. MONET's PCA matrix contributes another 4.5 MiB plus mean/normalization state. Cache arithmetic of 36 coordinate bytes + two one-byte chart IDs + eight-byte stable ID = **46 bytes/record** is correct for the specified root/two-chart cache before indexes and containers. Retaining only the root shifts chart computation and source-input availability to serving; the proposal correctly charges that alternative. Neither catalog search nor rendering is timed by root FLOPs.

The 16 KiB token array per point is correct. If a future fit uses 16,384 pair events and independently evaluates both endpoints, that one array alone is **512 MiB at 32,768 endpoints**, before relation features, QKV, FFNs, autograd saves, gradients, optimizer, source buffers and temporary workspace. Fused endpoint reuse can reduce this count; the actual distinct endpoint count must be measured and reported. The 512 MiB number is a prospective training-memory calculation, not memory used by this review's tiny script.

Four 163,840-update prefixes in 1.20 fit-hours require **151.7 successful updates/s on average**. The deeper proposal's four 650,874-update endpoints, reusing two OpenAlex prefixes, leave **2,275,816 updates**; fitting them in 2.70 hours requires **234.1 successful updates/s**. The latter may be feasible after a measured optimization, but it does not follow from the initial forecast, parameter count, or the older dense MLP rate. A slower candidate must not receive fewer successful events while its result is still described as work matched.

The requested six GPU-stage hours are one eighth of the entire 48-hour future portfolio. The share is reasonable to propose, but its four-arm/two-space/chart roster is unvalidated. Prefer fewer cause-discriminating fits over an assumed schedule. CPU construction, clustering, frame fitting, full-source truth/profiling, projection, checkpoint payload, failed attempts, and qualification remain separate charges. This review authorizes no execution and allocates no part of the portfolio.

## Relation to the measured failures and evaluation validity

The proposal correctly separates the 307-record final-ReLU collapse from capacity and dimension. Its smoother stem and direct input path can test a changed optimization route; a same-activation MLP is necessary for attention attribution. The measured native 3D improvements justify a 3D display endpoint, not an expected attention gain. The historical medium-2D density collapse must remain separate from the newer matched small-body 2D/3D results.

The public report read during review had advanced beyond the proposal's 02:57 evidence boundary, including new OpenAlex dense-global outcomes. That does not make the frozen submission's explicitly timestamped pending status wrong. No later result was used to select a favorable architecture or gate in this review. The October 30 fitted-window t-SNE/UMAP evidence remains a transductive objective/dimension diagnostic; it supplies no neural unseen guarantee.

Direct source-relation training and named chart outputs change meaningful assumptions of the previous inconsistent-teacher recipes. A million declared support records with audited distinct positive supervision is also a real improvement over interpreting a 33K-target student as a million-example architecture test. The proposed frozen source event schedule, newly fitted MLP controls, shared kernel/auxiliary multiplier, full-source denominator, fitted/unseen separation, density tiers, collision/tail profiles, and explicit non-promotion status are all strengths worth retaining.

The existing window studies show why nominal chart count is not a matched population. For each root keep overview/all, overview/fixed eligible window, and chart/the same window, with full-reference source truth. Report `C`, `R_B`, `1-C`, and `C-R_B`, six budgets with complete ties, zero/inverse tails, false-neighbor severity, occupancy/loading tails, boundary/interior cohorts, and overlap/transition movement. For a cross-architecture chart mechanism comparison R4 additionally requires shared routing and chart events. A common router does not prevent separately evaluating each learned router's coverage/payload frontier.

The [03:36 coordinator evidence update](../../evidence/context-update-0336.md) is incorporated as context, not as a change to the frozen submission. The retained **A4M small neural 2D overview** already has K=16 clean1M source15 coverage of **79.60% OpenAlex / 91.16% MONET**, at mean payloads **62,515 / 62,540**. This is the relevant existing neural-overview routing context. The native 65,536-support atlas overview, its smaller reference panel, and its 192 MiB support/106–171 ms warm insertion costs belong to a different parent and insertion contract. Do not transfer those costs to neural routing or credit P2 for beating only that contextual source tree. A1M P2 versus retained A4M remains a contextual frontier, while its fresh A1M MLP/router supplies the matched architectural comparison. Any reused A4M router must disclose inherited support. Fixed sixteen-chart studies also leave useful resolution at 100M records unresolved: chart count, loaded population and per-chart training exposure are distinct axes. The new MONET native local3D profiles are separately useful dimension/insertion evidence; they neither establish neural attention gains nor a local3D-over-global3D advantage.

Query-family intervals condition on these fixed fits, source graphs, partitions and populations. They do not establish fit-seed robustness. A failed useful-effect threshold, an unqualified path, incomplete work, and a resource-limited chart branch must receive different dispositions. Scaling to the full MONET population, rare-direction transfer, independent support/seed variation, and final promotion remain outside this proposed six-hour screen unless separately funded and completed.

## Minimum discriminating future test

The smallest useful **dynamic-attention** test is A versus B above on the existing OpenAlex A1M support and common source events, with the same code/display objectives, shared-module initialization, two predeclared successful-update checkpoints, and the same clean1M query/reference panel. The operation changed is the latent SAB versus the matched residual joint MLP. The first cross-read is acknowledged as learned gated pooling in both arms. Add C if the cost-only pilot admits a third fit; it tests whether the whole structured expansion is useful. Substitute this roster for less discriminating initial arms rather than increasing the six-hour share.

Before any quality outcome, bind input and role manifests; exact event/overflow replay; kernel, reduction, initialization, optimizer and precision; primary comparison and harm margins; and the feasible common work horizon. Run export identity checks and a cost-only pilot first. Preserve every achieved checkpoint and stage cost.

Assess code mechanism with fixed-event loss **and** its scale-calibrated control, code-space ranks, and prospective coverage/payload measurements. Assess utility in actual 3D distances across all six budgets and tails. Report equal-successful-event quality and the measured cost frontier separately. Retain the submission's intended +0.5 pp B15 useful margin and prospectively finalize broad-budget/cohort harms; do not choose a result by one checkpoint or score.

Interpret outcomes narrowly:

- A beats B in 3D and the relevant mechanism at acceptable cost: evidence for this dynamic latent mixer over this residual MLP, conditional on the fixed feature/objective/support recipe.
- A and B match while both beat C: useful anchor features or gating remain plausible; dynamic self-attention has not earned its cost.
- C matches or dominates: prefer the simpler direct-code model in the tested regime; the proposed attention story is unsupported.
- Pair loss improves while ranks, coverage and display do not: surrogate fit/calibration improved; the map goal remains unmet.
- A good chart score comes only from changed coverage/loading: report a view-policy tradeoff, not an attention geometry result.
- Work or validity qualification fails: keep the mechanism unresolved rather than treating a short or different-information run as a family negative.

Only after a useful or specifically unresolved root comparison should the atlas branch consume the conditional deeper share. A common-router decoder comparison is the minimum geometry discriminator; own-router coverage can be measured independently. Neither an attractive toy nor a positive six-hour development result establishes universal map quality.

## Coordinator handoff

**Strongest insight:** the main cross-read is exactly sixteen normalized learned gates over an anchor-conditioned quadratic feature bank of one 32D code. The surviving useful proposal is a small pointwise structured-code model with optional named-chart outputs.

**Most serious objection:** the current compressed-token MLP comparison confounds attention with bottleneck placement and does not isolate the one dynamic latent mixer. R1 and R2 need substantive changes before an attention-specific claim.

**Minimum future test:** full root versus the 462,339-parameter SAB-free residual-mixer root, same source events, objectives and upstream/downstream interfaces; add the 452,579-parameter direct-code control if feasible. Chart comparisons need a common route/event condition or narrower system-level interpretation.

**Budget:** six hours is a proposed share of the total 48 GPU-stage hours. Admission must follow actual throughput/memory measurement; the current deeper fit allocation assumes 234 successful updates/s. No future runtime or quality forecast was validated in this review.
