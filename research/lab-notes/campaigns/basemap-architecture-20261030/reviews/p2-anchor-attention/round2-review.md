# P2 round 2 — independent adversarial review

**Verdict: repair then test.** The full-input bank and two-root attention/gated-MLP discriminator are defensible. The funded chart MLP contains a shared 22D bottleneck, so the proposed local attention contrast does not yet isolate the intended alternative. Substitute the already-specified full-value gated head for that third head, and bind local scoring to one deployed selection policy. Neither repair requires another fit. Prefer the repaired R2 candidate over R1 for this exploratory question if complete-path cost admission succeeds; retain R1 as the design-closed implementation fallback.

Reviewed the frozen [proposal](../../tracks/p2-anchor-attention/round2-proposal.md), SHA256 `08721d928f7856b6f377210ebe8b222a3b815c082286304191db154dfda44d1b`, with its [math](../../tracks/p2-anchor-attention/round2-math.md), [sources](../../tracks/p2-anchor-attention/round2-sources.md), [checks](../../tracks/p2-anchor-attention/round2_checks.py) and [manifest](../../tracks/p2-anchor-attention/round2-manifest.json). Evidence boundary remains 04:06 UTC, October 30, 2026. The companion [review manifest](round2-review-manifest.json) freezes reviewed hashes and review artifacts. R1 artifacts remain unchanged. I read no other unpublished R2 draft. No GPU, model, corpus, graph, protected numerical reserve, queue or controller work occurred.

## What the proposal actually changes

For each canonical 768D input, the model retains x, appends 256 learned linear features, applies a frozen orthogonal transform, and reshapes the resulting 1,024 numbers into sixteen 64D views. Four residual attention blocks, or four matched gated-MLP blocks, operate on those views. Only then does a learned projection produce p32 and the global 3D coordinate. A local head can additionally read the unnormalized original bank and processed views. This is materially different from R1, whose learned coordinate functions all factor through an early 32D code.

The strongest plausible mechanism is **useful computation before compression, plus a local path around the overview code**. Keeping information available is established; retaining useful source neighborhoods after fitting is not. The two-root experiment tests normalized pair-specific attention versus the specified multiplicative mixer, including any upstream feature adaptation induced by that choice. It does not directly compare early versus late compression, since both R2 roots receive the full bank. The local experiment tests added features and decoder form on one selected frozen parent.

The deployment contract is pointwise F plus named-chart A. A release freezes preprocessing, learned tensors, transform, source centroids, chart identities, membership rules and frame transforms. A new coordinate depends on the record, release and requested eligible chart. No arriving-record attention or source-neighbor lookup participates in placement. The supported navigation is a point-selected named view with explicit switching; arbitrary viewport zoom is unsupported. This is coherent with the campaign navigation contract and is not a transductive placement scheme.

## Severity-ranked objections and minimum repairs

| ID | Severity and kind | Evidence | Minimum repair and closure evidence |
|---|---|---|---|
| **R2-1** | **High — invalid attribution control for the local decoder claim** | Proposal §4, lines 72–74; math §3, lines 88–90. The funded 2096→22→3 head puts every source-dependent feature through the same 22D projection. Concatenating the chart embedding before that affine only supplies a chart-dependent bias. All charts still factor through a shared 22D source code. | Replace the funded plain MLP with the already-defined 48,393-parameter full-value gated head, or another explicitly derived comparator that avoids this shared narrow source path. Keep three heads, update counts/init/cost/contrast labels, and retain the plain MLP as an unfunded alternative. Closure needs the actual revised roster and equations, not a statement that all heads receive the same input tensor. |
| **R2-2** | **Medium — primary local estimand needs one explicit selection and aggregation binding** | Proposal §5 defines nearest-one default and nearest-two eligibility; §6 specifies same windows and full-reference truth but does not explicitly bind the primary ≥0.5pp local contrast to one of the two views, its query weights, or failed chart cells. | Specify primary `j*(q)=nearest centroid(q)`, with the reference window containing records eligible for that chart; use that same j*, window, truth and query weighting for root/full/p-only/control. Bind treatment of invalid or support-limited charts. A second eligible view, a union, or an oracle may be labeled secondary but cannot satisfy the primary gate. This is an evaluation definition, not another training arm. |

R2-1 blocks the stated **attention-decoder attribution**, not the two-root screen or the access ablation. R2-2 is an unresolved design binding, not evidence that an existing evaluator has already scored the wrong population. The inference API already provides a natural repair.

### R2-1: the chart input does not remove the common bottleneck

Let `v(x)=[vec(T0(x)),vec(Z(x)),p(x)]` have width 2,080. Partition the first MLP matrix into source and chart terms. Its output in chart j is exactly

`h_j(x) = W2 SiLU(Wv v(x) + We e_j + b1) + b2`.

Define `z(x)=Wv v(x)` in R22. Every chart is a function `h_j(x)=f_j(z(x))`. Consequently, where derivatives exist,

`rank J_(h1,...,h16),x ≤ rank J_z,x ≤ 22`.

This remains true when Z and p are nonlinear. Chart identity changes offsets and subsequent nonlinear responses; it cannot restore a source direction removed by Wv. The statement that this MLP lacks the original **p-only** bottleneck is literally true, but it substitutes a different, narrower shared bottleneck. A nominally full input interface and nearly equal parameter count do not resolve that confound.

The distinction matters specifically here: R2 motivates its full head by avoiding a common narrow code. An attention win over this MLP can be explained by avoiding the new 22D code, rather than by attention versus full-value conditional computation. This does not imply the MLP will lose on the actual source population. It means that a loss would have the wrong causal interpretation.

A tiny independent example makes the collapse explicit. Use the shared projection

`P = [[1,2,3],[-2,1,4]]`, with `n=(1,−2,1)` and `Pn=0`.

The inputs `(0.4,−0.3,0.8)` and `(1.1,−1.7,1.5)` differ by `0.7n`. They give identical outputs for **every** chart-dependent offset and any downstream function of that two-vector. The numerical sketch uses four different chart offsets and SiLU; its maximum output difference is `6.67e−16` in binary64. All input coordinates appear in P, so this is not an example that merely omits an input field.

The already-defined gated alternative is an economical repair:

```text
r = SiLU(affine48→19([p,e_j]))
g = 1 + affine19→2048(r)
y = affine2048→3(g * vec([T0,Z])) + affine32→3(p)
```

It has 48,393 parameters, 1.76% more than attention, and 92,128 matrix FLOPs plus 2,048 products. Its value path retains all 2,048 bank entries before chart-dependent gating. Its gate sees only p and chart identity, while attention keys also see full features: that remaining difference is explicit and scientifically relevant. This is not a theorem that the gated model dominates the plain MLP.

The gated control can itself realize the submitted fixed-chart access witness. Choose chart embeddings as sixteen coordinate vectors. Nineteen hidden units suffice for sixteen linearly independent constant chart codes (`SiLU(k e_j)` with nonzero k). The gate affine can then assign each chart its own three-coordinate mask, and the value output reads those three coordinates. The sixteen registered outputs can have joint rank48 without attention. Thus this existing alternative addresses precisely the strongest simpler explanation, at similar parameters and much lower leading arithmetic. No fourth head is required.

### R2-2: freeze the served view, not just membership sets

The default policy suggests the following primary estimand. Each query selects its nearest centroid; reference eligibility is whether that same chart is in the reference's nearest-two memberships. Compare all heads and unchanged root coordinates in that exact window. Use the full population's integer budgets and source-top-15 truth; take one contribution per query with the campaign's registered query-family aggregation and paired resampling. A chart-balanced aggregate may be useful, but it is a different estimand and should be named separately.

Identical routing across heads does not by itself specify whether scoring uses the default view, both eligible views independently, their candidate union, or the better result for each query. For example, `C_(j1 union j2) ≥ C_j1`, and best-view recall is at least default-view recall. Neither increase establishes the quality of the default served window. Bind the existing default; do not introduce oracle selection.

Support-limited or failed chart cells must remain visible. A straightforward repair is to retain the planned primary population, show an unscorable/invalid result where required, and withhold the complete primary pass. If a supported-only descriptive panel is additionally reported, fix that subset from common training support before head outcomes, disclose excluded query mass, and do not substitute it for the primary population. This uses the proposal's existing support discipline.

## Independent mathematics and information-flow audit

**The injectivity proof is correct.** With row-vector input, let `S=[I_768,A]` and `t(x)=xSQ+vec(E)`. The column-convention Jacobian is `J_T=Q^T S^T`. Since Q is orthogonal,

`J_T^T J_T = S Q Q^T S^T = S S^T = I_768 + A A^T`.

All singular values are at least one; the largest is `sqrt(1+||A||_2^2)`. Because rank(A)≤256<768, the minimum singular value is actually **exactly one** in ambient real arithmetic. Subtracting E, multiplying by Q transpose and retaining the first 768 coordinates gives the stated inverse. Learned extra features expand an existing input subspace; they do not create 256 independent source variables. The synthetic independent 3→4 construction gave inverse, distance and Gram errors below `6.67e−16`.

This is a guarantee about the retained bank. It does not certify injectivity of LayerNorm, Q/K/V maps, the residual stack, the final p32 or the displayed 3D map. Pre-LN residual blocks satisfy a tokenwise shift equivariance on their full tensor domain: adding a per-token constant across channels passes through the residual, while the normalized branch cannot see that shift. Whether the actual bank image contains a given such direction depends on its orientation; there is no justified universal source-direction loss claim from this observation alone. Keeping unnormalized T0 and raw chart values is a useful precaution. The proposal correctly keeps FP32 rounding and source-neighborhood quality outside the real-arithmetic theorem.

**Attention is genuinely input-dependent here, but remains a pointwise gating function.** Differentiating `o_i=sum_j a_ij v_j` gives

`d o_i = sum_j a_ij d v_j + sum_j a_ij(v_j−o_i) d ell_ij`,

with `d ell_ij=((d q_i)k_j^T+q_i(d k_j)^T)/sqrt(32)`. Both terms are correct. With affine unnormalized features, the logits are quadratic functions of x and the output is a softmax-gated mixture of affine values. LayerNorm changes that algebraic form. Unlike R1's fixed-query initial pooling, the source-view queries here cannot be folded into a bank of fixed linear token gates. A sufficiently general MLP may nevertheless implement or approximate the resulting pointwise function. The root G control has multiplicative, input-dependent interactions and therefore avoids a false comparison with a supposedly non-interacting baseline.

**The shared initial function is not a shared optimization geometry.** Zeroing attention output and FFN output matrices, and G's output matrix, makes both stacks return T0 initially. It also makes gradients to the corresponding branch interiors zero on the first backward pass. For a branch `X+Wout phi_theta(X)`, `dL/dtheta` is proportional to Wout; `dL/dWout` need not vanish. After Wout moves, internal gradients can appear. The independent scalar check verifies this elementary effect. It is not a dead-network proof. The initial tangent features and gradient norms differ across A and G despite equal initial predictions. Treat initialization as a declared part of the recipe, as the proposal largely does. A brief synthetic implementation/pilot check of nonzero outer gradients and later internal gradients is appropriate; another training sweep is not required.

**The chart differential and rank48 witness are valid within their stated scope.** A fixed-ID p-only head annihilates `ker(J_p,x)`. A head receiving T0 can respond to such directions, because `J_T` is injective and is not forced to factor through p. For the fixed-gate construction, `M=((exp(k)−1)I+11^T)/(exp(k)+15)` has one eigenvalue one and fifteen positive contrast eigenvalues. Therefore `M tensor I3` has rank48. The proposal correctly says this is an interface-level witness, also available to non-attention models, and does not claim the specified normalized head realizes it after fitting.

There is a further useful boundary on that argument. At a point with a fixed pair of eligible charts, the served local outputs have only six coordinate components; their stacked derivative has rank at most six. The sixteen-output rank48 argument therefore does not alone prove an unavoidable rank32 obstruction for that local served interface. A shared code can, locally, store those six outputs. This does not establish a globally continuous sufficient p32 across all routing cells, and does not rule out a particular frozen p losing relevant directions. It does mean that the witness is motivation for an experiment, not a production lower bound. The proposal's existing qualification should remain.

**Full versus p-only is a feature-access intervention, not proof of information-theoretic necessity.** A fitted full head can beat a restricted fitted p-only head even when p is injective on the source manifold. For a concrete example, consider `x(t)=(t,t^2)` and `p=t`. For query t=1 and references t=0,2, source squared distances are 2 and 10. Any scalar affine decoder of p ties the two distances; the full input's second coordinate gives distances 1 and 9 and the correct order. No information was lost by p. This example concerns restricted decoder classes, not an exact impossibility for the proposed p-only attention head. It shows why a positive full/p-only result should be stated as “access to these additional computed features helps this decoder on this frozen parent.” The proposal already avoids a universal sufficiency claim; preserve that distinction in the response and eventual results.

The submitted source-rotation example also checks out: unit-norm source distances remain 2 and approximately 1.336675 under the 45-degree rotation, while `x1^4+x2^4` reverses its two displayed distances from `1,0.4721` to `0.5,0.71605`. It refutes basis invariance of that fixed rule, not trainability or universal failure of the proposed architecture. Orthogonality of the bank transform is not rotation invariance of the downstream tensorized model.

## Primary-source verification

I independently reopened the following primary method sections. No benchmark result below is treated as a forecast for basemap geometry; no source supplies the proposed injectivity theorem, which follows directly from retaining x.

| Primary source and material checked | What it supports; adaptation limit |
|---|---|
| Liu et al., [Pay Attention to MLPs](https://papers.neurips.cc/paper_files/paper/2021/file/4cc05b35c2f937c5bd9e7d41d3686fff-Paper.pdf), §2 equations 1–4, §2.1 and Figure 1 pseudocode | The split multiplicative SGU, normalization, static token projection, near-zero spatial weights and unit gate bias are present. Static spatial weights do not remove input-dependent multiplicative effects. SiLU, width168, four layers and zero outer output matrices are P2 choices; the paper's stability or language/vision outcomes do not establish their basemap behavior. |
| Le et al., [Fastfood](https://proceedings.mlr.press/v28/le13.pdf), §3.1 equation 7, recursive Hadamard definition, Lemma 2, §3.2 | The normalized signed Hadamard component is an isometry with implicit loglinear multiplication. Full Fastfood also contains Gaussian/scaling matrices and a nonlinear Fourier map. P2 correctly does not import its kernel approximation guarantees. |
| Gorishniy et al., [Revisiting Deep Learning Models for Tabular Data](https://proceedings.neurips.cc/paper_files/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf), §3.2–3.3, Figure 2 and numerical feature tokenizer | Feature tokens belong to one object; numerical tokenization is a scalar times a learned vector plus bias. This supports the legality of pointwise feature attention, not semantic meaning of arbitrary encoder axes. The paper also removes the first normalization in its first pre-norm layer; P2 is an explicit different recipe. |
| Tolstikhin et al., [MLP-Mixer](https://proceedings.neurips.cc/paper/2021/file/cba0a4ee5ccd02fda0fe3f9a3e7b89fe-Paper.pdf), §2 equation 1 and Figure 1 | Alternating shared token/channel MLPs and residuals produce cross-token computation without attention. Image patch structure does not transfer to dense source embeddings. This is supporting alternative-mechanism evidence, not the exact G implementation. |
| Gorishniy et al., [On Embeddings for Numerical Features in Tabular Deep Learning](https://arxiv.org/pdf/2203.05556), §3.1–3.3 and the stated use of concatenation for MLP backbones | Feature construction can be shared with MLPs and should not automatically be credited to the transformer. The studied embeddings are independent per named scalar feature; the paper does not prove that P2's dense mixed views improve geometry. |

The proposal's two claimed official-code blob IDs were not independently re-fetched for this review. The primary equations and Figure 1 pseudocode suffice for the mathematical checks above; no implementation was executed or treated as a production reference.

## Tensor, parameter, resource and serving audit

Independent recounts agree with the submitted arithmetic convention. Matrix multiply-adds count as two operations; transform additions/signs are added separately. Norms, nonlinearities, softmax, gate products, memory traffic and launch overhead remain excluded from the leading totals.

| Component | Trainable parameters | Leading operations per point/read | Interpretation |
|---|---:|---:|---|
| A root | 368,931 | 4,936,448 | Four SABs and shared front/code/root pieces |
| G root | 368,611 | 4,952,832, plus gate products | Only 320 fewer root parameters; near-equal leading arithmetic |
| Unfunded J root | 370,787 | 742,144 | Cheaper residual low-rank updates; a valid frontier alternative, not required for the initial A/G attribution |
| Full or p-only attention head | 47,555 | 584,064 first chart; 59,776 second chart with shared K/V | Retained raw values and three norms included in count |
| Submitted narrow MLP head | 46,459 | 92,356 | Same input fields but a shared22 source bottleneck; R2-1 |
| Existing full-value gated substitution | 48,393 | 92,128 plus2,048 products | 1.76% more head parameters; no common22 value compression |

The A/G root comparison preserves the entire 16×64 residual interface, common initial bank/code/root tensors, scientific events and objective. Its G block is a serious, well-matched control. Identical final banks are not claimed: A/E train separately and their adaptation is part of the intervention. Four named blocks do not make their internal nonlinearities, number of residual branches or optimizer geometry identical. Those are properties of the tested architectures, not grounds to demand another roster.

The head's first-chart count includes both 16×128→64 key/value projections. Since B is independent of the requested chart, sharing K/V between two requested charts is valid within a forward pass. Serving a union of chart candidates still requires the union's loading/rendering budget; shared projections do not make two views one payload.

The 2,176-byte orthogonal-transform descriptor, 49,152-byte centroid array, 64-byte centroid norms, frame/registry state and inherited preprocessing are distinct from learned weight counts. Folding `[I,A]Q` into a dense 768×1024 export raises leading input work from 393,216 plus transform operations to 1,572,864 matrix FLOPs and coefficients to 3,145,728 bytes. It may run faster, but only actual timed-path qualification can establish that. Reassociation is not a byte-equivalence guarantee.

The working-set warnings are accurate: T0 is4KiB per endpoint,128MiB for32,768 endpoint occurrences; one G expansion is672MiB before other saved tensors; `[T0,Z]` is8.192GB per million records. The no-corpus-cache rule and charged frozen-encoder recomputation are material. The 46-byte per-record coordinate/membership/stable-ID cache is consistent with12 root-coordinate bytes,24 local-coordinate bytes,2 chart-ID bytes and8 stable-ID bytes, before indexes and containers. It is not the entire serving system's storage.

Placement timing must include canonical preprocessing, root, source route and requested local output. The proposed singleton, reordered, mixed-batch, reload and frame checks on the **timed path** correctly distinguish pointwise mathematical dependence from production byte persistence. If a per-record fallback is required for exactness, its measured cost governs. The sketch verifies algebra and deterministic Python functions only; it has not qualified GPU kernels, FP32 parity, router construction or the canonical API.

## Training, truth, exposure and navigation audit

The frozen R1 event contract and clarification survive: weighted positive graph edges, uniform nonself negatives, fixed scientific event counts, counter-indexed successful steps, explicit kernel/epsilon, FP32/no AMP/no TF32, specified AdamW/decay/clip/schedule, fixed accumulation slices, retrying the same event batch and aborting to a common retained qualified checkpoint after repeated failure. Event hashes include requested chart IDs as well as endpoints, labels and effective weights. This is substantially stronger than merely equating optimizer step counts. It remains a future implementation obligation, not a checked trainer.

Local events use common source-centroid eligibility, original positive weights and one uniformly selected shared chart per eligible edge. The induced positive chart-mass distribution also governs negative chart selection. That avoids silently multiplying edge mass by overlap count. Frozen-encoder recomputation and event/snapshot/hash overhead must be timed. Bind all shared/non-affine initialization tensors, including L and chart embeddings, in the implementation manifest; the general affine policy alone does not specify those arrays.

Equal events are not equal unique supervision. The distinct positive endpoint/edge thresholds, cohort exposure, repeated mass, per-chart support floor and explicit support-limited cells should stay. The graph, inherited encoder/PCA exposure and exposed development roles remain separate from unseen fit claims. No protected outcome is required for this review or proposed admission.

The rank-overlap code composite is invariant to positive global rescaling of code distances. Complete ties use independent fractional inclusion; a fully collapsed code has corrected score zero, while the maximum is not necessarily one when the source itself has boundary ties. This is a reasonable scale-free mechanism endpoint. It does not certify displayed 3D usefulness; the root six-budget/tail/collision/cohort gates remain necessary. Fixed-fit paired query intervals do not establish seed or support-draw robustness.

The independent router supplies identical eligibility and C across local geometry contrasts when query/reference identities and source truth are fixed. Current-density source truth can change C under an unchanged release, so later density work would need a fresh explicit estimand. The bounded card properly does not promise such a sweep. The existing `R≤C` and exclusion/geometry decomposition remain intact. Source truth must not be recomputed inside a window, and relative budgets remain fractions of the full reference population.

Navigation is honestly limited: nearest-chart point selection, immutable local coordinates, common record IDs across charts, explicit appearing/disappearing records, and no continuous universal coordinate transform. Positive-scale similarity alignment preserves within-chart ranks; degenerate alignment is flagged and canonical coordinates survive. Source-coherent charts may have disconnected overview footprints. The exposed footprint/boundary/payload audit can reveal that limitation without pretending sixteen charts settle useful resolution at100M. No additional navigation fit is necessary for this card.

## Cost admission and the smallest future discriminator

The six-hour envelope is a **replacement candidate within the entire48 GPU-stage-hour portfolio**, not an allocation by this reviewer. All rates below are necessary common-rate approximations, not measured throughput. Actual admission uses the sum of per-arm times, measured memory and complete scoring/qualification/construction costs.

| Planned work | Fit slot | Common updates/s before allowance | Required after the declared1.20 time multiplier |
|---|---:|---:|---:|
| Two163,840 root prefixes |1.20h|75.85|91.02|
| Two81,920 prefixes |1.20h|37.93|45.51|
| Two163,840→650,874 continuations |2.20h|122.99|147.59|
| Two163,840→327,680 continuations |2.20h|41.37|49.65|
| Two81,920→650,874 continuations |2.20h|143.68|172.41|
| Two81,920→327,680 continuations |2.20h|62.06|74.47|
| Three65,536-update heads |1.00h|54.61|65.54|
| Three32,768-update heads |1.00h|27.31|32.77|

The corrected actual-prefix formulas are present. The0.15h pilot is a charged hard cap, not an obligation to finish4,096 timed updates regardless of elapsed time. Qualification, snapshots, hashing, loader work, failed attempts and any discarded pilot fits count. An inability to complete the pilot or its forecast is a resource-limited result, not negative evidence about attention. The proposed80% timestamped available-memory threshold is an admission rule, not evidence that all activation tensors fit.

The local head admission must be remeasured after the R2-1 substitution and include all three heads, encoder recomputation, centroid fitting and profile work. The gated control's cheaper arithmetic should not be filled with artificial operations merely to imitate attention cost. Report equal-event utility alongside actual wall time. The upfront policy of shortening all head horizons together, or leaving the contrast unrun, is preferable to removing its indispensable control. Do not use a favorable intermediate score to choose a cost fallback.

**Minimum for the mixer claim:** the existing two A/G OpenAlex roots, common initial function and successful-event stream, primary163,840 endpoint if admitted,81,920 descriptive checkpoint, fixed rank-code and displayed-map gates. A cost-selected81,920-only pair is explicitly weaker. It tests the specified normalized mixer against the specified multiplicative mixer on a common full-input construction. No additional J fit, early32 root, rotation sweep or full-density projection is indispensable to this bounded question.

**Minimum for the access/decoder claim:** one prospectively selected, qualified frozen root plus exactly three heads: full attention, p-only attention, full-value gated control. Hold default-view selection, candidates, chart events and truth fixed. First require improvement over unchanged root coordinates in that same window. Full/p-only then tests benefit from the additional features; full/gated tests the chosen decoder mechanisms at measured cost. If attention does not beat the gated head at the registered useful margin, it has not earned a decoder advantage. A chart-conditioning-specific claim remains untested without a constant-chart control; the proposal correctly leaves it outside this roster.

The expensive650,874 continuation is not logically necessary before the three-head mechanism test. If the coordinator prioritizes access and the full card is unaffordable, a prospective substitution of the retained qualified prefix as the frozen parent is scientifically defensible and preserves all three controls. It would be a weaker training horizon, recorded before head outcomes, not a fourth fit or extra budget. The current card may instead leave local testing unrun; in that case its initial result answers only the mixer question. This is a scheduling recommendation, not an additional closure requirement.

A weak global 3D readout does not by itself refute the full bank or local-access hypothesis. The card can reasonably decline an automatic local continuation after unacceptable root behavior while reporting that distinction. Reusing a retained incumbent overview with the new hidden/local system would be a separate follow-up contract: it must name both producers, inherited support and preprocessing, router/frame dependencies, extra resident state, duplicate forwards, cache bytes and total cost. It is not a free substitute inside this frozen recipe.

**Choice against R1:** R2 is the more informative exploratory replacement because it changes where source information can be used. The bank theorem and source-access interface survive even if attention loses to G or the gated head. R1 remains an implementationally simpler, design-closed fallback, but cannot answer whether useful local information bypasses its early code. A switch after an R2 pilot must retain that spent work in the ledger; it does not create a fresh six-hour entitlement. Neither a positive R2 score nor a cross-card score difference would isolate all differences between the two recipes. Actual cost and fit outcomes remain unknown; neither family is rejected.

## Verification receipt and coordinator handoff

I replayed the submitted tiny script once successfully using `python3`; its JSON matches the submitted receipt after excluding time and RSS. An initial `python` launcher attempt failed because that executable was absent and performed no computation. The independent [reviewer sketch](round2_reviewer_checks.py) and [receipt](round2-reviewer-checks.json) use pure Python binary64, nice19, empty CUDA visibility, all four thread variables set to one, a512MiB address-space cap and10-second CPU cap. The independent job used16MiB RSS and one process. It checks frozen hashes, bank algebra, the shared-code counterexample, the scope of the chart-rank witness, zero-output gradient behavior, parameter counts and admission-rate arithmetic. These checks are research verification, not model performance or production qualification.

The strongest surviving idea is the unnormalized injective source bank and its bypass to local charts. The most serious objection is R2-1's hidden common22 code in the funded decoder control. The minimum repairs are a three-head substitution and a single primary-view definition. After those design repairs, test the two-root form if admitted, then the conditional three-head form if it fits the same portfolio envelope. Future implementation qualification, source-neighbor quality, useful payload at scale, seed/basis robustness and any promotion decision remain open.
