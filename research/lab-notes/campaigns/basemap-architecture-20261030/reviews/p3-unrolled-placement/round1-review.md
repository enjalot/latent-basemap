# P3 round 1 independent review

**Disposition: repair then test the minimal form.** The stated convex energy, gradient, Hessian bound and finite-step contraction are valid. No mathematical blocker was found in that construction. The principal weaknesses are a limited direct control, an incompletely specified source-pair gate, and an untested attribution of display improvement to the lifted hidden geometry. The chart extension needs a separate implementable experiment card before admission. None of these findings rejects learned optimization or named charts as families.

Reviewed October 30, 2026, independently of the other architecture drafts. This review covers [round1-proposal.md](../../tracks/p3-unrolled-placement/round1-proposal.md), [math.md](../../tracks/p3-unrolled-placement/math.md), [sources.md](../../tracks/p3-unrolled-placement/sources.md), the original CPU sketch and its saved results. Reviewed SHA256 values are recorded at the end. No GPU, trained model, corpus, protected numerical outcome, source-neighbor rebuild or queue modification was used. New artifacts remain in this reviewer directory.

## What is actually proposed

The minimal model is a residual MLP producing a 32D warm state, followed by four tied nonlinear corrections of a 34D/35D state. A frozen 64-by-768 probe matrix supplies sigmoid features of the current embedding. Each correction pulls toward the learned warm state while fitting those probe features through a learned low-rank logistic field. Only the final two or three coordinates are displayed. The outer graph-pair loss teaches the field; its internal energy is not an independently established layout objective.

This is an **F map**: inference inputs are the canonical 768-vector and a version fixing preprocessing, probe calibration, weights, step count, precision and frame. It has no corpus search, arrival-batch optimization, persistent solver history or reference-population input. Fixed K removes adaptive stopping as a source of query coupling. Exact byte invariance still requires the actual qualified arithmetic implementation, as the proposal correctly states.

The ambitious form is an **A map**: a frozen 64D root, sixteen training-derived prototypes, top-two membership with fixed ties, chart-specific heads, frame transforms and a boundary/fallback policy. A chart coordinate additionally depends on its named chart ID. Reference membership, chart IDs, duplicate local-coordinate payload and indexes are part of the service. Local frames cannot be concatenated into one global Euclidean ranking. There is no T layout in the specified design.

The strongest plausible mechanism is a useful inductive bias: an input-injected, tied, contractive residual head may be easier to train than an equally small unconstrained head. The proposal also offers unusually clear inference dependencies and diagnostic quantities. Its strongest limitation is equally clear: the energy is learned through the same outer pair objective, so solving it well supplies no independent evidence that the resulting geometry is good.

## Independent primary-source checks

| Primary source inspected | Exact support checked | Consequence for P3 |
|---|---|---|
| [Amos, Xu and Kolter, ICNN](https://proceedings.mlr.press/v70/amos17b/amos17b.pdf), §3.1 Eq. (2)/Proposition 1 and §3.2 | Convex nondecreasing activations and nonnegative intervening weights preserve convexity in designated variables. Partial input convexity permits unrestricted conditioning inputs. | P3's affine-softplus sum is a simpler valid conditional-convex construction. Its positive quadratic supplies strong convexity. The paper does not make training convex or guarantee layout quality. |
| [Winston and Kolter, monDEQ](https://papers.nips.cc/paper/2020/file/798d1c2813cbdf8bcdb388db0e32d496-Paper.pdf), §3.2 Theorem 1, §3.3 Proposition 1/Eq. (5), §3.4 Eqs. (6)–(7) | Existence from strong monotonicity is distinct from convergence of naive iteration. Forward-backward and Peaceman–Rachford methods have their own conditions; the former depends on monotonicity and Lipschitz constants. | The proposal correctly refuses to infer stable explicit recurrence from a unique root. Its skew example is sound. P3's symmetric positive Hessian permits its stronger gradient-descent bound, which must be derived for P3 rather than borrowed from monDEQ. |
| [Bai, Kolter and Koltun, DEQ](https://arxiv.org/html/1909.01377), §3.1.1, §3.1.2 Theorem 1/Eqs. (7)–(8), Appendix E “Imbalances within minibatches” | The implicit derivative is evaluated at an equilibrium. The memory argument avoids storing a forward trajectory; minibatch members can require unequal solve work. | Ordinary differentiation of the four released steps is correct. Applying an equilibrium backward rule at that output would change the derivative. The proposal correctly makes no constant-trajectory-memory claim for its finite unroll. |
| [Gregor and LeCun, LISTA](https://icml.cc/2010/papers/449.pdf), §3 Eqs. (4)–(6), §3.2 and Algorithms 3–4 | A fixed learned computation approximates optimal sparse codes for a specified sparse-coding problem. Learned finite encoders need not inherit asymptotic solver behavior. | This supports the architectural analogy. P3 differs materially: it learns the energy itself from downstream pair supervision, without an independently qualified optimal layout/code target. LISTA's approximation evidence is not evidence for P3's source geometry. |

I also inspected the official [DEQ `anderson` implementation](https://raw.githubusercontent.com/locuslab/deq/master/lib/solvers.py), particularly its `gx.norm()`, aggregate relative residual and `lowest_xest` selection, and [monDEQ `MONForwardBackwardSplitting.forward`](https://raw.githubusercontent.com/locuslab/monotone_op_net/master/splitting.py), particularly the tensor-wide `.norm()` stopping ratio. The cited batch-coupling route exists in these inspected files. A batched numerical solve can return a different iterate for an unchanged point when other rows change. Fixed K prevents that route; it does not certify GPU arithmetic parity. Pin commits before reuse because these are mutable `master` URLs.

The remaining bibliography entries—unfolded-ISTA convergence theory, OptNet, Jacobian regularization and learned-optimizer stability—were not independently rechecked in this review and are not needed for my acceptance of the core algebra. I found no reliance on secondary summaries in the claims verified above.

## Mathematical audit and independent constructions

### The stated contraction survives re-derivation

With fixed q,w,c and tau=mu=1,

\[
g(s)=s-c+V^T[w\odot(\sigma(Vs+b)-q)],\qquad
H(s)=I+V^T\operatorname{diag}(w\odot p\odot(1-p))V.
\]

For 0≤w≤1 and ||V||₂≤2, I≤H≤2I. For two states, integrate H along the segment between them. The gradient-step difference is `(I−alpha*H_bar)*(s−s')`. For alpha∈[1/4,1/2], all its eigenvalues are nonnegative and at most 1−alpha. Hence four alpha=.5 steps give a 1/16 distance bound; an arbitrary learned sequence in the interval has worst-case factor (3/4)^4≈.3164. This is a **within-input solve bound**, not a bound on the complete input-to-output network's sensitivity or its neighborhood distortion.

The preconditioner argument is also correct in the P⁻¹ norm. With P eigenvalues in [.5,2], the safe uniform upper step is .25, not .5. If retaining a `[1/(2L_eff),1/L_eff]` parameterization with worst-case L_eff=4, its interval is [.125,.25]. An implementation must make that override explicit.

### A sharper sufficient-statistic interpretation

For the minimal w=1 field, define

\[
\psi(s)=\sum_j\operatorname{softplus}(v_j^Ts+b_j),\quad
z=c+V^Tq.
\]

Completing the square gives

\[
E_x(s)=\tfrac12\|s-z\|^2+\psi(s)+\text{constant}(x),
\qquad s^*(x)=\operatorname{prox}_{\psi}(z).
\]

The equilibrium sees only the **35D statistic z**, although the finite recurrence also retains c as its initialization. The map from z to s* is itself injective: its Jacobian has eigenvalues in [1/2,1], and globally `||z−z'||/2 ≤ ||s*(z)−s*(z')|| ≤ ||z−z'||`. Distinctions can nevertheless be lost before it, when forming z, or after it, when selecting y. This is more precise than saying “strong contraction causes collapse.”

In particular, different warm states can cancel different probe moments. For scalar V=1, b=0, take `(c,q)=(.1,.4)` and `(-.1,.6)`. Both have z=.5 and equilibrium zero. Four legal alpha=.5 steps reduce their state separation from .2 to **.00395636**. Unlike the proposal's nullspace construction, this example does not require identical warm states. With a zero hidden trunk and a direct readout `c_y=.5−q`, it is a realizable special case of the proposed head. A more accurate internal solve can erase distinctions supplied by the warm readout.

The proposal's separate nullspace construction is valid as an existence example: rank `[V.T; C]` is at most D+d=38 versus J=64, leaving at least 26 probe directions invisible when h0 agrees. With full-row-rank probes, nearby fingerprints can be realized by source inputs; this is not an estimate of how frequently trained corpus inputs occupy those directions. It should remain a failure construction, not a predicted collision rate.

### Correct source geometry can worsen while all energy checks pass

An independent source-valid construction uses three unit vectors in R^768, outside the 64 probe directions:

\[
x_Q=e_{67},\quad x_N=.09e_{66}+\sqrt{1-.09^2}e_{67},\quad
x_D=.10e_{65}+\sqrt{1-.10^2}e_{67}.
\]

Take A's rows to be e0,…,e63 and a=0. Every actual probe vector is q=(.5,…,.5). Source distances from Q are **.09009145 to N** and **.10012555 to D**, so N is the unique source neighbor. Let the warm hidden state carry `(10*x65,10*x66)` and let the warm display copy those components. Then Q=(0,0), N=(0,.9), D=(1,0), initially the correct ordering.

Choose one nonzero row of V: `2*y1`, with V_h=0; all other field rows are zero. This obeys ||V||₂=2 and embeds unchanged into the full 32+2 or 32+3 state. Q and N stay fixed. D's first coordinate follows

`1 → .619203 → .534315 → .522821 → .521473`.

Its energy, omitting constant probe terms, decreases

`1.126928 → .946229 → .938009 → .937861 → .937859`.

The wrong reference D becomes nearest after the first step. At step four the residual is only **.0003097**. Hidden geometry stays unchanged and V_y is nonzero. Thus descent, small residual, useful hidden geometry and nonzero V_y together still fail to establish useful hidden-to-display correction. This confirms a limitation the proposal acknowledges; it does not show trained models will select these weights.

### Finite backward checks and zero-residual trap

For an individual parameter V[j,l], the fixed-state derivative of g contains **both**

`e_l*(p_j−q_j) + v_j*p_j*(1−p_j)*s_l`.

The center c is also reinjected at every step. Stopping its gradient or treating one occurrence of V as a detached decoder would optimize a different finite model.

My independent [standard-library CPU check](reviewer_cpu_check.py) propagated parameter tangents through all four steps and compared them with central differences for V,b,c,q and all step sizes. The largest absolute discrepancy was **3.21e−11**. This validates the algebra, not a future PyTorch implementation.

There is an exact P3 example where a zero forward residual does not validate implicit backward. Set c=0,V=1,b=0,q=.5,alpha=.25. Every iterate is exactly zero. Yet `ds*/dq=.8`, while `ds4/dq=.6212768555`: a **22.34% relative difference**. This supports the proposal's existing caution; no correction to its implicit-gradient claim is required. Keep this as a future implementation witness.

## Severity-ranked objections and closure requirements

### R1 — High: the direct comparison does not test the strongest simple decoder

**Type: limited comparison/attribution.** Proposal lines 146–152 and 188–194 promise a comparison with a static decoder of the same information. C0 is a learned trunk plus a linear readout of h0 and q. The additional correction head is the only place q participates in nonlinear interactions with h0. C1 beating C0 therefore does not show that iteration is preferable to a small nonlinear static head. C2 usefully tests transpose tying, but is still tied across time: its independent U and R are not a four-layer untied-depth control.

**Repair:** Replace C0 in the minimum three-arm roster with a concrete static residual head, or narrow the advertised conclusion. One almost exactly parameter-matched choice is

`s = c + B2*sigmoid(B1*[h0;q]+b1)+b2`, with `B1:17×96`, `B2:35×17`.

It adds 2,279 scalars versus C1's 2,308 and exposes the same final h/y auxiliary losses. Total trainables are **3,578,666 versus 3,578,695**. It needs 4,454 dense correction FLOPs versus 35,840 for C1, with the same much larger trunk/probe cost. It is a serious simpler alternative, not an intentionally wide baseline.

Initialize C2 with U=V and R=V.T so C1/C2 start from the same function, then release the tying constraint. Name that contrast “gradient tying versus independent input/output field matrices.” A separately trained time-untied control is only necessary if the eventual claim concerns across-step sharing/depth; reserve it as a conditional diagnostic instead of adding every control now.

**Closes with:** executable control shapes/counts, common information/loss/exposure, common-function C1/C2 initialization, measured time and conclusions restricted to the contrasts actually run. The original C0 can be a separately costed diagnostic; it need not expand the first roster.

### R2 — High: the primary pair-error gate and changed sampler are not yet executable specifications

**Type: experiment validity prerequisite.** The proposed 10% heldout “direct source-pair error” lacks a declared pair panel, target construction, positive/negative mixture, normalization and aggregation rule. Exact source-top-15 truth is not automatically the fuzzy p_ij used to train the graph BCE. The runtime `_low_dim_qs` also distinguishes `legacy_lp`, `umap` and `gcauchy`, and its rank-window branch changes negative weights. “Pinned loss” without a configuration/hash does not settle these choices when switching to uniform negatives.

**Repair:** Write the actual display and hidden kernels, a,b/other exponents, scale calibration, target p_ij, pair weights, negative rate and reduction. Name the graph/role bindings and define whether the heldout gate uses heldout graph edges or an existing exact-truth near/far panel. The latter is a distinct diagnostic target. Do not construct fresh development fuzzy targets implicitly or let development outcomes set prevalence/scale. Disable or explicitly recompute inherited rank-window importance scaling when using uniform negatives. Log positive and negative losses for y as well as h.

**Closes with:** a frozen scalar metric definition, a replayable model-independent pair stream/panel and a small fixture covering targets, weights, zero distances and repeated endpoints. Existing qualified truth can be reused; no new source graph is requested by this review. A uniform-sampler mechanism result remains conditional on that sampler, and an incumbent improvement still requires the full utility profile.

### R3 — Medium: the proposed measurements do not identify the role of higher-dimensional correction

**Type: unresolved empirical mechanism.** Nonzero V_y, better hK source retrieval, lower energy and improved yK can coexist with no useful influence from evolving h. In the construction above V_h=0, so y correction is entirely a probe-conditioned display head. More generally the cross-state derivative is `V_y.T*diag(p*(1−p))*V_h`, which can vanish even when V_y has full display rank. The claim that learned hidden geometry drives better display needs its own dependency measurement.

**Repair:** Add calibration diagnostics of the mixed block and compare the frozen model's normal recurrence with h clamped to h0 during display updates. Report the resulting coordinate change and direct-source quality change. This intervention is a dependency diagnostic, not a separately optimized causal architecture control. If a positive scientific claim still specifically credits evolving hidden geometry, spend the conditional diagnostic allocation on a trained y-only/probe head using the same h0,q information, or narrow the conclusion to conditional nonlinear correction.

**Closes with:** a stated narrower claim or a measured hidden-path contribution with quality retained, and a clear distinction between inference ablation and trained comparison. The proximal/cancellation and source-order examples should be incorporated into the revised account of what energy convergence can and cannot establish.

### R4 — Medium: mathematical validity has not yet been transferred to a training implementation

**Type: implementation risk, not an algebraic error.** The original sketch checks dE/ds, not the outer gradient through the released model. Its per-row invariance check deliberately uses identical scalar row execution, so it cannot qualify vectorized serving. The exact norm enforcement method, its gradient treatment and the ambitious preconditioned step interval are still open.

**Repair:** Specify a certified norm constraint/projection, the step parameterization and precision. At training time keep gradients through every finite step, c, the tied V occurrences and any input-conditioned gates; keep those gates fixed only with respect to the state solve. Export the effective constrained weights. Test parameter backward and canonical singleton/mixed/reordered/reloaded paths in the actual implementation. A cheap power-iteration estimate is not a certified spectral upper bound. A Frobenius substitute changes expressivity and must be predeclared.

**Closes with:** a concrete implementation plan and explicit qualification tests, including the zero-residual derivative witness and preconditioner override. The independent tangent test supplied here closes the underlying algebra question only. None of these runtime tests is authorized to execute on GPU during this review session.

### R5 — Medium: fit/update equality does not establish the proposed cost or information equality

**Type: cost/admission risk.** The dense parameter/FLOP arithmetic is consistent, but +15% time is only a forecast. Four serial nonlinear stages, norm enforcement, retaining h outputs and its auxiliary loss, endpoint reuse, negative-event generation, transfers and export qualification can change throughput. Conversely, uniform negatives may remove incumbent rank-refresh work. A 67-minute baseline cannot identify these offsets.

The 95% positive-endpoint threshold is useful but not sufficient exposure accounting: seeing each endpoint once does not mean the same distinct edges or edge-weight mass were trained. Aggregate repeated events remain about 268.37M per fit at the stated horizon. The proposal correctly does not call these unique samples.

**Repair:** Specify counts/histograms for distinct weighted positive edges, endpoint/family/cohort exposure and negatives, in addition to successful updates. Admit the complete six-fit, projection and scoring roster after a cost-only measurement of its actual paths. State whether retained checkpoints are weights-only; optimizer-bearing copies can materially change the .35 GiB envelope. Give equal-update and equal-wall-time conclusions separately. Keep the CPU scoring allowance separately charged.

**Closes with:** measured admission, a complete stage table and reproducible exposure counters. The 2.25-hour screen and conditional 5.75-hour extension are plausible planning envelopes, not established bounds. If six adequate fits do not fit, narrow the declared roster and preserve the omitted conclusion as unresolved.

### R6 — Medium: the chart extension is a coherent contract but not yet a discriminating experiment

**Type: target/frame and cost design gap.** The r=64,J=128,K=8 root is not produced by the r=32,J=64,K=4 initial experiment. Its preparation cannot be treated as inherited from that experiment. The alternative 5.75-hour branch does not specify chart update horizons, duplicated-edge weights, negative populations, per-chart exposure, prototype construction or the exact direct-chart architecture.

Frame transforms are called affine in the byte count but otherwise described using reflection/scale conventions. An arbitrary affine transform can change Euclidean rankings; a similarity transform cannot. “Same T_j” across independently trained charts also needs a concrete construction, especially when overlap training influences their gauges.

**Repair:** Before admission provide one exact chart roster and full cost including the different root. Define shared-root/router identities, top-two membership, edge duplication weights, eligible negatives, direct-head shapes and support exposure. Declare whether T_j is a similarity used for display/transition measurement or part of the ranking metric. Use a fixed frame-fitting policy with its training role and cost; do not silently distort geometry to reduce seams. Retain the specified root-all, root-filtered and fixed-eligibility direct/corrected-chart comparisons. Freeze one selected-view policy; no oracle or budget-dependent chart selection.

**Closes with:** that separate card and qualification of the full-source coverage identity `1−R=(1−C)+(C−R)`, payload/tails, frame metric and same-point movement. Until then defer the ambitious branch. This does not block the minimal F experiment.

### R7 — Low: refresh the dated evidence snapshot without rewriting its history

**Type: evidence freshness.** The proposal correctly labels its 03:15:59 snapshot. The [batch2 report](../../../basemap-universality-capacity/batch2/report.md), read here at its **03:22:30 UTC** update, now contains OpenAlex 3D density rows: clean1M, serving1M and serving16M. The serving16M B250 gain is +4.902 pp, with original1M-target gain +1.914 pp. This does not supply a clean16M result or a full-catalog conclusion.

**Repair/closes with:** update the revision's evidence timestamp and exact population statuses; retain the original round1 snapshot. Do not fault the initial submission for results published after its stated read time.

## Cost, serving and target audit

I independently reproduced C0/C1/C2 trainable counts at d=3: **3,576,387 / 3,578,695 / 3,580,935**. The frozen probe layer has 49,216 scalars. Minimal C1's FP32 state is **14,511,644 bytes**, and its stated **7,278,144 dense FLOPs/point** includes the four corrections. These are payload/arithmetic quantities; the nonlinearities, scalar work, preprocessing and allocator/kernel costs are excluded as disclosed.

The ambitious arithmetic is internally consistent: root 3,626,574 trainables, 4,487 per chart, sixteen charts, 99,648 frozen scalars, **15,192,056 FP32 bytes**. Its roughly 7.70M root and 10,112 per-chart dense FLOPs do not establish insertion latency. Training requires the ordinary K-step graph plus trunk activations, gradients and optimizer state; no implicit-memory saving has been smuggled into the proposal.

Global coordinate payload is 8/12 bytes per record before IDs/indexes. Root plus two local 3D coordinates costs 36 bytes before chart IDs/indexes. The document correctly discloses the alternative embedding-transfer/reprojection dependency. Placement requires no source support/index, unlike the measured native atlas. A future service comparison must include source preprocessing, startup, routing, projection and payload under the same scope; the existing 106/171 ms atlas figures are not a forecast for P3.

The proposal responds appropriately to several measured failures. A smooth final up activation and probe skip bypass the specific all-zero-final-ReLU pathway, but only the matched controls can attribute benefit. Direct source-pair training avoids incompatible coordinate-teacher averages, but pair targets can still be poor surrogates. Native 3D is a sensible common output dimension. No fixed field can respond to newly added competitors while holding all old coordinates fixed, and no hidden width removes final-dimensional neighborhood obstructions. The source-star examples are conservative valid B1 constructions, not explanations of measured B15 magnitude.

Local evidence checked includes the owner clarification and later window amendment; the capacity check-in; batch2 report, atlas/window/seam/insertion/native3D/overview reports; design-space teacher-floor and depth findings; the exploration and metric guides; latest basemap log; and read-only `mlp.py` plus relevant `core.py` kernel/endpoint/loss paths. No protected linked numerical reserves were opened.

## Minimum discriminating future test

Keep one three-arm native3D experiment in each core space: **C1, common-function-initialized C2, and the nonlinear static head from R1**. Keep the declared 1M family-audited support, source graph, counter-seeded positive/negative events, hidden objective, preprocessing and 81,920/163,840 successful-update checkpoints. This preserves six fits and approximately the proposed initial envelope. The original linear C0 is optional, not an excuse to omit the stronger static comparison.

Before fitting, freeze R2's exact metric, R4's constraints and the full stage/exposure accounting. Retain the source-pair useful margin separately from +.5 pp B15, broad-budget harm margins, inverse-budget tails, collisions, fixed cohorts and multiscale panels. A lower internal E cannot pass a source gate. Require the prospective comparison family and interpretation of the two checkpoints; query-family intervals remain conditional on one fixed fit per arm, not seed/draw robustness.

Use the frozen K=4 model's t=0/1/2/4 states, hidden-clamp diagnostic and a calibration-only K=64 endpoint to interpret the mechanism. K=64 must remain a diagnostic with separately counted work; it cannot replace the released output. If additional iterations lower energy but worsen source utility, record surrogate mismatch. If C1 matches a cheaper static head, prefer the simpler method on the measured frontier. If C1 improves only against C0/C2 but no static comparison exists, report precisely that narrower finding. If learning continues, exposure is inadequate, or costs prevent adequate paired fits, call the result inconclusive/resource-limited rather than rejecting the family.

A positive minimal test can justify the proposed matched 4M comparison. The chart branch is an alternative use of conditional work after R6 is repaired. **Eight GPU-stage hours is 16.7% of the entire 48-hour portfolio**, so it is a cap request requiring prioritization, not an entitlement. No execution or allocation is authorized by this review.

## Reproducibility and coordinator handoff

The independent synthetic check ran in about **.0013 s** with **12.25 MiB peak RSS**, one worker and no numerical packages. It used this command and enforced a 512 MiB address-space cap internally:

```bash
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nice -n 19 timeout 30s \
  python3 reviews/p3-unrolled-placement/reviewer_cpu_check.py
```

The command assumes the campaign directory. Results are preserved in [reviewer-cpu-results.json](reviewer-cpu-results.json). These are synthetic algebra checks and counterexamples, not trained-map or runtime qualification results.

**Strongest insight:** the minimal equilibrium is a proximal map of `c+V.T*q`; it can cancel warm-start information, so more accurate solving is not a geometry argument. **Most serious objection:** the stated one-shot comparison lacks a nonlinear static head with the same h0/q information, and the primary source-pair gate still needs an executable definition. **Minimum future discriminator:** the repaired six-fit C1/C2/static roster with full source utility and hidden-path diagnostics. **Budget:** the 2.25+5.75-hour proposal is compatible with a 48-hour portfolio only as a conditional, measured-admission request; preserve that cap rather than adding all suggested diagnostics automatically.

The useful part surviving a negative result is a compact, strictly pointwise, bounded-computation head with auditable finite derivatives and no support-search serving dependency. A negative would reject this tested energy/initialization/training recipe at its measured exposure. It would not reject all recurrent, implicit, high-dimensional or chart architectures.

Reviewed source SHA256 values:

| File | SHA256 |
|---|---|
| `round1-proposal.md` | `65a322ac71ad2f3b1ae5ee75140da52e61bc2320bfca10c27f6a16621c96f445` |
| `math.md` | `48ec39c5529fab6feab76980146ea3f37f3820e895a85676a20754425173fa84` |
| `sources.md` | `a824e4782eb857a664c08a17787e8269e73eddebc7e3d8553a16a37d835626bc` |
| `cpu_sketch.py` | `f1b9ea08143f0f0ef49fe83e6cc845720aee75d509a9abf23eb8ee1b6eeb4492` |
| `cpu-sketch-results.json` | `90ec2444f11eafc757f6c984922309853318d96b2681e85a71f01a677e10be9f` |
