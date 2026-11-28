# P3 round three mathematics: replacing an operator without losing its ranks

2026-10-30. These derivations concern the finite teacher and static students in [round3-proposal.md](round3-proposal.md). They are not a proof that distillation works on either corpus. The field remains the qualified six-step R2 map, not a converged energy minimizer. All displayed comparisons transform both queries and references with the map being scored.

## 1. The complete teacher input and the actual replacement

Freeze a qualified R2 teacher T at its 163,840-update endpoint. Its common feature function produces

`z_T(x)=[c_T(x); δ_T(x); ω_T^16(x); ω_T^64(x); ω_T^128(x)] ∈ R^371`.

For clarity, the frozen body has the R2 layout `768→1024→768`, two 768-wide residual linear blocks, then `768→1024→35`, with its qualified residual/activation implementation. If its output is v, `c=8v/sqrt(64+||v||²)`. With the exported 128 source prototypes u_j, `d_j²=2-2 clip(<x,u_j>,-1,1)`, `δ_j=sqrt(β²d_j²+.05²)`, and `ω_j^l=.95 softmax_j(-d_j²/τ_l)+.05/m_l` over the nested `m_l∈{16,64,128}`. β, the three τ values and all source prototypes are frozen teacher values, not refit on consumer data.

The target starts at `s_0=c` and takes two steps at each level, using frozen learned locations L_j and step sizes η_t:

`G_l(s)=.5[c+Σ_(j≤m_l)ω_j^l(L_j+δ_j(s-L_j)/sqrt(||s-L_j||²+.05²))]`,

`s_(t+1)=(1-η_t)s_t+η_t G_l(s_t)`.

The exact target is s_6. Its center/step values and canonical reduction arithmetic are the qualified R2 release; no converged solve or extra source neighbor enters target production.

The teacher's fixed locations and six step sizes define a deterministic function `H_T:R^371→R^35`, evaluated on the valid feature image, with `s_T(x)=H_T(z_T(x))`. The first 32 coordinates are ζ and the final 3 are y. The identity of the full feature function, not just its shape, freezes: copied trunk, β, source prototypes, temperatures, canonical arithmetic and input preprocessing.

Both students use the same static architecture

`s_θ(x)=Π_ball8[c_T(x)+B2 SiLU(B1 z_T(x)+b1)+b2]`.

The 35 outputs share one 64-unit hidden layer. The auxiliary student ζ coordinates are not subsequently read by its y output; the static replacement specifically removes that recurrent hidden-state interaction. Preserving the teacher's useful source ranks would show that this interaction need not remain in this release's inference graph, while its influence on the inherited feature training remains.

Here B1 is 64×371, B2 is 35×64, and their biases have 64 and 35 entries. Only these 26,083 head parameters train. The 3,579,172 inherited trunk/β parameters and 98,307 frozen source/temperature values remain resident. Teacher locations and step sizes are absent from student serving. A student therefore has 3,605,255 resident neural scalars, slightly **more** than T's 3,583,658; this is a sequential-work replacement, not parameter compression.

The complete z matters. For an arbitrary student input Z and teacher output Y, squared-error risk decomposes as

`E||f(Z)-Y||² = E Var(Y|Z) + E||f(Z)-E[Y|Z]||²`.

Here `Y=H_T(Z)` deterministically, so the first term is zero. There is no inherent ambiguity caused by omitting a teacher-side per-query input. By contrast, a c-only student can have positive conditional variance when equal warm states have different source ranges/affinities. Its irreducible regression error would not establish the need for six inference steps. Fixed width, finite training, regularization and extrapolation can still make approximation poor even with complete z. No function-class containment theorem says this 64-unit head represents every six-step field.

Freezing a finite operator does not make its arithmetic free. Kernel fusion can remove dispatch/temporary costs while still computing the same six updates; that optimized teacher is the relevant timing comparator. A learned replacement approximates a different computational graph and requires target production and training. “Static” does not mean the original finite unroll lacked a fixed computational graph.

## 2. When iteration really folds away

If an operator has fixed affine steps `s_(t+1)=A_t s_t+B_t z+b_t`, with affine s_0, substitution gives a single affine function of z: multiply the fixed A matrices and sum each injected B/b after the appropriate suffix product. That can be folded analytically without fitting a teacher-label dataset. It is a statement about linear algebra, not an assertion that training both parameterizations is equivalent.

R2's terms `δ_j(s-L_j)/sqrt(||s-L_j||²+.05²)` have state-dependent directions. They are not generally affine in z and cannot be folded by that argument. M3's frozen nonlinear operator has the same distinction: its constant-gate, linear-flux limit folds, while its general radial flux does not. A nonlinear static approximation may nevertheless be adequate on the used feature distribution. Conversely, a finite unroll is already a feedforward composition; approximability by some unrestricted network supplies no bound on the width, training data or latency of our specific student.

Near a feature point z0, an ordinary Taylor model has remainder at most `(M/2)||z-z0||²` if the teacher's Hessian norm is uniformly bounded by M along the segment. R2's unstable branch witness makes such bounds potentially poor over useful neighborhoods. A local affine surrogate is neither a global compiler nor a reason to omit the nonlinear static control.

## 3. The training intervention and its gradient

The pair-only student P receives the exact R2 source-pair objective `L_native=L_y+.1L_ζ`. The distilled student D receives `L_native+L_dist`. They have identical frozen producer features, initialized heads, event IDs, pair targets, optimizer and successful-update clock. The intervention is additional teacher-output supervision, not extra inference information or a different architecture.

For a point define

`d(s,t)=||y-y_T||²/3 + .1||ζ-ζ_T||²/32`.

For M=16,384 pair events `(i_e,j_e)`, including every repeated event,

`L_dist=(1/(2M)) Σ_e [d(s_i,t_i)+d(s_j,t_j)]`.

This weights each point by its actual endpoint multiplicity, `ν_i=count_i/(2M)`; it is not a uniform mean over unique projected endpoints. Conditional on the sampled events, the added output gradients are

`∂L_dist/∂y_i = (2ν_i/3)(y_i-y_Ti)`,

`∂L_dist/∂ζ_i = (.2ν_i/32)(ζ_i-ζ_Ti)`.

The output-space Hessian contribution is block-diagonal and nonnegative. It anchors a particular teacher frame and discourages movement away from its function. It does not make the neural optimization convex or certify a better source objective. The teacher need not minimize the native objective over arbitrary free coordinates, so even exact mimicking can preserve teacher mistakes. Native loss can also pull D away from its teacher; approximation error must be measured, not inferred from the loss's name.

For `a=B1z+b1`, the differentiable interior head Jacobian is

`D_z s = DΠ [C + B2 diag(SiLU'(a)) B1]`,

where C selects the c entries of z and `SiLU'(a)=sigmoid(a)+a sigmoid(a)(1-sigmoid(a))`. The source derivative further multiplies by `D_x z_T`. The inherited backbone is frozen with respect to training parameters but remains part of the input-to-output function. No source-to-feature Jacobian target or second-order training is included. The original canonical projection/endpoint conventions apply at the radius boundary.

For squared pair radius r² the native scalar derivative is

`∂ell/∂r²=1/(1+r²)-(1-p)/(r²+1e-6)`.

Gathering unique endpoint features does not remove the multiplicity in either native pair gradients or teacher gradients. This is a required scalar-versus-batched implementation check.

## 4. Coordinate error sufficient conditions for rank preservation

Let teacher/student displayed coordinates be t_i,u_i and let `e_i=||u_i-t_i||₂`. For query q and reference j, the reverse triangle inequality gives

`|d_U(q,j)-d_T(q,j)| ≤ e_q+e_j`.

Thus teacher order j before k is preserved whenever

`d_T(q,k)-d_T(q,j) > 2e_q+e_j+e_k`.

For a fixed finite reference population R with `E_R=max_(j∈R)e_j`, let d_(B),d_(B+1) be the teacher's B-th and(B+1)-th ordinary distances. The sufficient condition

`d_(B+1)-d_(B) > 2(e_q+E_R)`

preserves the teacher's complete top-B set. A uniform endpoint error ε gives the familiar sufficient gap `>4ε`. If every coordinate error is exactly zero, all distances and fractional ties are identical even when the gap is zero. Otherwise a cutoff tie has zero gap and this simple certificate is inconclusive, rather than evidence that the tie must change.

The condition is sufficient, not necessary: a shared translation or orthogonal transformation can produce large coordinate errors while preserving every distance and rank. Conversely, sufficiently small error relative to the **actual gap** can preserve teacher rankings even if the teacher has poor source rankings. With exact top-B agreement, the source truth weights selected at that budget agree too, so `R_U(B)=R_T(B)`; they need not be high. This is the missing bridge between approximation and retrieval, and it needs a margin.

For nonuniform errors, each reference has a valid distance interval

`I_j=[max(0,d_T(q,j)-e_q-e_j), d_T(q,j)+e_q+e_j]=[L_j,U_j]`.

For truth reference j, let `g_j^- = #{i≠j: U_i<L_j}` and `g_j^+ = #{i≠j: L_i≤U_j}`. If `g_j^+≤B-1`, j is guaranteed fully included; if `g_j^-≥B`, it is guaranteed excluded. Otherwise it is uncertified, including possible fractional cutoff ties. Summing source weights of uncertified items bounds the possible source-mass disagreement between any admissible perturbed maps. Computing these sharper intervals against every candidate is extra work; the initial card uses only the cheaper uniform-reference maximum and teacher B15 boundary gap.

All initial certificates are **ex post, finite-panel certificates** using errors measured on all clean 1M references and the scored queries. They are not uniform-domain bounds on future points. Error quantiles cannot replace E_R: even one high-error reference may become a false near neighbor for many queries. Trimming such references changes the eligible population and requires a different claim.

### Machine arithmetic and the finite-panel audit

The mathematical inequality concerns exact Euclidean norms of the stored FP32 coordinates. The primary score uses the qualified FP64 squared-distance arithmetic. An estimated positive margin is not automatically a formal certificate for that scorer. For ordinary correctly rounded FP64 subtraction, multiplication, summation and square root, without underflow/overflow or fast-math substitutions, a conservative relative norm enclosure is `hat_d/(1+γ) ≤ d ≤ hat_d/(1-γ)`, with `γ=2^-45`. This deliberately exceeds the standard γ16 bound for the three-dimensional computation. Nonzero differences of these bounded FP32 inputs, their squares and sums are in the normal FP64 range; exact zero is handled separately. The implementation must verify the stated arithmetic assumptions and use outward rounding for the enclosure operations.

Let L_out be the lower enclosure from the teacher's authoritative(B+1)-th distance and U_in the upper enclosure from its B-th distance; the common relative enclosure preserves the monotone bounds for all outside/inside items. Let e_q and E_R now denote upper enclosures of the coordinate errors and set h=e_q+E_R. A conservative **scorer-order** condition is

`(1-γ) max(0,L_out-h) > (1+γ)(U_in+h)`.

This guards the student's rounding as well as the teacher's geometric gap. If the runtime cannot validate these enclosures, report a numerical margin indicator only, not a certified guarantee. Obtaining E_R is an O(|R|) scan of paired coordinate errors, not a source-neighbor search. Teacher B15/B16 distances come from the qualified exact map scorer. The actual student source ranks are still computed; a certificate never replaces them.

## 5. Why low MSE and sampled derivative matching are insufficient

**Source-valid top 15 reversal with arbitrarily small coordinate MSE.** Put unit source vectors on a circle `x(t)=(cos t,sin t,0,…)`, query at t=0. Let the 15 nearest reference angles be `.1+jδ`, j=0,…,14, and 15 distractor angles `.1+(16+j)δ`. For small positive δ these source distances are strictly ordered. Give the teacher displayed coordinate y_T=t on one axis. Move each true-neighbor student coordinate by+16δ and every distractor by−16δ, leaving q fixed. All 15 distractors now precede all 15 truths: teacher B15 source mass 1 becomes student 0. The maximum coordinate error is 16δ and mean squared error over these 31 points is `30(16δ)²/31`, tending to zero with δ. The teacher cutoff gap is 2δ, so the sufficient margin condition correctly refuses certification.

Adding N−30 unchanged references at larger source/display angles makes the whole-population coordinate MSE `30(16δ)²/(N+1)`, arbitrarily small as N grows while the failure persists. This directly defeats a universal inference from an average regression loss at a large reference population. The finite examples in the CPU check use separated legal angles and exact, small map-coordinate displacements. This is a geometric witness, not a prediction of a trained teacher's error distribution.

**Teacher mistakes can be perfectly copied.** If U=T exactly, every coordinate and derivative distillation loss is zero and the whole retrieval profile is unchanged. Applying this to the R2 decreasing-energy/wrong-neighbor construction preserves its error. Useful teacher quality must be established before spending a compilation slot.

**Rank identity does not imply frame identity.** `U(x)=OT(x)+b`, with O orthogonal, preserves every map distance. Normalized distance/angle objectives also permit positive scale changes. These invariances are useful for geometry but cannot alone define a persistent shared screen frame. Conversely, large native-frame MSE need not be a source-fidelity failure. This card uses one canonical teacher frame and reports displacement separately; a student is a new release, and old placed-coordinate caches require a counted rebuild.

**Finite value-and-derivative data are not a uniform certificate.** On[0,1], a perturbation `a x²(x-1)²` and its derivative vanish at both endpoints but are nonzero in between. More generally `a∏_i(x-x_i)²` is invisible to finite value/first-derivative constraints at the x_i. If a genuine bound `||J_U-J_T||≤η` holds along a segment from a training anchor z0 to z, then

`||U(z)-T(z)|| ≤ ||U(z0)-T(z0)||+η||z-z0||`.

A global h-net plus such pathwise bounds would give ε≤ε0+ηh and hence a rank-gap condition. Neither sparse training points nor sampled Jacobian targets establish these assumptions in 371D.

For random input directions v with `E vvᵀ=I/d`, `E||ΔJ v||²=||ΔJ||_F²/d`. This explains a projected-derivative training estimator; it is not a worst-direction guarantee. With finitely many fixed directions spanning a proper subspace, a nonzero Jacobian error can annihilate every measured direction. These are reasons to consider Sobolev supervision only as a separately priced future target, not to quietly add it to this first compiler or claim certified unseen error from it.

## 6. A cheap student may be unable to follow a sharp teacher

If a student is L-Lipschitz in a feature direction, two inputs a,b imply

`2ε ≥ ||T(a)-T(b)|| - L||a-b||`

for any common uniform approximation error ε at those inputs. Thus a rapidly changing teacher can force either large student slope or approximation error. R2's legal six-step center derivative above 17,000 makes this a real possibility for its function family. The static head has no hard slope cap, so this is not an impossibility proof for it. It explains why smooth/low-norm approximation can miss narrow teacher branches, and why accurately copying an unstable teacher may also copy sensitivity. Branch metrics are descriptive; source utility decides whether copying is desirable.

The nonexpansive ball projection and the elementary SiLU derivative bound `|SiLU'(a)|≤1+1/e` give `Lip(H_θ)≤1+(1+1/e)||B2||₂||B1||₂`: use `sigmoid(a)≤1`, `sigmoid'(a)≤exp(-|a|)` and `|a|exp(-|a|)≤1/e`. The full input map also includes the unconstrained learned teacher feature function. This conservative estimate is not used as a serving-stability claim.

## 7. Amdahl's law and teacher amortization

Write warmed projector cost as `C_T=C_shared+C_field` and `C_U=C_shared+C_static`. Even a zero-cost replacement head cannot reduce total time below C_shared. With field fraction `p=C_field/C_T`, the maximum possible speedup is `1/(1-p)`, and a20% time reduction requires `p≥.20` before accounting for the nonzero static head. These are necessary bounds when shared work is actually identical; measure the teacher with its qualified fused/tiled implementation rather than an avoidable Python-loop bottleneck.

Nominal arithmetic already warns against assuming a useful gain: shared trunk/source dots are 7,346,176 operations/point; counted teacher head scalar-vector work is 101,504 and static dense head work 51,968. The leading reduction is about.665% of the teacher total, before nonlinear/kernel effects. All of the expensive learned feature trunk and source memory remain. A substantial latency win is possible only if the removed sequential field work accounts for a disproportionate measured share; it is unknown now.

For workload-specific mean savings Δt per placement, additional producer/consumer work C_extra amortizes after `N_break=C_extra/Δt`, provided Δt>0. Use measured mean/batch work, not a p95 quantile, in this arithmetic. Standalone cost includes teacher production and the controls establishing its usefulness; incremental reuse requires exact producer identity and a prior charged ledger. Reprojecting an existing population and rebuilding its coordinate index adds to C_extra. This card budgets its clean 1M experiment, not a free 100M deployment migration. All fits/failed pilots still count against the 48-hour research portfolio even if a production cost illustration omits research controls.
