# P1 round4 mathematical specification and limitations

This file supports the [complete primary card](round4-proposal.md). All identities below are exact-real statements unless a numerical qualification is explicit. They do not establish corpus quality, runtime, optimizer convergence or deployment parity.

## 1. Output width restricts two different objects

Write the nonlinear body as `h_θ:R^768→R^512` and the linear code as `z=Wh+b`, with `W∈R^(m×512)`. For a fixed θ,

`||z(x)−z(x')||² = (h(x)−h(x'))ᵀ M(h(x)−h(x'))`,

`M=WᵀW ⪰0`, `rank M≤m`.

When m<512 this is generally a pseudometric on the full feature space. Centering cancels from pairwise differences, and a common positive RMS scale divides M by s² without changing its distance order. The code loss acts on this metric. Training θ makes the source→metric map nonlinear, so a fixed-feature rank argument is not a lower bound on the complete learned2 encoder.

The affine router has `ℓ=A(Wh+b−μ)/s+a`. Choose class0 as baseline, define `D_c=A_c−A_0` and `δa_c=a_c−a_0` for c=1,…,K−1. Then

`δℓ = Gh+β`, `G=DW/s`, `β=D(b−μ)/s+δa`,

`rank G≤min(m,K−1,512)`.

The softmax and lowest-ID argmax can be recovered from logits `(0,δℓ)`: subtracting the common ℓ0 changes neither. K16 therefore has at most15 independent relative affine directions even when m=32. K64 can in principle use32, versus2 from m=2. This is an algebraic ceiling, not an assertion that any fitted router attains that rank or needs it.

The nullspace of D may contain code directions used by the distance objective. For example `D=(1,0)` leaves the second code coordinate invisible to routing while `||(0,1)−(0,0)||²=1`. A decoder consuming that second coordinate can distinguish points the router cannot. Therefore fifteen compiled logits do not reconstruct the full32D metric or decoder interface. Early reduction of the **training** code to15D would be a different optimization experiment, despite the final routing-only fold.

## 2. Nested function opportunities do not imply nested trained outcomes

Given any2D solution, define `W32=[W2;0]`, `b32=[b2;0]` and pad every router row with zeros. For any source batch, all pairwise distances, the code's batch-mean squared norm and total variance, global training RMS, affine logits and hard memberships are unchanged. Gate row norms and bias bounds remain valid. Thus the proposed32D function family contains a zero-padded2D solution, including this regularizer and router constraint. The per-coordinate variance rule abandoned in R1 would not have this same direct padding argument.

This does not say the wider default initialization reaches the padded solution, that Adam finds a lower generalization error, or that the staged router objective optimizes source coverage. The code objective samples uniform positive anchors; canonical source-top15 coverage is a different functional. Increasing m also adds15,390 encoder and480 router trainable parameters. A result belongs to an output-width parameterization intervention at matched body size and events. It is not an exact fixed-total-parameter comparison. A wider-body learned2 model would be another primary arm, not free padding of unused weights.

For the prospective initializer, entries of Q have variance1/512 and `W_m=Q[:m]/sqrt(m)`. Conditional on a deterministic body h with zero output bias,

`E_Q ||W_m h||² = m·||h||²/(512m) = ||h||²/512`.

Equal expected total energy avoids automatically giving32D a sixteenfold initial distance scale. It does not equalize the realized distances or per-parameter gradient/Adam geometry. The common first two Q rows couple orientations; different widths scale them differently. This is declared matching, not an assertion of identical starting outputs.

## 3. A useful rank obstruction and an equally useful counterexample

Fix the body feature domain to a small cube containing `[-3ε,ε]^3`. The desired four scores are `(h1,h2,h3,0)`. Consider any affine2D code `Lh+d`; because L has rank≤2 there is a nonzero kernel vector v. Scale/sign v so `max_j |v_j|=1` and at least one component is+1. Let `h0=(-ε,-ε,-ε)` and `h1=h0+2εv`. Both lie in the cube and their2D codes are identical. At h0, the fourth score0 is uniquely largest; at h1 some coordinate equals+ε, so the fourth class cannot win. No affine router operating only on that2D code can reproduce these decisions throughout the cube. A3D identity code can. The same witness fits K16 by assigning the other twelve logits a sufficiently negative constant.

A concrete fixture uses `L=[[1,0,1],[0,1,1]]`, `v=(-1,-1,1)`: `h0=(-ε,-ε,-ε)` and `h1=(-3ε,-3ε,ε)` both map to `(-2ε,-2ε)` but require different classes. This proves a fixed-feature distinction only. Changing the nonlinear body could encode the four labels differently in2D.

In particular, sixteen finite clusters do not require sixteen coordinate dimensions. Place their representative codes at distinct `u_c=(cos(2πc/16),sin(2πc/16))` and use `A_c=2u_c`, `a_c=−1`. At `q=u_c`, score c is1 and every other score is strictly below1. All row norms are2≤8 and biases−1 are legal. The global mean is0 and vector-RMS is1. Thus2D can represent all16 hard identities with these affine gates. The construction says nothing about preserving within-cluster source neighbors or out-of-sample stability.

## 4. Trainable and routing-only serving counts

The body stores `768·512+512+512·512+512=656,384` scalars. Encoder storage is `656,384+513m`; router storage is `K(m+1)`. Its dense forward products cost `2(768·512+512²+512m)` FLOPs; activations, biases, gathers and dispatch are additional.

For K16, the32D routing-only export stores the body plus G15×512 and β15: `656,384+7,680+15=664,079`. The2D export is cheaper as the factorization `W'=W/s` (2×512), D15×2 and β15, with no separately stored output bias: `656,384+1,024+30+15=657,453`. Their dense product FLOPs are respectively1,326,080 and1,312,828. Training still uses the original parameters and Adam state. Optimizing folded G instead would alter the factorization, constraints and optimization and is not this control.

For K64, both widths are cheaper in factored form: `656,384+512m+63m+63`. This gives674,847 and657,597 scalar values for m32/2, with dense products1,347,520 and1,313,020 FLOPs. Choosing the cheaper exact representation is an implementation step, not a new arm. No unproved globally minimal state claim is made.

R1's2D root contributes an estimated3,545,346 scalars and roughly7.08MFLOPs, plus its actual preprocessing and activation cost. With K16 compiled routers, root+new weights are4,209,425/4,202,799 scalars for m32/2, or16,837,700/16,811,196 FP32 bytes. The original trained totals with root are4,218,674/4,202,804. Canonical numerical export must qualify against the actual model; a real-arithmetic fold alone is insufficient at an argmax boundary. The original z projection must remain available for hidden-distance panels and any decoder that consumes z. Such a full-system path is priced separately and cannot claim routing-only storage while retaining an undeclared z dependency.

## 5. Estimands induced by the sampler

For the code, `P(i,j)=1/N+ · w_ij/d_i`. The objective is its expectation of the16-negative sampled logarithm, plus the declared anchor-batch regularizer. This is not `w_ij/W`, the full-softmax neighborhood likelihood, an unbiased estimator of that likelihood, or a source mutual-information guarantee. Negatives are conditional on i's exact allowed complement; empty complements contribute zero without altering i's probability mass.

For router graph loss f_ij, importance weighting gives

`Σ_i Σ_j (1/N+)(w_ij/d_i)(N+ d_i/W) f_ij = Σ_ij (w_ij/W) f_ij`.

The separate uniform-record calibration batch avoids substituting degree-weighted balance. However, for B independent draws, `E[(mean_B p_c−1/K)²]=(E p_c−1/K)²+Var(p_c)/B`. The retained R1 same-batch balance estimator therefore adds `K²/B Σ_c Var(p_c)` to the population squared penalty. R4 matches this actual objective in both widths. At K64 the coefficient and this estimator contribution change with K; the optional card is the specified resolution package, not an isolated count-of-charts effect. R3's independent-batch estimator is a different producer and is not silently substituted.

The full paired code roster has `2N` positives,`32N` negatives and at most`36N` encoder endpoints, N=83,886,080. Dense forward work is `18N·[Fcode(2)+Fcode(32)]=4.01081225969664 PFLOPs`. Without endpoint reuse source gathering is `36N·768·4=9.27712935936TB`. Two routers have`2N` positives and`2N` uniform calibration draws, totaling`6N` feature endpoints; feature bytes are `3N·(2+32)·4=34,225,520,640`. K16 affine products total273,804,165,120FLOPs; K64 multiplies that by4. Backward, optimizer, real sampling, all preprocessing and complete scoring are excluded from these bounds and must be admitted separately.

## 6. Coverage, time and negative conclusions

For each query, let T(q) be fractional canonical-source-top15 truth and S_m(q) its hard router eligibility. Let C_m be truth mass in S_m and R_m(B) the truth recovered by the first B displayed-root neighbors within S_m. Then `R_m(B)≤C_m` and

`1−R_m(B) = (1−C_m) + (C_m−R_m(B))`.

The same root can yield different R_m solely because S_m changes. Same-C requires identical Q/R/truth/**eligibility**, not merely identical model weights or reference counts. Conditional R/C is undefined at C=0; a zero score is not a seamless fallback. The primary `G=(mean C32−mean C2)/(1−mean C2)` measures a fraction of lost source mass recovered, distinct from absolute percentage points. A confidence interval around G must be formed from paired family resamples/registered joint procedure, not by dividing independently selected confidence endpoints. The denominator qualification and payload bands are fixed before quality.

The equal-time rule selects an available checkpoint, not the best-quality one. Let t2=30,t32=50 and cumulative full router times u2=20,u32=40 in arbitrary units. Then T=70. learned2 holds its full state reached at50; learned32 contributes the last grid state reached within20 router units, not its full state reached at90. Adding a common preparation cost a to both t values shifts T by a and leaves selected router progress unchanged. Arm-specific code/preparation differences do not cancel. This is a pipeline-availability comparison with all attributed producers included; full-program evaluation/index costs are still separately accounted. Missing serialized state is not permission to synthesize a new checkpoint.

A non-winning32-vs-PCA result leaves the within-learned-family width contrast logically open. An upper bound below the declared worthwhile target excludes that target at the registered horizon, conditional on valid exposure and fit; an interval spanning the target is unresolved. A small family uncertainty interval is not evidence against seed/support variation. Two paired initializations sample at most one additional initialization realization. A fresh pair could reveal sensitivity but cannot estimate broad robustness or isolate source-support variance. No second pair is funded by the optional K64 card.
