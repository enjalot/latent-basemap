# M3 round 3 math — conservative attachment diffusion and its limits

This is our derivation for the exact finite operator in [the proposal](round3-proposal.md), not a theorem imported from a graph-learning benchmark. Unless a numerical detail is stated explicitly, equations concern real arithmetic. The prospective deployed computation remains six FP32 steps with a pinned implementation. The [scalar fixture](round3_cpu_check.py) checks selected identities; it does not validate a trained model, source population or production backward.

## 1. Conditional convex energy on a fixed source memory

Let m=64 and let B have one row e=(i,j), i<j, equal to e_i−e_j. The fixed source kernel A is symmetric, zero-diagonal, nonnegative and has maximum weighted degree at most one. A release contains source anchors U and a frozen A; for each point it computes p∈int Δ^(m−1), a∈(−1,1)^m and

`g_ij = A_ij f(a_i a_j),  f(t)=.1+.9 sigmoid(2t)`.

Thus 0≤g_ij≤A_ij and max_i Σ_j g_ij≤1. For one input, p and g remain fixed throughout the six state updates. They still receive gradients through the complete forward. Recomputing a from the evolving z would define a different energy and invalidate the proof below.

With δ=1/64, define

`ρδ(s)=δ²(sqrt(1+(s/δ)²)−1)`,

`ψδ(s)=ρδ'(s)=s/sqrt(1+(s/δ)²)`,

`ψδ'(s)=(1+(s/δ)²)^(−3/2) ∈ (0,1]`.

For fixed p,g,

`E(z;p,g) = 1/2 ||z−p||² + Σ_e g_e ρδ((Bz)_e)`.

This is a fidelity term plus a convex robust graph penalty. It is not unconstrained Perona–Malik diffusion: monotonicity of ψ is essential. The gradient and Hessian are

`∇E = z−p+Bᵀ diag(g) ψδ(Bz)`,

`H_E = I+Bᵀ diag(g ψδ'(Bz)) B`.

For any v,

`0≤Σ_(i<j) g_ij ψδ'(z_i−z_j)(v_i−v_j)²`

`≤2 Σ_i (Σ_j g_ij) v_i²≤2||v||²`.

Therefore **I≼H_E≼3I**, globally. The energy has a unique minimizer z*. Gradient descent with η=1/3 gives exactly the proposed simultaneous update T(z)=z−∇E/3. Its state derivative has eigenvalues in [0,2/3], so

`||T(z)−T(z')||₂≤(2/3)||z−z'||₂`.

The descent lemma also gives

`E(z_next)≤E(z)−||∇E(z)||²/6`.

Consequently ||z⁶−z*||₂≤(2/3)^6||p−z*||₂. This is a worst-case contraction factor≈.08779, not a declaration that six steps are converged. An a posteriori bound is

`||z⁶−z*||₂≤2||z⁶−z⁵||₂`.

No equilibrium solve or implicit differentiation is part of this proposal. Energy values in the experiment are descriptive, not evidence of source-fidelity improvement.

## 2. Simplex invariance, range and bounded redistribution

Write c_ij(z)=g_ij/sqrt(1+((z_i−z_j)/δ)²). Then

`z_i_next = (2/3−Σ_j c_ij/3) z_i + p_i/3 + Σ_j c_ij z_j/3`.

All coefficients are nonnegative, the self coefficient is at least1/3, and they sum to one. Starting from z⁰=p, every later component lies between min p and max p. Pairwise fluxes cancel exactly in real arithmetic, so Σ_i z_i_next=(2Σ_i z_i+Σ_i p_i)/3=1. Thus every finite state lies in the simplex. Floating-point accumulation can violate exact mass by roundoff; the exported forward does not silently renormalize z, because that would change its finite derivative and range proof. Qualification measures these errors.

The Jacobian with respect to z has nonnegative entries and every row sums to2/3, giving an infinity-norm state contraction too. Since |ψδ(s)|≤δ,

`||T(p;p,g)−p||∞≤δ/3`.

Iterating the contraction from p gives the sharper finite displacement bound

`||z^T−p||∞≤δ(1−(2/3)^T)`.

At T=6 this is≤.0142533. If the gap between p's second and third largest entries exceeds twice that number, O cannot change its top-two membership. The same statement with the first/second gap fixes its default view. The prior is deliberately limited: it can revise ambiguous attachment boundaries but cannot arbitrarily rewrite a confident initial choice. Attention lacks this restriction.

These bounds are independent of m because max weighted degree is controlled. They concern one query's internal distribution, not source-reference distances, class semantics or final y. The arbitrary common decoder can reverse source-neighbor order even if these properties all hold.

## 3. Input sensitivity is different from state convergence

For a,a'∈[−1,1]^m, f'≤.45 and

`|g_ij(a)−g_ij(a')|≤.45 A_ij(|a_i−a_i'|+|a_j−a_j'|)`.

Hence the maximum row sum of absolute gate changes is≤.9||a−a'||∞. Compare two forwards on the same fixed A. Using state contraction, the direct p forcing and bounded flux, with d_t=||z^t−z'^t||∞,

`d_(t+1)≤(2/3)d_t + ||p−p'||∞/3 + .3δ||a−a'||∞`,

`d_0=||p−p'||∞`.

Therefore

`d_T≤||p−p'||∞+.9δ(1−(2/3)^T)||a−a'||∞`.         (1)

This is a useful conditional bound even if the neural trunk has a large Jacobian. It does not discard the gate-input derivative. For fixed learned K_i=tanh(U_i W_key), ||K_i||₂≤4 and a_i=tanh(K_i·q/4), so ||a−a'||∞≤||q−q'||₂. For ideal source vectors bounded by M=max_i||U_i||₂, the initial attachment p_i=softmax_i(τUx), τ=32, has

`||∇_x p_i||₂ = τ p_i ||U_i−Σ_j p_j U_j||₂`

`≤2τM p_i(1−p_i)≤τM/2`.

Thus ||p(x)−p(x')||∞≤16M||x−x'||₂. Combining this with (1) gives a routing certificate in terms of canonical input and query-feature perturbation. If z's top-two gap γ exceeds twice the right side of (1), membership cannot change. Likewise use the first/second gap for default-view stability.

The actual neural boundary includes a FP16 roundtrip. We do not assert a continuous global Lipschitz constant through its quantization jumps; the valid discrete-input statement uses the observed Δq or a separately qualified bound on that map. Even in real arithmetic the trunk's norm products can make an end-to-end bound too loose to be useful.

For a fixed p,a and two different relationship matrices A,A', the same argument yields

`||z^T_A−z^T_A'||∞≤δ(1−(2/3)^T) max_i Σ_j |A_ij−A'_ij|`.

This is an intervention bound with **unchanged learned parameters**, not a bound on independently trained O_true versus O_perm. It explains why a nearly permutation-invariant source kernel makes the alignment contrast weak.

## 4. Exact finite reverse pass

Let v be the adjoint of z^(t+1), and d_e=z_i^t−z_j^t. One reverse step contributes

`bar_p += v/3`,

`bar_z^t = (2/3)v − (1/3)Bᵀ diag(g ψδ'(d)) Bv`,

`bar_g_e += −(1/3)(v_i−v_j) ψδ(d_e)`.

After all six reverse steps, add the remaining adjoint of z⁰ to bar_p because z⁰=p. Then differentiate p's softmax, g's bounded gate, a's tanh/key-query dot products, K/V's shared source projections and the trunk. Cached K/V are not detached constants during training. The sums over all unique endpoints, restored pair multiplicities and all consumers must reach W_key/W_value. Frozen U/A have no parameter gradients.

Saving seven states plus gates costs4(7×64+2,016)=9,856 bytes per endpoint. Edge differences/radial factors can be recomputed in reverse rather than stored for every step. Exact finite backward is not an equilibrium backward: replacing the recurrence by a converged solve changes both the forward function and its gradient.

The tiny eight-slot scalar fixture compares these p/g VJPs with central finite differences. Maximum errors are about6×10^−11. This supports the equations in FP64 Python scalar arithmetic; it does not certify a custom FP32 CUDA backward, chunking, checkpointing or a full network input gradient.

## 5. Which computation folds, and which does not?

If g is constant and ψδ(s) is replaced by s, write L_g=Bᵀ diag(g) B and M=I−(I+L_g)/3. The fixed-T map is

`z^T = [M^T+(1/3)Σ_(r=0)^(T−1)M^r]p = C_T p`.

With constant source values V, the readout zᵀV equals pᵀC_TᵀV. It can be folded into a static value table. The same is true of a constant linear resolvent. A static affine operator layer therefore would not demonstrate necessary inference computation.

The chosen finite robust flux does not have that affine dependence even with fixed gates; input-conditioned gates add another source of nonlinearity. A legal64-anchor witness uses U_i=e_i in R^768. Every off-diagonal source distance is2, so A is uniform after degree normalization (the conservative export margin only scales it slightly). Let W_key=0, making g=.55A. Consider p(t) with p_0=1/64+t, p_1=1/64−t and all other entries1/64. These are legal softmax attachments: set the first64 query coordinates to centered log p_i/32, and use an orthogonal coordinate to complete unit norm for the small t used here. Let V_0=1 and V_i=0 otherwise, attainable by a source-value projection. The scalar output z_0(t) does not satisfy affine midpoint equality between t=0,.003,.006; the attached64-slot check reports the nonzero gap. Thus a fixed linear value remix cannot reproduce this function of p.

The claim is deliberately narrow. A nonlinear MLP can approximate this map on a compact domain. The full trained decoder can ignore r, and V can annihilate the nonlinear component. A nonlinear feature tabulation or distillation changes the producer/consumer budget and is the distinct P3 round-three question. We claim a genuine conditional finite computation, not a lower bound against all static neural networks or proof that six sequential steps are necessary for useful quality.

## 6. Gauge, relationship alignment and information matching

For a permutation matrix P, simultaneously transform U→PU, A→PAPᵀ, p→Pp, K/V→PK/PV and the associated IDs. The scalar gates and every update transform equivariantly, z→Pz. The weighted readout satisfies (Pz)ᵀ(PV)=zᵀV, so y is invariant and window names are merely relabeled. There is no meaningful relation ablation in this joint permutation.

The registered control instead changes only A→PAPᵀ. This preserves eigenvalues, edge weights and the degree multiset but associates them with different anchors. The tiny four-slot example p=(.5,.251,.249,0), δ=1/64, edge conductance.55 on pairs(0,1)/(2,3), produces z approximately(.492178,.258822,.241178,.007822). Permuting only relationships to pairs(0,2)/(1,3) yields(.492177,.243177,.256823,.007823), reversing the second eligible slot. This sparse four-slot example tests the algebra of the intervention; it is **not** claimed to equal the registered dense64-anchor producer. The actual64-slot source-boundary witness below does use the proposed kernel family.

Both trained arms already store U and receive p,q,K,V,g. Their source information does not differ, though their computation and regularization do. A2 can suppress its graph bias or learn other relations; O can suppress a relation only within its prescribed gate range. That flexibility is part of the strong control. A positive factorial interaction attributes a benefit to this aligned-operator package at the registered fit/exposure, not to semantic truth of the graph, a unique computation class, or the average effect across arbitrary permutations.

No eigenvectors are computed, so there is no sign/eigenbasis instability to repair. Fixed source IDs and the joint permutation law replace that gauge question. Equal graph spectra do not imply equal relation alignment. The anchors are a finite sampling prior, not Nyström extension of a corpus eigenfunction or a continuum approximation.

## 7. Constructive failure: arbitrarily close neighbors can be ineligible

Use U_0=e_0,U_1=e_1,U_2=e_2. For i=3,…,63 set `U_i=sqrt(.99)e_3+sqrt(.01)e_(i+1)`, embedded in R^768. These are64 distinct unit anchors. Their median pair distance squared is.02: the61-anchor cluster supplies1,830 of2,016 pairs. Within-cluster weights are exp(−1); every edge involving the first three anchors has weight2^−24 because of the registered kernel floor. After maximum-degree normalization and the conservative export margin, the matrix is strongly nonuniform but symmetric under permutations of slots0,1,2. The fixed permutation contrast in the fixture exceeds the proposal's κ_A≥.05 preparation threshold. A candidate panel containing these64 distinct vectors plus repeated vectors under distinct IDs can produce this memory by the registered farthest-first rule; slot relabeling does not affect the construction.

Choose W_key=0, giving g=.55A. Let `b=(e_0+e_1+e_2)/sqrt(3)`. For ε>0, normalize

`x_q ∝ b + ε(2e_0+e_1)`,

`x_r ∝ b + ε(2e_1+e_2)`.

As ε→0 these are arbitrarily close unit source vectors. Attachments on slots0,1,2 are near1/3 while all other attachments are near3×10^−9. The first-three relationships to every other slot are identical. Their strict source order is preserved by the finite robust update: subtracting the updates for i,j in this exchangeable block gives

`z_i_next−z_j_next = [2/3−(2g_ij μ_ij+Σ_(k≠i,j)g_ik μ_k)/3](z_i−z_j)+(p_i−p_j)/3`,

where divided differences μ∈[0,1]. The bracket is at least `(1−g_ij)/3>0`, using max degree≤1. The first-three-to-cluster weights are tiny, so these three slots also remain above the others; the general redistribution bound alone separates their≈1/3 values from the near-zero remainder. Therefore q's top two are{0,1} with default0, while r's top two are{1,2}. Reference r is ineligible in q's selected view0.

The fixture uses ε=10^−5, checks the nonuniform source kernel and preparation threshold, and obtains source distance about2.44945×10^−5 with exactly those memberships. It computes the source-kernel algebra in FP64; production FP32 export is still unqualified, and the separated inequalities survive sufficiently small rounding. Construct15 distinct nearby r-type references and farther distractors; all15 true source neighbors are outside q's selected view, so C15=0 and unconditional R15=0 regardless of the full-input trunk's coordinates. Let ε shrink to make source distances arbitrarily small in real arithmetic. A fixed positive top-two overlap budget therefore supplies no universal positive eligibility guarantee, even for a nonuniform admitted-strength source kernel. Energy descent, mass preservation and deterministic insertion coexist with this failure.

An even simpler information limit takes source queries in the orthogonal complement of span(U). Then all attachments are uniform. For O, all state differences are zero, so z remains uniform for any query-dependent gates. With ID tie breaking, every such query chooses the same two views. The source-memory path supplies no distinction; query-selected payload can approach the entire reference population. The direct full-input trunk can still distinguish those queries, which is why no universal64-dimensional bottleneck is claimed for y. Attention may distinguish them through q and its learned tokens; the comparison correctly allows it that opportunity.

## 8. Three separate population questions

1. **Reference-density growth with frozen release:** U,A,weights,p/g/z/y and memberships of existing records do not change. Actual view payload, source-neighbor competition and recovery can change. A density-profile result would require new scored populations and costs; it is not included here.
2. **Attachment/source-distribution shift:** unseen queries can lie far from the64 anchors or along their null directions. Same fixed operator, different attachment quality. Farthest-first on8,192 training rows offers no uniform guarantee on the full source population.
3. **Operator-population change:** rebuilding U/A from a different support changes the function and defines a new release. Even with identical learned weights, old points may move or change membership. This is not an invisible insertion operation and no cross-release gauge/Procrustes repair is asserted.

The operator avoids the corpus-graph query attachment dependency that weakened the round-one spectral proposal, but it retains a precisely bounded source-memory dependency. Neither stability nor small resident memory solves semantic shift, information loss in upstream embeddings, or large-population rendering resolution.
