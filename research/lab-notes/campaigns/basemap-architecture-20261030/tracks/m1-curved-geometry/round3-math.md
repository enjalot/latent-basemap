# M1 round 3 mathematics: exact coordinates, flat pullback, limited guarantees

This note derives the proposed mechanism, its ordinary-coordinate equivalence and constructive limitations. All statements about smooth maps are real-arithmetic statements. [The proposal](round3-proposal.md) separately specifies represented weights, arithmetic and admission checks. The [primary-source ledger](round3-sources.md) distinguishes borrowed results from our specialization. There is no assumption that source neighborhoods are trees, manifolds, hierarchical or low dimensional.

## 1. A bounded deformation of all 32-dimensional coordinate space

Let d=32, h=128, k=.25, and define two residual blocks

\[
F_l(x)=x+r_l(x),\quad r_l(x)=k\widehat V_l\tanh(\widehat W_lx+b_l),\qquad
\phi=F_2\circ F_1.
\]

Here W is 128×32, V is 32×128, and b is 128; there is no output bias. The two blocks have 2(4096+4096+128)=16,640 learned scalars. Every tanh is elementwise. We use a conservative, explicit normalization rather than a fixed number of power iterations.

For a rectangular matrix M form its smaller Gram matrix H: MᵀM for tall M, MMᵀ for wide M. Let

\[
g(M)=\max_i\sum_j|H_{ij}|,\quad
\rho(M)=a\sqrt{\max(1,g(M))},\quad
\widehat M=M/\rho(M),\quad a=1+2^{-12}.
\]

Because H is symmetric, \(\|H\|_2\le\sqrt{\|H\|_1\|H\|_\infty}=g(M)\); hence \(\|\widehat M\|_2\le1/a<1\). This upper bound may be loose. It is an optimization constraint, not a spectral-norm estimate. The cap at one avoids division by zero and a singular square-root derivative. Use zero derivative for abs at zero and the first index for a max tie; the map is differentiable almost everywhere in parameters. Fixed learned parameters still give a smooth function of x.

Thus \(\|Jr_l\|_2\le k/a^2<.25\). We report the simpler conservative constants .25, .75 and 1.25 throughout. For any x,z, the triangle and reverse-triangle inequalities give

\[
.75\|x-z\|\le\|F_l(x)-F_l(z)\|\le1.25\|x-z\|.
\]

The two-block map therefore satisfies

\[
m\|x-z\|\le\|\phi(x)-\phi(z)\|\le M\|x-z\|,
\quad m=9/16=.5625,\quad M=25/16=1.5625.
\]

The residual-block invertibility construction follows [Behrmann et al., ICML2019](https://proceedings.mlr.press/v97/behrmann19a.html); the Gram bound and these dimensions/constants are our design. For each target y, x↦y−r_l(x) is a contraction on complete R32, giving a unique inverse everywhere. Smoothness and the nonsingular Jacobian make each block a global diffeomorphism. Starting x₀=y, n fixed-point iterations obey

\[
\|x_n-F_l^{-1}(y)\|\le {(.25)^n\over .75}\|x_1-x_0\|.
\]

Inverting two blocks accumulates the second inverse's error through the first inverse's at-most 4/3 Lipschitz factor. This inverse is a qualification/theory operation. Serving and training never call it.

The deformation is bounded: \(\|r_l(x)\|\le k\sqrt{128}\), so \(\|\phi(x)-x\|\le2k\sqrt{128}\approx5.656854\). **Coordinates themselves are not globally bounded.** A global bijection R32→R32 cannot have bounded image. This is a bounded deformation with bounded Jacobian conditioning, in the existing producer's fixed code units.

## 2. Exact integrability gives an exact simplification

Define the coframe A(x)=Jφ(x), which need not be symmetric, and the SPD metric

\[
G(x)=J\phi(x)^\top J\phi(x).
\]

It follows that

\[
{81\over256}I\preceq G(x)\preceq{625\over256}I,
\qquad\operatorname{cond}_2G\le{625\over81}\approx7.71605.
\]

For any differentiable path γ from p to u,

\[
\int_0^1A(\gamma(t))\dot\gamma(t)dt=\phi(u)-\phi(p),
\quad
L_G(\gamma)=\int_0^1\|J\phi(\gamma)\dot\gamma\|dt=L_{\rm E}(\phi\circ\gamma).
\]

The vector integral is an endpoint difference, independent of path. Compute it as the endpoint difference: replacing it with fixed quadrature would needlessly reintroduce the round-two failure. Path **length** still depends on path; only the shortest length reduces as follows.

Since φ is onto R32, the Euclidean straight segment between φ(p) and φ(u) has a valid lift. Consequently

\[
d_G(p,u)=\|\phi(u)-\phi(p)\|,\qquad
\gamma_*(t)=\phi^{-1}((1-t)\phi(p)+t\phi(u)).
\]

This is an ambient R32 distance. If paths are required to remain in the actual producer image, an observed support, or an inferred data manifold, the segment lift can leave that subset. The chord equality then need not be its constrained intrinsic distance. The proposal does not infer or impose such a subset.

The map is a global isometry from (R32,G) to Euclidean R32. Its intrinsic Riemann curvature is identically zero, even where G varies. It cannot represent an arbitrary curved SPD field. Unlike a non-square decoder pullback, there is no higher-dimensional bent surface here. [Arvanitidis et al., ICLR2018](https://arxiv.org/pdf/1710.11379) motivates Jacobian-induced metrics; its generative surface and uncertainty construction are not the present square, pair-supervised map.

An original-coordinate tangent logarithm is

\[
\operatorname{Log}_p(u)=J\phi(p)^{-1}(\phi(u)-\phi(p)).
\]

The columns of Eₚ=Jφ(p)⁻¹ form a G(p)-orthonormal frame, since EₚᵀG(p)Eₚ=I. In that frame, the logarithm's coordinates are exactly ψₚ(u)=φ(u)−φ(p). The selected decoder therefore uses exact intrinsic-log coordinates in this particular frame, without materializing J, G or an inverse. Calling the same 32 numbers ordinary centered Euclidean coordinates is equally correct.

This is the strongest control: replace every geometry call with ordinary Euclidean subtraction/routing on φ and **the program is algebraically identical**. It must match outputs and gradients. It is not a second fit or a chance to discover geometric superiority. The independent learned comparator changes the weight constraint, not the word used for the same computation.

A global transformation φ↦Qφ+c with orthogonal Q preserves G and distances. The chart's first weight matrix can absorb Qᵀ. An arbitrary position-dependent Q(x) generally does not integrate to another coordinate map; it is not a free gauge transformation of this architecture. For any two centers p,q, ψ_q(u)=ψ_p(u)+φ(p)−φ(q); the hidden charts differ only by translations. Final token-conditioned nonlinear 3D decoders need not differ by translations or agree on hypothetical overlaps.

## 3. Gradients and what conditioning does not control

For a pair u,v set Δ=φ(u)−φ(v), s=ΔᵀΔ. Direct training uses

\[
\partial_\theta s=2\Delta^\top(\partial_\theta\phi(u)-\partial_\theta\phi(v)).
\]

No Jacobian tensor, Christoffel symbols, geodesic solver, log-determinant estimator or second input derivatives enter the loss. This is ordinary supervised coordinate learning. Given q=1/(1+exp(t)), t=log(1.9328)+.7905log(s+10⁻⁸), the stable hard-label loss is softplus((2y−1)t), with

\[
\partial_s\ell=.7905(y-q)/(s+10^{-8}).
\]

The differentiable batch penalty .001(M_s−M₀)² adds .002(M_s−M₀)/B to each score derivative. M₀ is the detached mean squared distance of the same unchanged producer-code pairs. This fixes units and limits a scale-only explanation; neither a lower loss nor that moment establishes a ranking gain.

For an upstream gradient g, \(m\|g\|\le\|J\phi^\top g\|\le M\|g\|\). This bounds propagation through φ with respect to its **input**. It does not bound parameter gradients away from zero. Tanh saturation, normalization, cancellation across endpoints and final projection can all make parameter gradients small. With V=0 initialization, W and b have zero task gradient initially; V can receive nonzero gradient. AdamW decay can still change a nonzero W. The paper on [Residual Flows](https://papers.neurips.cc/paper/9183-residual-flows-for-invertible-generative-modeling.pdf) studies additional second-derivative saturation for likelihood objectives; our first-order pair objective does not inherit that log-determinant training problem.

The free residual comparator has identical dimensions, activation and residual multiplier, but removes normalization. It is at least as permissive a function family; it may become ill conditioned or noninjective. Any candidate gain supports this particular bounded parameterization/optimization prior. It does not isolate invertibility from regularization strength or prove that all invertible networks help. No family is penalized for being flat: both learn ordinary coordinates.

## 4. Constructive failures inside the declared family

**Correct input neighbors can reverse.** In the first block activate only two hidden units: W selects coordinates 1,2; V returns them with signs +1,−1; b=0. The second block is identity. Under the prescribed normalization,

\[
\phi_1(x)=x_1+{.25\over a}\tanh(x_1/a),\quad
\phi_2(x)=x_2-{.25\over a}\tanh(x_2/a),
\]

with all other coordinates unchanged. Relative to zero, a=(.9,0,…) is closer than b=(0,1.1,…), yet transformed distances are 1.0790040205 and .8999482009: the ordering reverses. Adding fourteen sufficiently near distinct points makes this a source-top 15 cutoff error. Invertibility preserves distinctions, not neighbor ordering.

The global bounds preserve a particular order only under a sufficient gap: M d_near < m d_far, or d_far/d_near >25/9. Much smaller actual local distortion can help in practice, but tight source margins need measurement. Moreover these are bounds relative to the producer's u metric, which may already disagree with source truth.

**The last projection can lose all preserved information.** Take φ=I and H selecting coordinates 1–3. Points0 and e₄ have different hidden coordinates but identical 3D output. For a general smooth 3D head, J_HJ_φ has rank at most 3, so its 32D pullback is only semidefinite. It cannot equal positive-definite G on a full 32D open domain. A finite sample or lower-dimensional population may nevertheless be displayed well; no population dimension is assumed. If the earlier 768→32 producer already identifies two source records, every downstream deterministic map identifies them too.

**A norm estimate can break the premise.** Power iteration for diag(2,1), initialized at e₂, returns 1 forever although the spectral norm is 2. The proposed Gram row-sum bound avoids this estimator failure at a cost of extra constraint and training arithmetic. Its exact cost and a numerical bound still need verification.

**Floating-point invertibility is a different property.** FP32 represents 1 and 1+2⁻²⁵ identically. Even identity φ cannot recover that distinction after rounding. Bounds on the real represented-weight function do not certify an injective floating-point program. [Behrmann et al., AISTATS2021](https://proceedings.mlr.press/v130/behrmann21a.html) documents numerical failures in theoretically invertible networks. Here final FP32 head/frame emission, route ties and producer rounding receive separate audits; no unseen-data inversion guarantee is inferred.

## 5. Cost and bounded reference evidence

Two dense residual blocks cost 32,768 multiply/add FLOPs plus 256 tanhs and small vector work per point. Four32×32 Gram matrices cost about 1,048,576 FLOPs per optimizer update, excluding normalization/backward reductions. They are computed once per update and cached for all pair endpoints. Release weights are frozen, so normalization is folded into four stored matrices: no Gram computation at inference. Computing G explicitly would require 32 Jacobian directions; this is confined to a small diagnostic panel, never routing.

The [standard-library fixture](round3_checks.py) and [receipt](round3-checks-results.json) use one CPU worker, no package imports beyond the standard library, a 512MiB address-space cap and a 10 CPU-second process cap. Measured process CPU is about .076s. It checks a full 32→128→32 two-block forward/inverse, the exact-family reversal, a 2D pullback/log-frame equality, a lifted-segment identity,16 selected normalized parameter-gradient cases and FP32 scalar packing. Full-shape 20-iteration inverse error is about 1.00×10⁻¹⁶; maximum selected normalized AD/finite-difference gradient error is below 7.91×10⁻¹².

It also audits all four full-shaped effective weight matrices using intervals expanded by `nextafter` after every binary64 multiply/add, assuming finite IEEE round-to-nearest arithmetic. Taking each dot interval's maximum absolute endpoint and summing upward bounds the exact-real Gram row sums for those represented weights. The four certified upper bounds are approximately .999511898, .374470041, .999511898 and .347265061, all below one. This validates the certificate algorithm on these concrete matrices, not on future fitted weights. These remain finite fixtures, not a proof over native tensor kernels, all parameter directions, all finite inputs or useful trained basemaps.
