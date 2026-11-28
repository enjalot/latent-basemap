# Independent review of the capacity theory note

Reviewer: `review_m2_flow`. Frozen 2026-10-30 04:25 UTC. Reviewed [capacity-theory.md](../capacity-theory.md), SHA-256 `9f883834e5773270f20a93da7a6e566b1cf0800f5284bb325b0d2478c2caa22c`, plus its linked shared mathematical and density notes. Primary theorem statements were independently read on the linked author/publisher sites. No numerical experiment, corpus/model access or GPU work was needed. The M2 first-round review and closure are unchanged.

**Disposition: no major mathematical or architectural defect.** The two capacity formulas and the gradient formula are correct under their stated models. The source summaries do not promise SGD success, a useful 2D/3D target, or corpus-wide neighborhood universality. C1 is a small quantifier correction; C2 is a source-scope clarification. C3–C5 record checked conclusions and optional explanatory additions, not new execution gates.

**C1 — Minor: preserve the conditional density claim (line 57).** “Growing the reference population creates an additional rank-resolution demand even for an exactly known function” is broader than the linked density note, which says increasing population *can* increase competition under its projection/distribution assumptions. As a counterexample, let source vectors be `(u,v,0,...,0)` and the displayed map be `(u,v)`. Source and displayed Euclidean distances coincide for every finite reference population. More references change the neighbor identities and distance gaps, but introduce no neighborhood distortion or additional representational capacity requirement for this exact map. This does not refute the density note's `m>d` construction; it identifies the missing qualification when importing it here.

Concrete replacement: “Growing the reference population can increase map competition and tighten the approximation accuracy needed to preserve ranks, under the conditions described in [density-and-capacity.md](../density-and-capacity.md). An exactly known map can also lose recovery through projection-induced competition.” This leaves the two experimental axes motivated without turning a failure construction into a universal population law.

**C2 — Minor: make the first theorem's norm and smoothness class explicit (line 9).** [Yarotsky, §3.2 and Theorem 1](https://arxiv.org/html/1610.01145v3) uses the unit ball of `W^{s,infinity}([0,1]^d)` for positive integer `s`, approximated in `L^infinity`. It bounds both weights and computation units by `c(d,s) epsilon^(-d/s)(1+log(1/epsilon))`, and depth by `c(d,s)(1+log(1/epsilon))`. For each accuracy there is an architecture serving the whole class, with function-dependent weights. The note's asymptotic rate is correct. “A unit Sobolev ball” leaves the integrability index and error norm unspecified and could be read as covering other Sobolev settings. Replace its first two sentences with: “For positive integer smoothness order s, Yarotsky's Theorem 1 constructs ReLU networks that approximate the unit ball of `W^{s,infinity}([0,1]^d)` in uniform norm, with `O(epsilon^(-d/s) log(1/epsilon))` weights and computation units and logarithmic depth as epsilon tends to zero.” Keep the existing qualifications about constants and SGD.

**C3 — Verified: local cancellation and allocation (lines 19–37).** For a baseline diameter `R`, the assumed homogeneous model gives

```text
a (R K^(-1/m))^s (P/K)^(-s/m)
  = a R^s K^(-s/m) P^(-s/m) K^(s/m)
  = a R^s P^(-s/m).
```

The note normalizes `R=1`. This is a valid conditional cancellation, not a derivation of the assumed error law from Yarotsky. It requires the same local regularity coefficient, dimension and exponent, the stated regular partition scaling, and a budget available to the local approximators. For equal local errors it also gives the same global maximum error or probability-weighted mean error. An unnormalized sum over charts would instead multiply the result by `K`. Optional clarification: identify the intended aggregate as a maximum or normalized weighted mean; no equation needs changing. Router and per-chart overhead would reduce the usable local budget and do not create a benefit omitted by this cancellation.

For the allocation result, put `b_j=w_j a_j>0`, `alpha>0` and `P>0`. On positive continuous allocations the objective is `F=sum_j b_j p_j^(-alpha)`, with

```text
dF/dp_j = -alpha b_j p_j^(-alpha-1),
d²F/dp_j² = alpha(alpha+1)b_j p_j^(-alpha-2) > 0.
```

The constraint multiplier gives `p_j=(alpha b_j/lambda)^(1/(alpha+1))`. Writing `S=sum_j b_j^(1/(alpha+1))` and enforcing the budget yields `p_j=P b_j^(1/(alpha+1))/S`. Substitution gives `F_min=P^(-alpha) S^(alpha+1)`, exactly as written. Divergence at zero and strict convexity make this the unique optimum under these assumptions. The note correctly excludes unequal exponents, integer experts, shared parameters and routing error from this calculation. Rare-region protection is a possible additional objective or constraint, not a consequence of average-error minimization. No substantive correction is required.

**C4 — Verified: the Jacobian expression describes coupling; its direction determines conflict (lines 43–51).** For `g_a=grad_(f_a) L_a`, ordinary gradient descent gives `delta theta=-eta J_a^T g_a`. Differentiability at the current parameters then gives

```text
delta f_b = -eta J_b J_a^T g_a + o(eta).
delta L_b = -eta g_b^T J_b J_a^T g_a + o(eta).
```

The first line is the note's expression. The second distinguishes useful from harmful sharing: the update harms `L_b` to first order when `g_b^T J_b J_a^T g_a < 0`. A nonzero cross-Jacobian alone does not imply conflict. The note already allows useful sharing, so this is an optional explanatory addition: call the matrix “cross-point parameter coupling” and give this sign criterion when discussing interference. A quadratic remainder would require additional smoothness; the current unspecified higher-order remainder does not assert it. The formula applies where the map is differentiable, with fixed routing; it does not describe gate switches or an arbitrary finite Adam step.

Independent head parameter blocks give zero cross-head product for those blocks. A shared trainable trunk or decoder contributes a common block and can restore coupling. Both qualifications are already present. For a pair loss with displacement gradient `v`, `grad_theta L=(J_i-J_j)^T v`; the linked pairwise derivation is consistent with this expression. No new optimization guarantee is being claimed.

**C5 — Verified: compositional approximation, statistical recovery and neighborhood universality remain separate (lines 3–15 and 55–59).** [Mhaskar, Liao and Poggio, §4.1 and Theorem 2](https://ojs.aaai.org/index.php/AAAI/article/download/10913/10772) gives the binary-tree class bound `N=O((n-1) epsilon^(-2/r))` in uniform norm, where `N` counts total units and `n-1` counts constituent nodes. The activation is infinitely differentiable and nonpolynomial on every interval; literal ReLU is outside that stated theorem. The note accurately preserves the target-composition and smooth-activation qualifications. A lower accuracy exponent does not remove node-count or derivative-dependent costs. It is not a proof that a learned chart router or a particular basemap target has that composition.

[Schmidt-Hieber, model (1), definitions (4)–(7), and Theorems 1–2](https://jschmidthieber.personalweb.utwente.nl/publications/AOS1875.pdf) concerns scalar regression with iid covariates and independent standard Gaussian noise, sparse bounded ReLU networks, and expected squared prediction error. Theorem 1 uses a composition class and effective constituent smoothness; Theorem 2 is the oracle inequality that exposes approximation, complexity and expected excess empirical loss over the best network in the class. That excess is an optimization-gap quantity, not a proved convergence rate for SGD or an observable certificate from the fitted training loss alone. The note's summary is faithful and does not identify these statistical samples with graph edges or extrapolate a corpus size law.

Finally, `(1-p)^n` is exactly the probability of missing a fixed region under an iid draw; it does not measure generalization into that region. Neither this coverage identity nor any cited approximation theorem establishes existence of a source-faithful displayed map. The flat-curve alternatives are hypotheses rather than identified explanations, as stated. Apart from C1's quantifier, the distinction from corpus/neighbor universality is explicit and sound. No additional GPU experiment or theorem is required to accept this note as motivation for the bounded architecture study.
