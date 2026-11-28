# M1 round 4 mathematics: what margins would make geometry useful?

The question is preservation of **source neighbors through a particular window and final display**, not merely bounded hidden distances. This note gives sufficient conditions and their missing premises. All smooth-network claims concern real arithmetic. Numerical and finite-population scope are separated below. No hierarchy, data-manifold dimension or source-to-code distortion is assumed.

## 1. Keep the four metrics and the eligibility event separate

For a query q and full reference population V, let a_qi∈[0,1] be the registered fractional source-top 15 mass for reference i, with Σ_i a_qi=15. Source cutoff ties can give more than 15 nonzero a_qi. Let W(q) be the one selected named window. Define d_S as the exact registered source metric, d_h as the hidden metric, t_j as the 32D chart feature and y_j as the actual emitted 3D coordinate.

Coverage C(q)=Σ_{i∈W(q)}a_qi/15 and recovered mass R_B(q)=Σ_i a_qi b_qi(B)/15 differ: b is the map's fractional retrieval mass and is zero outside W(q). The identity 1−R=(1−C)+(C−R) remains exact. A distortion theorem within W cannot recover an excluded point. A route margin cannot make the 3D coordinates order eligible points correctly.

Suppose, hypothetically, that **all relevant query-to-reference pairs**, not just positives, satisfy αd_S≤d_h≤βd_S. If the k source targets are eligible and source distances have a strict gap

\[
\beta d_{S,(k)}(q)<\alpha d_{S,(B+1)}(q),\qquad B\ge k,
\]

then every source-top k target is among the hidden top B: at most B−1 other source positions can threaten it. Taking strict distinct ranks without ties gives the familiar sufficient ratio d_(B+1)/d_(k)>β/α. With ties, use the interval/count construction below rather than an arbitrary ordering.

The architectures do **not** provide α>0 for the learned 768→32 encoder. Its pair loss and norm moment are not such a certificate. A differentiable compression cannot have a positive lower Lipschitz bound on an open 768D region, but the population need not fill that region; this is not a finite-sample recall impossibility theorem. Source-top 15 truth alone also need not include source rank B+1. The proposed audit does not build new source ranks to pretend that this missing premise is available.

## 2. A useful finite bound needs every competitor

Let a proposed distance d'_i from q to each eligible reference i obey L_i≤d'_i≤U_i. For target n, define

\[
N^+_n=\#\{i\in W(q)\setminus\{n\}:L_i\le U_n\},\qquad
N^-_n=\#\{i\in W(q)\setminus\{n\}:U_i<L_n\}.
\]

Then:

- If N⁺_n<B, n is fully retrieved at budget B, including any map boundary ties.
- If N⁻_n≥B, n is certainly excluded by that budget.
- Otherwise the interval information leaves n unresolved; it need not be wrong.

The first implication follows because every actual competitor at or before n must be counted in N⁺. Including equality is necessary: if two points tie for the one remaining slot, each has fractional mass 1/2, not full recovery. The second uses strictly closer competitors. If no more than B references are eligible, all are returned.

The same intervals give a sharper fractional guarantee. Define

\[
A_n=\#\{i\ne n:L_i<U_n\},\quad T_n=\#\{i\ne n:L_i=U_n\},\qquad
\underline b_n=\operatorname{clip}_{[0,1]}{B-A_n\over1+T_n}.
\]

Lowering competitor scores and raising the target score cannot improve its tie-aware retrieval mass. Setting the target to U_n and every competitor to L_i therefore gives the smallest possible retrieval mass over this interval box, exactly the expression above. For finite valid intervals this is sharp without using additional relationships between distances; infinite widened intervals retain the conservative limiting interpretation. The full-retrieval test is its special case A_n+T_n<B. Reversing endpoints gives the upper bound

\[
\overline b_n=\operatorname{clip}_{[0,1]}
{B-\#\{i\ne n:U_i<L_n\}\over1+\#\{i\ne n:U_i=L_n\}}.
\]

The counts run over the same eligible references W(q). For any sound intervals, recovered-source mass consequently obeys

\[
\underline R_B(q)={1\over15}\sum_{n\in W(q)}a_{qn}\underline b_n
\ \le R_B(q)\le
{1\over15}\sum_{n\in W(q)}a_{qn}\overline b_n.
\]

In particular, the cruder sum of a_qn over only fully certified targets divided by 15 is also valid. This is not a new retrieval policy and cannot change W or b. It is a finite-population sufficient condition. Every reference that could compete must be counted; checking only target neighbors or a sample of negatives is insufficient. New references change the counts and invalidate a previously population-bound claim unless recomputed.

## 3. R3: bounds are relative to u, not to the source

The two bounded residual blocks have m=.5625 and M=1.5625, yielding

\[
m\|u_q-u_i\|\le\|\phi(u_q)-\phi(u_i)\|\le M\|u_q-u_i\|.
\]

Use L_i=m d_u(q,i), U_i=M d_u(q,i) in section 2. An eligible target at u-distance r is guaranteed retained in hidden top B if fewer than B other eligible references have u-distance≤(M/m)r. Here M/m=25/9≈2.77778. This is potentially very conservative: it says nothing useful when many points occupy that enlarged ball. The fraction of corpus queries for which it is vacuous is unknown.

The frozen weight audit can tighten the constants without changing the fit. If certified upper bounds on squared norms are g_Wl and g_Vl, put γ_l=.25√(g_Wl g_Vl), m_θ=Π_l(1−γ_l), M_θ=Π_l(1+γ_l). These remain valid when every γ_l<1. At the exact V=0 initialization, both constants equal 1. They need not remain close to 1 after training. This uses upper bounds, never a sampled maximum Jacobian as a global certificate.

Let b_i=‖φ(u_i)−u_i‖. Triangle inequalities also give

\[
\max(0,m_\theta d_u,d_u-b_q-b_i)\le d_\phi\le
\min(M_\theta d_u,d_u+b_q+b_i).
\]

These pointwise displacement bounds can sharpen a global ratio when displacements are small. They require the actual point values or valid bounds on them; they do not add an inexpensive unseen-source guarantee. The uniform displacement bound b_i≤4√2≈5.65685425 produces additive pair error≤8√2≈11.31370850, often too large to be useful in the code's units.

The exact pullback/log-frame feature is φ(u_i)−φ(p_j); pair differences within a chart are simply φ(u_i)−φ(u_q). Thus no additional R3 flattening distortion occurs before the 3D head. The unconstrained free-coordinate control has the same exact-coordinate property. The bounded prior's distinctive theorem concerns change relative to u, not the existence of a coherent Euclidean feature.

Even weight-specific bounds can be vacuous for a perfectly useful map. Use identical nonzero W rows and opposite V columns, so the two tanh contributions cancel exactly. The residual function is zero, but the separate matrix norm product is positive. Padding supplies the declared dimensions. A tight finite shell can therefore fail the conservative margin condition although the actual map is identity and preserves every rank. Bound failure is not model failure.

## 4. R1: separate factor distances for a sharper chart bound

Write a hidden pair's Euclidean separation as E_i=‖e(q)−e(i)‖ and hyperbolic separation as H_i=d_H(q,i). Let ρ_q=d_H(p_j,q), ρ_i=d_H(p_j,i), R_i=max(ρ_q,ρ_i), and

\[
S_i=S(\sqrt cR_i),\quad S(t)=\sinh(t)/t,\quad S(0)=1.
\]

In constant negative curvature the exponential map has radial singular value 1 and transverse value S(√cr). The tangent segment lies in the radius-R_i ball; log is nonexpanding. The transported logarithm consequently satisfies

\[
\sqrt{E_i^2+H_i^2/S_i^2}
\ \le\ \|t_j(q)-t_j(i)\|
\ \le\ \sqrt{E_i^2+H_i^2}=d_h(q,i).
\]

Parallel transport into the fixed orthonormal frame preserves norms. This specializes the exponential-map comparison principle in [Dyer, Vegter and Wintraecken 2015](https://link.springer.com/article/10.1007/s10711-015-0069-5); the stated factor-separated expression is our derivation for the frozen E16×H16 card.

Let ω_i=H_i²/(E_i²+H_i²) for nonzero pairs. The lower feature/hidden ratio is

\[
\alpha_i=\sqrt{1-\omega_i(1-S_i^{-2})}.
\]

This is stronger than d_h/S_i. At the worst radius S(8)≈186.31, a pair with ω=.01 still has α≈.994988; for ω=.5 it is≈.707117; a pure-H pair has α≈.0053674. A small H contribution can make the flattening bound benign even at a large chart radius, but also limits how much that factor contributes to those distances. None of these example weights is a corpus estimate.

The radius-4 **origin** cap only implies prototype-centered H radius≤8, with c≤1. S(.5)≈1.04219, S(1)≈1.17520, S(2)≈1.81343 and S(8)≈186.31. A small positive-neighbor radius is insufficient for rank preservation: distant competing references still require their own R_i and lower bounds. No radius filter is introduced. At q=p_j the feature norm equals d_h(p_j,i) exactly, so radial rankings from the chart center are preserved; this special case does not cover arbitrary queries.

For a uniform S and a hypothetically faithful hidden metric, the worst guaranteed rank ratio is S. With a source-to-hidden ratio β/α and a subsequent restricted decoder ratio b/a, the complete sufficient ratio becomes **(β/α)S(b/a)**. Neither α nor decoder a is supplied by the architecture. The comparison with R3's 25/9 is therefore a comparison of different internal transitions, not an ordering of complete source quality.

## 5. Window stability and neighbor coverage

For any metric and fixed prototypes, distance-to-prototype is 1-Lipschitz. If the winner has unsquared distance d₁ and runner-up d₂, every point within hidden distance r<(d₂−d₁)/2 keeps the winner. For top k the gap is d_(k+1)−d_(k); only top 1 is used in the selected product. Numerical score errors or moving prototypes must be separately bounded.

This gives a source-coverage lower bound by summing a_qn for actual source targets satisfying d_h(q,n)<(d₂−d₁)/2. Full coverage requires the farthest nonzero source-target mass to satisfy that condition. Source-target IDs and hidden codes are needed, including targets excluded by the router. A source-distance version requires a source→hidden Lipschitz bound L_enc and L_enc·r_S<(d₂−d₁)/2; no small L_enc is known here. A classifier-style margin divided by a valid Lipschitz bound gives perturbation invariance, not correct semantics, as in [Tsuzuku et al. 2018](https://proceedings.neurips.cc/paper/2018/file/485843481a7edacbfce101ecb1e4d2a8-Paper.pdf).

Euclidean coordinate routers permit a sharper exact geometric radius. For coordinate z, winning prototype z_a and every distinct prototype z_j, define

\[
\delta_j(z)={\|z-z_j\|^2-\|z-z_a\|^2\over2\|z_j-z_a\|},\qquad
\delta_E(z)=\min_{j\ne a}\delta_j(z).
\]

The Voronoi cell is the intersection of the corresponding halfspaces, so δ_E is its distance to the complement for an interior point. Coincident centers are canonically deduplicated by stable ID for this computation; a nontrivial tie has δ_E=0. If only one distinct center remains, the minimum over no competing bisectors is +∞. All competitors are needed: the nearest boundary need not belong to the second-nearest prototype.

For R3, ‖u−u_q‖<δ_E(φ(u_q))/M_θ suffices for unchanged membership. In native coordinates, ‖φ(u_n)−φ(u_q)‖<δ_E gives a stronger direct finite-target certificate. **The direct Euclidean certificate also applies to the free-coordinate and unchanged-U routers.** It is not an invertibility advantage. A lower-bounded deformation does not guarantee that nearby source records lie in that native ball.

No such linear-bisector formula is claimed for R1's squared product distance. Pure hyperbolic bisectors have additional structure, but its E×H product is not the pure-H problem. The general metric gap remains a sound conservative condition there.

## 6. The 3D step needs a restricted lower bound

A 32→3 differentiable head has rank at most 3. It cannot have a positive lower Lipschitz constant on all directions in an open 32D region. An upper Lipschitz bound alone produces L_i=0 for output distances, so N⁺ is essentially the whole window and the sufficient recovery bound is vacuous. A low average reconstruction error or high fraction of explained variance does not fill in the missing lower bound on rare neighbor directions.

Here is a concrete **finite-pair** condition that would suffice. Write the already fixed head outputs as

\[
y_i=b+A t_i+r_i,\quad A=U\Sigma P,\quad PP^\top=I_3,
\]

with singular values σ_min…σ_max and ε_i=‖r_i‖. A can be the existing head's Jacobian at its prototype; no fitted extra projection is needed for the identity. Then

\[
\max(0,\sigma_{\min}\|P(t_q-t_i)\|-\epsilon_q-\epsilon_i)
\le\|y_q-y_i\|\le
\sigma_{\max}\|t_q-t_i\|+\epsilon_q+\epsilon_i.
\]

If the relevant differences have relative projection residual at most η<1, replace ‖PΔt‖ by √(1−η²)‖Δt‖. A rank-deficient A has σ_min=0, and the lower bound collapses. For nonlinear heads, point residuals must be measured or bounded over **every competitor**, not only training positives. Measuring them on a fixed population is a diagnostic, not a guarantee over future arrivals. Native output quantization adds its own endpoint error to ε. This condition is not assumed or imposed by any frozen card, and the bounded initial audit does not purchase a full-head formal verifier.

For context, [Dasgupta and Gupta 2003](https://cseweb.ucsd.edu/~dasgupta/papers/jl.pdf) give a finite-set squared-distance sufficient dimension k≥4log(n)/(ε²/2−ε³/3). Its squared-distance conclusion would require the Euclidean source rank gap d_(B+1)/d_(k)>√((1+ε)/(1−ε)) for the strict rank condition in section 1; the theorem does not supply that gap. For n=10⁶ its dimension bound gives k≥664 even at ε=.5, and≥11,842 at ε=.1. These are conservative sufficient dimensions, **not necessary dimensions or a proof that 3D cannot work**. Their random-projection existence result neither qualifies a trained nonlinear head nor covers an unlimited stream of unseen queries. No random-projection arm is added.

## 7. Constructive failures and numerical scope

The [tiny fixture](round4_checks.py) reproduces these failures and checks 6,144 interval/rank cases, including fractional lower/upper inequalities, in small synthetic lists. Its [receipt](round4-checks-results.json) records the subsecond CPU time; no native tensor or fitted model is exercised.

1. **Small curvature distortion still flips a close margin.** In curvature −c with c=.5, chart-center tangent coordinates q=(.5,0), a=(.51,0), b=(.5,.0099) give intrinsic distances .0100000 and .010107542. Log-feature distances are .0100000 and .0099000: the closer neighbor reverses inside radius .51, despite S(√.5·.51)≈1.021816. Set the prototype to the origin and pad with zeros. This is inside R1's cap and has finite curvature parameter κ=log(49/50), so it does not rely on attaining the c=1 endpoint.
2. **A stable, invertible hidden map does not control projection.** With identity hidden coordinates, q=0, true source neighbor a=e₁ and farther point b=2e₄ have source distances 1 and 2. The first-three-coordinate head gives 1 and 0. Fourteen sufficiently close additional references turn this into a top 15 loss.
3. **A runner-up-only Euclidean bisector is unsafe.** At q=0 with prototypes 1,1.1,−1.2, the nearest prototype is 1. The runner-up bisector is 1.05 away, but the third prototype's boundary is .1 away. Moving to −.11 changes the route. The metric half-gap=.05 is conservative and correct; the all-prototype formula gives .1.
4. **Emission can consume a valid real margin.** On one coordinate axis with query 0, points 1 and 1+2⁻²⁵ have distinct real distances but both coordinates round to FP32 value 1. Their scored distances then tie, and a B1 target receives fractional mass 1/2. A real preservation statement cannot ignore emission error or replace fractional ties with ID tie-breaking.

Every claimed numerical interval must enclose the metric it names. A finite-error envelope e_i turns nominal [L_i,U_i] into [max(0,L_i−e_i),U_i+e_i]. A tolerance passed on a small native fixture is not a global per-record error certificate. The audit therefore labels real-arithmetic sufficient-condition mass separately from verified represented-coordinate conclusions. If the native path cannot bound the relevant errors, the release-level certificate remains **unqualified**, even when an empirical sufficient-condition check predicts all observed ranks correctly. Actual emitted-coordinate recovery is still a valid measurement under the qualified scorer.

These conditions explain where a guarantee can become informative; they do not promise that its required source margins, chart radii, retained directions or numerical gaps occur in the basemap populations.
