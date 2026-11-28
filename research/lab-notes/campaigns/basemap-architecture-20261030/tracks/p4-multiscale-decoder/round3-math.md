# P4 round 3 mathematics: shared chart fields

This note supports the [proposal](round3-proposal.md). All derivations concern the stated finite architecture, not observed basemap quality. The [scalar fixture](round3_checks.py) checks only the named identities and arithmetic.

## 1. Separate membership, address and output

Let x∈R⁷⁶⁸ be canonical input, and let frozen P(x)∈R³ and H(x)∈R⁷⁶⁸ be the parent. The tree gives exactly one chart c(x). The release contains every transformation used in c; no table/decoder training can change eligibility. For fixed query/reference identities and full-source target weights w_qj summing to one,

```
C(q) = sum_j w_qj 1[c(q)=c(j)]
R_B(q) = sum_j w_qj 1[c(q)=c(j)] pi_B(q,j;Y_c)
1-R_B = (1-C) + (C-R_B),       0 <= R_B <= C <= 1.
```

Here pi_B is the declared fractional map-boundary inclusion mass. Changing S/I/D coordinates can change only C−R_B, not C or 1−C. This invariance requires the same population/truth/exclusions as well as frozen membership. At new reference density, current-neighbor C can change even under the same release.

The standardized t is an invertible affine image of [H(x),x]. Q has 16 independent rows in ambient R¹⁵³⁶ and hence ambient nullity 1520. That is not a count of lost data dimensions: the graph [H(x),x] has intrinsic dimension at most 768 where defined, and a finite or low-dimensional support can project injectively. On a smooth m-dimensional support, the address differential has rank at most 16; loss of at least m−16 tangent directions follows only for m>16. The full t bypass means the complete decoder is not forced through this projection.

With chart-frozen μ_c,σ_c and z_c=(Qt−μ_c)/σ_c,

`J_u,t = diag(2/[π σ_c,j (1+z_c,j²)]) Q`.

For any two t,t' with Qt=Qt', local recentering/scaling and arctangent preserve their address equality in the same chart. Neither local calibration nor extra table resolution repairs that collision. Conversely, a projection can be injective on the observed support; ambient nullity alone does not prove an actual collision.

Inside |u|<1 the inverse address is z_raw=μ_c+σ_c tan(πu/2), where z_raw=Qt. Thus `d z_raw/du=(π/2)σ_c sec²(πu/2)`. A grid's Δu=2/(n−1) corresponds near its center to Δz_raw≈πσ_c/(n−1). A smaller within-chart σ allocates finer projected resolution there, but tails, source curvature and aliasing remain. No guaranteed increase in occupancy or source locality follows.

## 2. Exact sharing and compilation identity

Flatten one chart's entire multiresolution table bank into G0=87,040 scalars. Let B∈R⁴ˣᴳ⁰, E∈R¹⁶ˣ⁴, and A_cr=.5 tanh(E_cr). The effective chart tables form

`T = A B`, with T∈R¹⁶ˣᴳ⁰ and rank(T)≤4.

For a fixed chart/query, interpolation is linear in table values. If α_v(u) are its nonnegative bilinear weights summing to one, then for each channel

```
g_c(u) = sum_v alpha_v(u) T_cv
       = sum_v alpha_v(u) sum_r A_cr B_rv
       = sum_r A_cr sum_v alpha_v(u) B_rv.
```

This proves equivalence between compiling a chart's table and mixing interpolated basis features in exact arithmetic. It does not require a linear downstream decoder: both orders deliver the same feature vector. Normalization after the sum is identical if the same frozen chart/channel statistics are used. This particular derivation is elementary; TensoRF's efficient factor interpolation is a related precedent, not a theorem about our embedding coordinates. [TensoRF §4.3](https://arxiv.org/html/2203.09517v1).

Compilation is a linear hypernetwork over a fixed chart code, with nonlinear bounded code parameterization. Once released, all chart IDs are finite and their tables can be materialized. There is no expressive need to keep that computation dynamic at inference. Fully materialized storage contains 16G0 values, not 4G0+64. A single compiled-chart cache contains G0 values but does not eliminate the resident bases if future chart switches compile from them.

The coefficient representation is nonidentifiable. Permuting basis rows and coefficient columns leaves T unchanged. More generally AB=(AS)(S⁻¹B) for invertible S whenever the transformed A remains in the allowed entry range. Small feasible transformations suffice to defeat a unique semantic meaning for a coefficient. Interpretation should attach to outputs and gradients, not basis labels across runs.

The independent-table arm can reproduce every shared-table state. Its initial T is the compiled S initial T, with identical normalization and decoder. Their initial functions therefore coincide under the registered compiler; later optimization differs because S has factorized variables, fewer coefficients and induced cross-chart gradients. This is a nested representation comparison, not equal optimization trajectories.

## 3. Gradients and cross-chart interference

Let G_c=∂L/∂T_c be the gradient into a compiled table, including its normalization, decoder and displayed-coordinate loss. Matrix calculus gives

```
∂L/∂B_r = sum_c A_cr G_c
∂L/∂E_cr = .5 * sech²(E_cr) * <G_c, B_r>.
```

In I, a table update can change only its own chart's field branch; the common decoder still couples charts. In S, the basis update is a weighted sum of chart gradients. Alignment can share a useful pattern; opposition can cancel or transmit harm. If A is zero, the basis gradient vanishes, although E can still receive a gradient through nonzero B. Large |E| suppresses coefficient gradients. Nonzero initialization and a leaky head are qualification choices, not proofs against these stationary or saturated states.

For a scalar raw-feature readout and fixed A, the basis-parameter tangent kernel for two chart/address pairs is

`K_B((c,u),(d,v)) = (A_c · A_d) * sum_j alpha_j(u) alpha_j(v)`.

It combines projected support overlap with coefficient similarity; the cross-chart term can be negative. For the actual three-dimensional nonlinear decoder with frozen normalization, write D_c,k(t)=∂Y_c/∂normalized_g_k, a three-vector. Then

```
∂Y_c/∂B_(r,p,l,v,k) = D_c,k(t) A_cr alpha_v(u_c) / scale_g[c,k]
K_B((c,t),(d,t')) = (A_c·A_d) * sum_(p,l,k,v)
  alpha_v(u_c) alpha_v(u_d')
  D_c,k(t) D_d,k(t')^T / (scale_g[c,k] scale_g[d,k]).
```

Coefficient gradients add another kernel term that is zero between distinct E rows (distinct charts), while the shared decoder contributes its own global coupling. The expressions are instantaneous Jacobians, not NTK convergence or source-locality theorems. Dense AdamW moments/decay also affect values with zero sampled gradient.

## 4. Range and approximation statements with their assumptions

Because |A_cr|≤.5, for each released plane/level/channel,

```
max_v |T_cv| <= sum_r |A_cr| max_v |B_rv|
max_edge |Delta T_c| <= sum_r |A_cr| max_edge |Delta B_r|
|normalized_g_c| <= (max_v|T_cv| + |mu_g_c|) / scale_g_c
|partial normalized_g_c / partial u_j|
  <= (n-1)/(2 scale_g_c) * max_edges_j |Delta T_c|.
```

These give per-release finite bounds, not constants independent of training. Bases, independent tables and dense weights can grow; initial normalization does not renormalize them later. Bounded u and A do not bound full t, arbitrary future activations or local Y. Bilinear fields are C0 but generally have derivative jumps on cell edges. A chart boundary is a different event: chart output frames need not agree there.

Suppose a desired scalar feature on one plane is C² and known throughout a cell of width δ. Sequential interpolation gives `||h-Ih||∞ ≤ δ²/8 (||h_11||∞+||h_22||∞)`. This bounds interpolation of a known smooth target, not estimation of unknown coefficients from source pairs. It does not make a finer grid useful without adequate support or a low-rank-across-charts representation.

For compiler numerical qualification, suppose an alternate execution differs from canonical compiled entries by at most e_k in each channel. Convex interpolation and frozen normalization give a feature-vector difference at most `sqrt(sum_k (e_k/scale_g[c,k])²)`. With the same t/u/base and a leaky shared head,

`||delta Y||₂ <= ||W_out||₂ ||W_hidden,g||₂ sqrt(sum_k (e_k/scale_g[c,k])²)`.

All these norms are finite-release quantities. If every coordinate error is bounded by ε, a pair distance changes by at most 2ε, and a neighbor/distractor distance margin above 4ε is preserved. Dense populations can have smaller margins or ties. Low numerical MSE does not certify retained retrieval; actual boundary-tie profiles remain necessary. The default release uses canonical compilation rather than silently invoking this sufficient condition.

## 5. Constructive failures

**Cross-chart rank obstruction.** Consider five charts and five sampled feature locations, with desired raw feature matrix I₅. Any rank-four table matrix M has a unit null vector v, so `(I₅−M)v=v` and `||I₅−M||_F≥||I₅−M||₂≥1`. The lower bound is attained by diag(1,1,1,1,0). It is feasible with A's first four diagonal entries .25 and B's first four basis coefficients 4, so the bounded coefficient parameterization does not prevent this witness. Independent tables can fit I₅ exactly. This invalidates universal cross-chart compressibility, **not** the full model: nonlinear/full-input heads can bypass or reconstruct missing distinctions, at a cost in what the field branch contributes.

**Identical normalized locations can mean unrelated source content.** Two distant source clusters in different charts can have different Qt means but equal local standardized coordinates. They read corresponding shared basis locations. Full t and A can distinguish them; there is no forced whole-model collision. The local coordinate equality alone is nevertheless no reason to expect beneficial transfer.

**Marginal coverage still misses combinations.** Within one chart, vary two plane coordinates a,b with training combinations (−.5,−.5) and (.5,.5), all other coordinates fixed. Every queried vertex at (.5,−.5) is already represented marginally at each resolution. Maps depending on .4a versus .4b agree on training and disagree at the held-out combination. Distinct examples in unused directions can inflate each marginal count. The existing [R2 fixture](round2-revision-checks.json) establishes this at the earlier resolutions; the argument applies equally to this card's 8/16/32/64 levels. Shared bases add no missing within-chart relation labels by themselves.

**Eligibility dominates a perfect local map.** Put the true source neighbors of a query entirely across a tree boundary. Its C=0 and hence R_B=0 at every budget under this one-chart service, even if all within-chart distances are perfect. A large geometric gain where C>0 can still be real. The failure concerns the complete selected-view system; adding a hidden candidate union would change the contract and payload, not solve this card.

**Paging can reverse the apparent memory result.** Ignoring common parent/state, S retains 3,068,172 bytes of bases/E/head plus 348,160 bytes for one compiled chart. I needs a 1,675,276-byte shared head plus the same chart table, and D needs a 1,672,192-byte shared trunk plus a 348,140-byte local head. Therefore a 57.7% reduction in fitted weights can coexist with **higher** one-window resident memory. Compilation/paging is a real deployment choice, not an accounting detail.

## 6. Fixed-parameter sampler identity and costs

At a fixed parameter value, a uniformly chosen positive-degree anchor followed by retained-neighbor sampling and weight A*d_i/W gives

`(1/A) * (w_ij/d_i) * (A*d_i/W) = w_ij/W`.

Random reshuffling provides the declared cycle/marginal measure; it does not make optimizer updates conditionally i.i.d. after earlier updates. Negative chart/anchor/destination sampling is independent of the positive endpoint and has the exact within-chart exclusion set in the proposal. Empty allowed sets retain zero contribution rather than silently changing the anchor distribution. Thus S/I/D optimize the same declared objective even though their optimization paths and active work differ. The already-reviewed P1 finite-event proof applies to this top-one specialization; no second corpus graph or teacher is needed.

The arithmetic fixture checks G0, shared/private/dense parameter counts, optimizer-state bytes, compiler work, dense MACs, one-chart cache bytes, event/gather totals and the observer allowance. It also checks rational interpolation/compilation equality, the basis-gradient chain rule, the rank obstruction witness and coordinate-only insertion under reordering. It does not test a trained model, backend FP32, runtime or source recovery.
