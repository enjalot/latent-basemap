# P1 round 2 mathematical audit

This accompanies [round2-proposal.md](round2-proposal.md). All empirical quantities below come from a tiny synthetic standard-library fixture, not a basemap fit. Equations are proposals/derivations unless an external theorem is explicitly attributed. The binary input-partition tree is not itself a theorem about low-dimensional target structure.

## 1. Input, route and view functions

Let canonical `x∈R⁷⁶⁸`, frozen PCA `z=T(x)∈R⁶⁴`, frozen global parent `r(x)∈R³`, and a frozen depth-L binary route `u₁(x),…,uL(x)`. Node v is admissible iff its ID is a prefix of the route. The root is a global F map; the set of named prefix functions with this eligibility is an A atlas. Denote the admissible domain `Dv={x:v prefix(route(x))}`.

For h-dimensional hidden state and edge rank a:

`h₀=σ(W₀z+b₀)`,

`hᵤ=hparent+Uᵤσ(Vhᵤhparent+Vzᵤz+bᵤ)`,

`yᵥ=r+B(hᵥ−h₀)` on Dv.

`σ` is coordinatewise SiLU. Shapes: `W₀:h×64`, `b₀:h`, `U:h×a`, `Vh:a×h`, `Vz:a×64`, `b:a`, `B:3×h`. Route computation does not use h and has no gradient from this head objective. A canonical point's ID or neighboring arrivals do not enter these functions. Exactly equal canonical vectors must have equal routes and coordinates, subject to the qualified numerical path. Deterministic release semantics do not certify GPU batch-invariance without implementation tests.

The route map is generally discontinuous at thresholds. Each fixed-view function can be smooth in its open eligible region while the default leaf-selector is discontinuous. Named views can therefore be persistent without yielding a continuous global multiscale coordinate. In particular no inverse-consistent transition or globally valid Euclidean distance between different views follows.

## 2. Composition versus additive prefixes

For derivatives with respect to z, write `Dᵤ=diag(σ′(Vhᵤhparent+Vzᵤz+bᵤ))`. Then

`Jᵤ=(I+UᵤDᵤVhᵤ)Jparent+UᵤDᵤVzᵤ`,

`J_y,z=J_r,z+B(Jᵥ−J₀)` if r is expressible as a function of z.

The last displayed condition does **not** hold in general because PCA is noninvertible. The correct derivative in the actual full input is

`J_y,x=J_r,x+B(Jᵥ,z−J₀,z)T`, where `T=Pᵀ/s`.

Thus the inherited root retains some original-x dependence outside PCA64, common to every head. The learned residual alone cannot recover discarded PCA distinctions, even though the complete output can still depend on them through r. Routing entirely loses those distinctions. This is another reason not to claim a higher-dimensional representation effect.

The additive control uses `h₀` inside every edge, giving

`J_add,z=J₀+Σu UᵤDaddᵤ(VhᵤJ₀+Vzᵤ)`.

There are no downstream products and the nonlinear arguments differ. Composition can express context-dependent refinements through earlier state, while additive prefixes can be evaluated concurrently after h₀. The fixture uses the same two scalar edges and gives residual0.0682535876 composed versus0.0795625931 additive. Its analytic derivative0.191055860751 matches a central finite difference within1.3×10⁻¹². This is a distinction between the specified computations, not a lower bound on an independently trained additive/dense model.

Holding the direct z path constant, each hidden-to-hidden Jacobian factor is `I+Aᵤ`, `rank(Aᵤ)≤a`. By telescoping the product,

`rank(Πu(I+Aᵤ)−I) ≤ min(h, L a)`.

This bound is about the state-only transport. The direct `Vz z` injections contribute additional terms to the derivative with respect to input, and the full root contributes its own Jacobian. The displayed residual derivative has rank at most3 because B has three rows. No claim of escaping a three-dimensional output bottleneck follows from h64 or h128.

For any consistent norm set `αᵤ=||UᵤDᵤVhᵤ||`, `βᵤ=||UᵤDᵤVzᵤ||`. Iteration gives

`||Jᵥ|| ≤ Πu(1+αᵤ)||J₀|| + Σu βᵤ Πlater t(1+αt)`.

This is an upper bound, not an expected value. Without spectral constraints it can be large. Gradient clipping bounds an optimizer update's norm, not these function Jacobians or boundary jumps. Per-level residual size, output radius and a bounded sampled Jacobian norm are useful diagnostics; they do not replace source-rank evaluation.

If σ in the edges is replaced by the identity, define `Aᵤ=I+UᵤVhᵤ`, `Cᵤ=UᵤVzᵤ`, `dᵤ=Uᵤbᵤ`. Then `hᵥ=Mᵥh₀+Nᵥz+cᵥ`, where `Mchild=Achild Mparent`, `Nchild=Achild Nparent+Cchild`, `cchild=Achild cparent+dchild`. All paths can be folded into per-view affine transformations of `(h₀,z)`. A nonlinear stem may remain, but path depth no longer adds nonlinear interactions. Nonlinear SiLU edge activations prevent this exact general folding. Neither observation says a different parameterization has identical optimization.

## 3. Parameter interference and the limits of specialization

With route fixed, let `Jθ(x,v)=∂yᵥ(x)/∂θ`. Partition θ into shared `W₀,b₀,B` and edge blocks. The parameter kernel between two view outputs is

`K((x,v),(x′,v′)) = Jshared(x,v)Jshared(x′,v′)ᵀ + Σu in path(v)∩path(v′) Ju(x,v)Ju(x′,v′)ᵀ`.

Blocks absent from one path contribute exactly zero, regardless of how the selected modules compose. For a pair objective use the difference Jacobian `Dij=Jθ(xi,v)−Jθ(xj,v)`. A small Euclidean gradient-descent step changes that pair displacement by `−η Dij Dijᵀ∇δℓ`; cross-pair interference is governed by `Dab Dcdᵀ`. A private leaf block cannot directly perturb another branch, but shared B/stem and common ancestors can. Adam's preconditioning and momentum alter the actual update; the formula is the local unpreconditioned gradient mechanism, not an exact Adam trajectory. Previously accumulated optimizer momentum is also distinct from a current pair's direct influence.

The synthetic fixture perturbs one private scalar and obtains zero effect on its sibling's output, while perturbing the common prefix gives derivative0.15583768. This checks support structure, not whether the real pair gradients conflict less. Hcomp and Hadd have the same block support; only Hcomp has downstream state dependence. Hcomp−Hadd is therefore the appropriate primary composition contrast, while either versus Hshared tests a broader sharing/capacity package.

## 4. Exact multilevel objective and event expectations

Use original directed source weights `wij≥0`, excluding registered positive self/family edges. At depth ℓ the hard sets Sv partition training records. Define `dvi=Σj∈Sv wij`, `Wv=Σi∈Sv dvi`, `Wℓ=Σdepth(v)=ℓ Wv`. Every qualified level has Wℓ>0; the proposed leaf-anchor rule is stronger than merely Wv>0.

For `tijv=||yv(xi)−yv(xj)||²` and `ε=10⁻⁶`,

`L+=Σℓ ωℓ Σv:depthℓ Σi,j∈Sv (wij/Wℓ) log(1+tijv+ε)`.

Let `Dvi=Sv \ ({i} ∪ family(i) ∪ original-positive-neighbors-in-either-direction(i))`. A positive removed from a particular local objective remains excluded from negative sampling. Define the conditional negative loss to be zero if `|Dvi|=0`, and otherwise its exact uniform mean. Then

`L−=Σℓ ωℓ Σv:depthℓ (Wv/Wℓ)(1/|Sv|) Σi∈Sv [1/|Dvi| Σn∈Dvi (log(1+tinv+ε)−log(tinv+ε))]`,

with the stated zero-set convention, and `L=L+ + 5 L−`.

The negative anchor distribution is intentionally different from the positive degree distribution. It includes locally zero-positive-degree anchors where a node has some positive mass. It does not invent attraction for those anchors. Both distributions, empty mass and effective negative pair count must be reported.

Let `I+={(v,i):dvi>0}`, `A=|I+|`. Uniform incidence proposal plus weighted-neighbor proposal has probability `(1/A)(wij/dvi)`. Multiplying by `avi=A ωℓ dvi/Wℓ` gives exactly `ωℓ wij/Wℓ`. No random batch renormalization is used. A shuffled complete incidence epoch is exactly unbiased after averaging its uniformly randomized order/neighbor draws; a short deterministic prefix alone is not assumed representative. The same scheduled incidences are consumed by every head.

For each positive item independently sample five draws from the negative distribution above. The sum has expectation5L−. Negative draws do not inherit the positive anchor/node and are not accidentally reweighted by avi. Empty draws remain zero contributions in the original denominator. The loss estimator is the ordinary mean over positive items of `avi ℓ+ + Σm=1..5 ℓ−m`. Normalizing by the count of nonempty negatives would optimize a different L−.

The fixture has eight IDs, level1 sets0123/4567, level2 pairs01/23/45/67 and directed versions of weighted undirected edges `(01:1,12:2,23:1,34:1,45:3,56:1,67:2,07:1)`. It obtains W1=20,W2=14,A=16 with ω1=ω2=1/2. For example edge1→2 at level1 receives1/20; edge0→1 at level2 receives1/28. Exact Fraction arithmetic checks every coefficient, their total one, and negative empty-set mass1/2. The latter is intentional because the fine views contain only positive pairs. A finite ε keeps evaluated negative loss finite at zero separation but cannot turn that empty supervision into informative geometry.

There is no teacher-frame averaging anywhere: positive distances are evaluated within one named node function. The same original edge at different levels defines distinct losses with prospectively equal level weights. Reweighting by shared-prefix multiplicity would change this objective and underweight edges inside long common paths relative to the declared level normalization.

## 5. Eligibility, coverage and irreversible cuts

For fixed query q and full reference R, let nonnegative source-top15 tie weights `τqj` sum to one. Let `Ev(q,j)` mean that both have admissible membership in the selected node v. Coverage is `Cv(q)=Σj τqj Ev(q,j)`. Map recovery at budget B is `Rv,B(q)=Σj τqj Ev(q,j) πv,B(q,j)`, where π gives the campaign's map-boundary tie mass. Hence

`1−Rv,B = (1−Cv)+(Cv−Rv,B)`.

For one query following its prefix path, eligible sets are nested, so `C0≥C1≥…≥CL`, independent of decoder quality. For population sums, define `eℓ=1−Cℓ+1/Cℓ` when Cℓ>0. Then `CL=C0 Πℓ(1−eℓ)` exactly; this is a conditional loss definition, not an independence assumption. A hypothetical5% conditional loss each level gives coverage0.814506 after4cuts and0.663420 after8cuts. Once Cℓ=0, all deeper coverage is zero and the later conditional ratios are undefined.

Same C across heads is a mathematical identity only when **all** query/reference identities, full-source truth/ties and eligibility functions including their upstream frozen PCA/root/tree are identical. Different reference density can change source truth and thus C even with one frozen router. A geometry-only head difference cannot legitimately alter C. A learned-tree comparison changes eligibility, retained positives and local negative populations; report its C/payload change separately from its within-new-tree geometry comparison.

The counterexample in the script makes a balanced first split lose all32 core nearest neighbors. The two far outliers force the chosen variance axis; this is not an arbitrary split detached from the specified tree builder. It is only a top1 construction, enough to refute a general no-loss guarantee. An analogous top15 construction uses groups with opposite-side nearest masses; no numerical top15 corpus result is asserted. If qualified on positive-anchor counts this particular toy would fail the proposed training gate, but the construction still shows that balanced population alone cannot certify coverage. A region with some retained training edges can pass that gate while a shifted unseen cohort still loses all neighbors.

## 6. Resident/active capacity, exposure and storage

For width h, edge rank a and input64,

`pedge=a(2h+64+1)`, `p₀=64h+h+3h`,

`Ptotal=p₀+(2^(L+1)−2)pedge`, `Pactive=p₀+L pedge`.

At fixed Ptotal and h, `a=(Ptotal−p₀)/[(2^(L+1)−2)(2h+65)]` before integer rounding. Increasing L eventually forces a<1. At fixed active capacity the number of resident edge parameters scales approximately as `(2^(L+1)−2)/L`. These equations expose the source of apparent cheap active capacity; they do not measure actual throughput.

Under uniform memberships, a depth-ℓ node has approximately N/2^ℓ records. Event counts also depend on positive degree and the actual sampler; because incidences are uniform across levels, no assumption of exactly equal events per level is needed for unbiasedness. Log every node's actual draws, distinct edges and optimizer updates. For an IID rare region of probability p, no-example probability is `(1−p)^n`; p10⁻⁶,n10⁶ gives0.367879257. Adversarially different unseen target behavior on this absent region is unidentifiable. This is a missing-information lower-bound construction, not proof that shared inductive bias never helps.

For a homogeneous m-dimensional local approximation model with error `a r^s p^(−s/m)`, K equal-volume cells have radius proportional to K^(−1/m) and p=P/K parameters. Substitution cancels K: `a K^(−s/m)(P/K)^(−s/m)=aP^(−s/m)`. A hierarchy can still help constants, nonuniform density, anisotropy, target heterogeneity, interference or optimization. Those assumptions must be measured; a free exponent improvement is not justified. The new edge tree also does not satisfy the low-arity target-function assumptions of the cited deep approximation theorem.

The receipt gives minimal Ptotal96,992/Pactive16,704; full L6,h128,a32 gives1,302,976/70,336. Shared control is97,090 total and89,376 touched parameters when one node embedding is gathered. Sparse active bytes are not the whole training memory: optimizer state exists for every trained block, all common root/PCA weights remain resident or loaded, and input/event/prefix activations can dominate.

Minimal serving references store ID8bytes + root3D12bytes + L copies of `(local-row-index4bytes + local3D12bytes)`:84bytes at L4,116 at L6. At100M this is8.4/11.6GB before search indexes and registry overhead. Membership prefixes can be computed from a compact leaf ID; the row-index terms price practical per-view posting lookup. If an implementation compresses IDs or shares postings, report actual bytes rather than treating this estimate as a lower bound. Lazy prefix decoding trades storage for repeated compute and requires access to canonical x or a z cache; it is not free and is not the precomputed serving contract counted here.

## 7. Optional learned split objective made explicit

At current level ℓ, let Pℓ be the already-fixed parent nodes and Eparent their positive edges retained inside that parent. Train one affine sigmoid router `pθ(z)` per parent. Define

`Gparent = Σ(i,j)∈Eparent wij/Wparent [pi(1−pj)+(1−pi)pj]`,

`mparent = (1/|Sparent|)Σi∈Sparent pi`,

`Hparent = (1/|Sparent|)Σi∈Sparent H(pi)`,

`Lroute,ℓ = (1/|Pℓ|)Σparent [Gparent + 4(2mparent−1)² + 0.01 Hparent]`.

This uses uniform parent weight, normalized graph measure within each parent, and record-uniform balance/entropy within each parent. Nonempty parent source edges are mandatory. Draw parent uniformly, a weighted positive edge within it, and separately record-uniform calibration points; do not reuse positive endpoints as if they were record-uniform. The nonlinear squared balance requires either an exact parent mean or an unbiased product of **two independent** point-mean estimates. For stochastic training use two independent groups of eight uniform points per selected parent, yielding `4(2m̂A−1)(2m̂B−1)` with unbiased expected value and gradient. Entropy uses their pooled point average. The stochastic product can be negative on a batch; its expectation is the intended nonnegative squared penalty. This avoids the extra variance term from squaring one noisy sample mean. Log the additional16 calibration endpoints per router item: **1,342,177,280 calibration endpoint draws** across81,920×1,024 router items, plus167,772,160 positive endpoints, before deduplication. They are included in the follow-up cost pilot and the information union.

Affine norm/bias constraints and the training-only rollback are exactly as in the proposal. This objective discourages edge cuts and mass imbalance; it is not a proof about the thresholded router, and top-down freezing makes an early bad cut irreversible. Hard heldout C/load/margins remain the outcomes. The rollback to an updated parent's simple split makes this a specified hybrid learned-tree recipe; rollback frequency must be disclosed and cannot be counted as evidence that gradient routing succeeded.

## 8. Reproducibility of the current synthetic receipt

Run only the following tiny program under the original limits; it imports no ML stack or data:

```
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 timeout 10s nice -n 19 \
python3 round2_checks.py > round2-checks.json
```

The program additionally sets address-space256MiB and CPU10s limits. It verifies a scalar Jacobian, distinct composition, private/shared parameter influence, exact rational sampler expectations, a boundary failure, and parameter/work/storage arithmetic. It does not verify real sparse kernels, training throughput, production batch parity, source coverage, geometry quality or a fit's optimization adequacy. Those remain future prerequisites and empirical questions.
