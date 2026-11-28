# M2 transport atlas: mathematics and failure constructions

Round 1, 2026-10-30. This is an architecture derivation, not a fitted basemap result. Source keys refer to [sources.md](sources.md). The companion [proposal](round1-proposal.md) specifies contracts, controls and budgets.

## 1. A transport map is not a dimension reducer

Let canonical input be `x ∈ R^768`. In the minimal construction, two frozen existing networks produce `y0=f0(x) ∈ R^d`, `h=g16(x) ∈ R^16`, with `d=2` or `3`. Frozen training statistics standardize their coordinates. Form

\[
z_0(x)=(\widetilde y_0(x),\widetilde h(x),0_{32-d-16})\in\mathbb R^{32}.
\]

For a named chart `c`, apply a common, chart-conditioned bijection `Φ_c:R^32→R^32`, then discard coordinates:

\[
y_c(x)=r_0 P_d\Phi_c(z_0(x))+b_0,
\]

where `P_d` selects the first `d` entries and `(r0,b0)` undo the overview normalization. The full `x→y_c` map is many-to-one in general. Neither the encoder, zero augmentation nor `P_d` is an invertible 768D-to-2D transformation. The ambient flow has a square nonsingular Jacobian; the final map has Jacobian rank at most `d`. No lower Lipschitz bound survives arbitrary projection.

The zero padding makes the latent distribution singular in the 32D ambient space. We do **not** apply an ordinary 32D maximum-likelihood change-of-variables objective to that distribution. The network's valid ambient inverse is an architectural property, not a learned density of the input embeddings. A small artificial noise distribution could define a smoothed density, but doing so would change the training task and would not certify geometry of the unsmoothed inputs.

More generally, if a smooth `e:R^D→R^m` is a full-row-rank submersion and the source has a Lebesgue density, its density reduction uses a fiber integral,

\[
p_h(u)=\int_{e^{-1}(u)}\frac{p_x(x)}{\sqrt{\det(De(x)De(x)^\top)}}\,d\mathcal H^{D-m}(x),
\]

not a square-determinant normalizing-flow formula. The regularity and density assumptions need not hold for an actual pretrained embedding population. This formula explains the missing information; it is not proposed for computation.

## 2. Why the retained dimensions can matter to display

If two records have `y0(xa)=y0(xb)` but different `h`, every postprocessing function `T(y0)` keeps their display collision. A flow on `(y0,h)` can use the distinction before projection. For example,

\[
\Phi(a,b,s)=(a+3s,b,s),\quad
\Phi^{-1}(u,v,s)=(u-3s,v,s).
\]

This is an invertible shear with determinant one. Points `(0,0,+1)` and `(0,0,−1)` collide under the first-two-coordinate projection but separate by six after the shear and projection. A nearby point `(.1,0,+1)` remains at distance `.1`. A learned residual `y=y0+r(h,c)` can implement exactly the same effect. The example justifies retaining information; it gives no reason to prefer a flow over that control.

The display gradient reaches retained coordinates through `P_d DΦ_c`. For an optional rank diagnostic

\[
\ell_{ijk}=\operatorname{softplus}\left((\|y_i-y_j\|^2-\|y_i-y_k\|^2)/\tau\right),
\]

\[
\nabla_{y_i}\ell={2\over\tau}\operatorname{sigmoid}(\Delta/\tau)(y_k-y_j),
\quad
\nabla_{z_i}\ell=D\Phi_c(z_i)^\top P_d^\top\nabla_{y_i}\ell.
\]

Thus an off-diagonal flow Jacobian can turn a previously discarded coarse feature into a display correction. The proposed primary fitting loss is the pinned source-edge BCE, not this additional rank loss; changing its surrogate requires a separately labeled arm.

## 3. Graph-regularized transport for chart assignment

Freeze `n` training rows, their high-dimensional codes `h_i`, `K` prototypes `μ_c`, a symmetrized training source graph with nonnegative edge weights, and positive target masses `π_c` summing to one. Let `Q_ic` be a soft chart assignment with row sum one and column sums `nπ`. Define `C_ic=||h_i−μ_c||²`, `S=Σ_{(i,j)∈E}w_ij` and the graph Laplacian `L` with `tr(QᵀLQ)=Σ_E w_ij||Q_i−Q_j||²`. Solve

\[
\min_{Q\ge0}\;{1\over n}\langle Q,C\rangle
+{\epsilon\over n}\sum_{ic}Q_{ic}(\log Q_{ic}-1)
+{\lambda\over2S}\operatorname{tr}(Q^\top LQ),
\quad Q\mathbf1=\mathbf1,\ Q^\top\mathbf1=n\pi.
\tag{1}
\]

For fixed codes/prototypes and `ε>0`, this has a unique soft optimum: the feasible polytope is compact, the quadratic is convex, and the entropy term is strictly convex. This is our graph-regularized assignment adaptation of the entropic transport construction [S2]. Jointly optimizing prototypes or encoders would lose this convexity claim; the first experiment does neither.

The interior stationarity equation is

\[
{C\over n}+{\epsilon\over n}\log Q+{\lambda\over S}LQ
+\alpha\mathbf1^\top+\mathbf1\beta^\top=0.
\tag{2}
\]

At `λ=0`, it reduces to diagonal row/column scaling of `exp(−C/ε)`. At `λ>0`, the `LQ` term prevents one ordinary Sinkhorn solve from being an exact solution. A bounded log-domain mirror-descent loop with row/column KL projections is implementable; stop using primal feasibility and objective/stationarity diagnostics, not a claim that a fixed iteration count converged. Its work is approximately `O(I(|E|K+JnK))` for `I` outer and `J` scaling iterations. Store `O(nK+|E|+nm)` numbers. No `n²` transport matrix is needed.

Two important qualifications:

1. The Laplacian penalty aligns **soft assignments**. It is not equal to hard source-edge retention. A nearly uniform optimum has a small penalty and can yield poor hard assignments after argmax. The column constraints also balance soft mass, not actual hard payload. Report entropy, hard chart sizes and hard source-edge retention.
2. Equation (2) includes training graph information. Its solution cannot be applied to an unseen point by pretending that a prototype softmax is the same optimizer. Distill all training rows into `p_eta(c|h)=softmax(R_eta(h))` using cross entropy `−n⁻¹ΣQ_ic log p_eta(c|h_i)`. Its logit gradient is `(p_eta−Q)/n`. Evaluate the **actual frozen student router** on unseen records. A strong teacher with an unlearnable student is an insertion failure, not a successful atlas.

Prototypes, target masses and edge weights use training data only. Default screen uses `K=16`, natural prototype masses smoothed to `(1−a)π_natural+a/K` with prospectively fixed `a=0.25`; compare `a=0` and a same-capacity `λ=0` assignment as cheap diagnostics. Those settings are architecture choices, not known optima. Equal-mass `a=1` is an explicitly adverse stress control, not the default geometry objective.

## 4. Deterministic membership and coverage

At serving, compute `p_eta(h)`, choose the smallest chart ID among exact argmax ties, and optionally add the second chart if its fixed logit gap is below `δ`. Freeze `δ` using training/calibration payload only, targeting 10% extra memberships; no actual unseen duplication percentage is guaranteed. Each point has at most two memberships. For the primary view `c=owner(q)`, eligible references are

\[
V_c=\{j:c\in M(x_j)\}.
\]

Compute both the query and every eligible reference using **the same** chart function `y_c`; do not concatenate coordinates computed under different owner charts. Two returned charts are two separate views with separately charged payloads. Their distances are not fused.

For full-reference source-neighbor weights `w(q,j)` summing to one,

\[
C(q,c)=\sum_{j\in V_c}w(q,j),\quad
R_B(q,c)=\sum_{j\in V_c}w(q,j)p_B(q,j;c),
\quad1-R_B=(1-C)+(C-R_B).
\]

Local transport cannot recover excluded neighbors. A flow gain at fixed `V_c` must reduce `C−R_B`; a router gain must reduce `1−C` at disclosed payload. The primary root `f0` keeps all references eligible.

Frozen functions provide mathematical batch/order invariance, but numerical implementation must qualify it. Inference uses no batch statistics, no randomness, no adaptive batchwise ODE error controller, no new Sinkhorn solve, and no updated prototypes. A canonical per-row numerical path is the fallback if accelerator kernels change outputs with batch shape. The fallback's actual latency counts. New chart training creates a new atlas version; it cannot silently redefine old coordinates.

**Counterexample to query-time balancing.** The same record has costs `(1,3)` to two charts. A one-record balanced Sinkhorn call returns approximately `(0.5,0.5)` and chooses chart zero by the tie rule. Include another record with costs `(0,4)`, and the first record receives approximately `(0.269,0.731)`, choosing chart one. Freezing the learned pointwise router removes this dependency; calling Sinkhorn separately on each arrival batch does not.

## 5. The discrete flow and its limits

Use six alternating affine coupling layers in 32 dimensions. Split coordinates into `A,B`, each of width 16. A chart embedding `e_c∈R^16` is fixed for the whole named chart:

\[
u_A=z_A,\qquad
u_B=z_B\odot\exp[s_\theta(z_A,e_c)]+t_\theta(z_A,e_c).
\tag{3}
\]

The conditioner is `32→64→32`; its output splits into 16 scales and 16 translations. Use SiLU inside the conditioner, `s=0.2 tanh(s_raw)`, and zero-initialize the final output to start at identity. Alternate masks without permuting the final interpretation of coordinates. The inverse subtracts `t` and multiplies by `exp(−s)`. This follows the coupling construction in [S3]; no density likelihood is required to use its architecture.

Scale clipping prevents extreme diagonal factors, but **does not bound the whole Jacobian condition number**: derivatives of the conditioner can create a large shear. Track directional Jacobian norms and inverse residuals on a fixed training-calibration panel. A global bi-Lipschitz claim requires an actual bound on all relevant derivatives and the supported input domain.

The display objective on a frozen chart roster is

\[
L_{display}=L_{source\text{-}BCE}(\{y_c\})
+\lambda_{move}\mathbb E\|y_c-y_0\|^2/r_c^2
+\lambda_{seam}\mathbb E_{x\in M_c\cap M_{c'}}\|y_c-y_{c'}\|^2/r_{cc'}^2.
\tag{4}
\]

All radii/weights come from training controls. Shared edges appearing in multiple charts have total weight conserved. The same point may have distinct local targets because the API names its chart; no coordinate averaging is imposed. Movement/agreement regularizers are tradeoffs and can erase useful local detail. Initially fit the geometry contrast with `λ_seam=0`, preserving the disagreement measurement; only a separately labeled bounded seam intervention adds it. All non-flow heads receive identical move/seam penalties and pair streams.

## 6. Ambitious continuous transport

A new shared encoder emits `y0∈R^d,h∈R^32`. Form `z0=(y0,h,0)∈R^40`. Train and freeze the encoder/root geometry and router first; then fit

\[
\dot z=v_\theta(z,t,e_c),\quad z(0)=z_0(x),\quad y_c(t)=P_d z(t).
\tag{5}
\]

`v` has shape `(40+16+8)→128→128→40`, where eight fixed Fourier/time features encode `t`. A fixed eight-step RK4 implementation uses 32 vector-field evaluations. The primary loss is (4) at `t=1`, plus a separately varied path-energy penalty `γ∫||v||²dt`; it is trained by differentiating the discretization. This is **not** simulation-free training or a proven optimal-transport solution. Borrowing kinetic regularization from [S6] does not transfer its density endpoint problem or HJB optimality equation to a graph-ranking endpoint objective.

For a genuinely Lipschitz continuous field, exact flow distances obey a Grönwall upper bound `||Φ_t(a)−Φ_t(b)||≤exp(∫L_s ds)||a−b||`; the inverse has a corresponding bound. Finite-step RK4 is a deterministic function, but need not inherit exact invertibility or that bound. Compare 8 versus 16 steps on calibration, report inverse replay and downstream rank sensitivity, and freeze the chosen grid before evaluation. No adaptive time grid may depend on other queried records.

`t` provides a reproducible animation between overview and local chart. It does **not** automatically represent progressively finer semantic scale, and intermediate rankings may be worse than either endpoint. Compare with the exact cheap continuous coupling path below and a linear coordinate interpolation. Different chart IDs retain their measured endpoint seams.

## 7. What flow matching can and cannot supply

For pairs `(z0,z1)` with interpolant `z_t=(1−t)z0+tz1`, the regression optimum is

\[
v^*(z,t)=\mathbb E[z_1-z_0\mid z_t=z].
\tag{6}
\]

The conditional-to-marginal gradient equivalence in [S4,S5] is a statement about probability paths under regularity assumptions. It is not a theorem that each input identity reaches its supplied endpoint. Ordinary minibatch OT is free to permute endpoints, and that permutation can be exactly the semantic error a basemap must avoid. Thus the stock `ExactOptimalTransportConditionalFlowMatcher` re-pairing operation cannot be inserted into supervised record-to-chart training without an explicit identity-preserving target contract.

**Crossing counterexample.** In one dimension give `−1→+1` and `+1→−1`. At `t=.5`, both interpolants equal zero but their velocities are `+2` and `−2`. Squared regression returns zero at that crossing, with conditional variance four. The desired crossing is not the trajectory of a shared regular one-dimensional ODE. The initial and terminal marginal distributions are even identical, so density matching alone admits the identity map while missing both supplied record destinations. Smooth approximations retain the identity-versus-marginal distinction; this discrete example does not purport to satisfy the strictly positive density hypotheses of the FM theorem.

There is an implementable, safer FM extension if continuous transport is worth its cost: train the discrete coupling teacher using source geometry, then regress its **known invertible homotopy**. For one layer define

\[
u_A(\tau)=z_A,\quad u_B(\tau)=z_B e^{\tau s(z_A,c)}+\tau t(z_A,c),\quad 0\le\tau\le1.
\]

It is invertible for every `τ`, and its velocity is analytically `z_B e^{τs}s+t`. Concatenating six layer paths yields an identity-preserving, piecewise smooth path; time-rescale the derivative by six. A student can regress this field at sampled times without integrating during that regression. This is our trajectory-distillation adaptation, not evidence of an optimal coupling. A full-dimensional smoothed neighborhood can be used if one wants the usual density-path theorem; endpoint error on actual unsmoothed records still needs measurement. The teacher's homotopy is also a strong cheaper serving baseline, potentially making the ODE unnecessary.

Conditioning a 2D field on each point's entire fixed `h(x)` is another valid pointwise architecture, but then different records follow different fields: same-field no-crossing/invertibility arguments do not apply to their joint 2D map. Augmenting `(y,h)` while freezing `h` makes `dy/dt=r(h,c)` an ordinary residual network in disguise. Treat this as a control, not a new expressivity theorem.

## 8. Density correction can reverse neighborhoods, even when OT is exact

Take `μ=N(0,diag(100,.01))`, `ν=N(0,I)`, and `T(a,b)=(.1a,10b)`. This symmetric positive definite linear map is a convex gradient and is the quadratic-cost optimal Gaussian transport. It exactly corrects anisotropy and has determinant one. For query `q=(0,0)` and references `a=(1,0)`, `b=(0,.2)`, source distances are `1,.2` but transported distances are `.1,2`: the nearest neighbor reverses. Points in arbitrarily small neighborhoods of these values give the same strict reversal.

Therefore neither a likelihood gain, exact distribution matching, a smaller density discrepancy nor minimum transport cost implies improved source-neighbor ranking. Conversely, density preservation can be a distinct visualization objective [S9]. Equalizing output occupancy and preserving source relative density are different choices; neither is a proxy for B15/B250 utility.

There is also a local asymptotic explanation. For a smooth invertible display postwarp `T` with Jacobian `J`, transformed density is `ρ_T(Ty)=ρ(y)/|det J|`. A small transformed ball of radius `r` pulls back to an ellipsoid whose volume is `V_d r^d/|det J|`; its expected count is approximately `Nρ(y)V_d r^d/|det J|`. The new nearest-neighbor radius adjusts to that count. Expanding a region does not remove its competitors. The determinant controls volume, while `JᵀJ` controls directional neighborhood distortion; fixing the first does not fix the second. Uniform similarity scaling changes no exact distance ranks at all.

## 9. Topology, hard routing, and identifiability

An exact same-dimensional flow preserves ambient topology under its regularity assumptions [S7,S8]. It cannot tear a continuous connected region into disconnected pieces. High-dimensional lifting can allow projected paths to pass one another without intersecting in the retained state, but projection can still introduce overlaps. A source patch with intrinsic dimension greater than `d` cannot have a smooth locally invertible chart into `R^d`; a finite number of charts does not remove that local dimension mismatch. Finite sampled records can nevertheless have distinct coordinates, so this is not a theorem that every finite 2D map has exact collisions or that the current corpus has reached a quality ceiling.

Hard chart selection introduces genuine boundaries. A continuous `p_eta(h)` does not make the argmax continuous. If the leading logit margin is `m` and every pairwise logit difference is `L`-Lipschitz, perturbations smaller than `m/L` preserve the owner; near-zero margins have no such certificate. Compute numerical margin/directional-sensitivity diagnostics, not an unverified global certificate.

A balanced router can actively damage geometry. For a toy graph comprising a 90-vertex clique and a separate 10-vertex clique, any two equally sized 50-vertex charts cut at least `40×50=2000` of the `4050` source edges, or 49.38%. Natural 90/10 assignment cuts none. This is a graph counterexample, not a model of the corpus's 15-NN graph. It proves why payload balance is a constraint with a price, not a geometry objective.

The chart problem has coordinate gauges: rotations/translations of each local map can leave its relational loss unchanged. Frozen overview initialization, move penalty and optional training-only frame fits select a reproducible gauge, not a uniquely correct global chart arrangement. The source relation objective itself may have many minima. Brenier-style uniqueness applies to the specified same-dimensional transport problem under its measure assumptions [S1]; it does not make our joint atlas optimizer identifiable.

## 10. Tiny checks and what they establish

[tiny_checks.py](tiny_checks.py) and [tiny-results.json](tiny-results.json) evaluate the explicit Gaussian reversal, retained-coordinate shear, arrival-batch Sinkhorn failure, crossing conditional variance, clique balance cost, and algebraic parameter/FLOP counts. The run used Python's standard library, one process at nice 19, all required thread caps and an empty CUDA visibility variable; peak RSS was about 11.3 MiB. An initial `python` command failed because that binary was absent; `python3` completed immediately. No corpus, trained head, GPU, training, or protected reserve was accessed.

These checks validate elementary arithmetic and constructions. They establish no basemap quality gain, no optimization success and no statistical prevalence.
