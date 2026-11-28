# P1 mathematical specification and failure constructions

This is a proposed mechanism, not a result on either corpus. Source attributions and reading scope are in [sources.md](sources.md). All learned state below is frozen before heldout reference/query placement.

## 1. Objects and serving contract

Let canonical source input be `x ∈ R^768`, after the already declared preprocessing. The retained overview is `g0(x) ∈ R^2`. A new pointwise encoder gives `z = eθ(x) ∈ R^m`, initially `m=32`; chart count `K=16` is fixed. Define

\[
\ell_c(x)=-\|z-\mu_c\|^2/t+b_c,\quad
p_c(x)=\operatorname{softmax}(\ell(x))_c.
\]

Here `t>0` is fixed from a training-only distance calibration, and prototypes/biases are learned. Comparable root/PCA routers use the same expression in their respective coordinate spaces with their own training-only scale calibration. They do not normalize 2D root points to the unit circle. Deterministic lowest-chart-ID tie breaking defines `a(x)=argmax p_c(x)`. `M_s(x)` is the top-s chart set, with primary `s=1` and a separately reported `s=2` overlap policy. There is no capacity constraint across the current request batch.

For each named chart, `f_c(x)=Dψ(z,e_c) ∈ R^d`, `d∈{2,3}`. The returned location is the pair `(chart_version,c,f_c(x))`. The fixed overview `g0(x)` is separately returned. The API can project a point into a requested chart only if `c ∈ M_s(x)`; otherwise it returns `eligible=false` and the overview. It must not silently substitute a coordinate from another frame. A point is allowed to have different positions in two different named charts.

Candidate membership is `V_c={j:c∈M_s(x_j)}`. For the automatic view, `c=a(x_q)`. Ranking inside a chart uses only `||f_c(x_q)-f_c(x_j)||`; neither source distances nor hidden-code distances rerank results. Loading preplaced chart records changes available records but never coordinates. No concatenation of chart coordinates defines a global metric.

## 2. Geometry learning before routing

For source-positive `(i,j)` and `r` declared negative endpoints `n_1,…,n_r`, one implementable coarse loss is

\[
L_z=-\log\frac{\exp(-\|z_i-z_j\|^2/\tau_z)}{
 \exp(-\|z_i-z_j\|^2/\tau_z)+\sum_{k=1}^r\exp(-\|z_i-z_{n_k}\|^2/\tau_z)}.
\]

Use original source-graph weights to sample positive neighbors, uniformly cycled anchor IDs, and `r=16` uniform training negatives with self/family exclusions. Count accidental graph-positive negatives and freeze the rejection rule. Use a stable log-sum-exp implementation. This is a sampled ranking objective, not a claim to optimize full t-SNE or reproduce every source distance. Modest mean/variance regularization keeps the code numerically scaled; only training statistics are used. It is not batch normalization at inference. The initial learning rate and temperature require calibration before scores.

For candidate score `s_t=-||z_i-z_t||²/τ_z`, the derivative is `∂L_z/∂s_t=P_t-1[t=j]`; chain rule supplies source-directed attractive and contrasting gradients. A collapsed constant code is a stationary possibility because all distance derivatives vanish. Noncollapsed initialization, code covariance/effective-rank telemetry and fitted source-ranking checks are therefore required. A linear final layer and SiLU avoid one observed ReLU-death construction, but do not eliminate all collapse mechanisms.

This code affects the delivered map twice: it retains distinctions for routing that the displayed overview has already merged, and supplies the chart decoder's features. A good code alone is insufficient: a bad router or a distorted local decoder still fails the displayed task. PCA32 and a flat decoder of the same learned code are required controls.

## 3. Routing objective, degeneracies and train/serve gap

After coarse pretraining, initialize prototypes from training-only separated seeds. Optimize

\[
L_R=\mathbb E_{(i,j)\sim E}[-\log(p_i^\top p_j+\epsilon)]
 +\lambda_b\sum_c(\bar p_c-1/K)^2
 +\lambda_h\mathbb E_i H(p_i),
\quad \bar p_c=\mathbb E_{i\sim\text{uniform support}}p_{ic}.
\]

The first term favors source-neighbor coassignment; the second discourages one-chart collapse; the third favors confident assignments. Use training-wide accumulated estimates for load reporting, not only degree-biased positive endpoints. Balance is a soft regularizer; it does not guarantee bounded payload, especially unseen payload.

If `Cij=p_i^T p_j`,

\[
\frac{\partial[-\log(C_{ij}+\epsilon)]}{\partial\ell_{ic}}
=-\frac{p_{ic}(p_{jc}-C_{ij})}{C_{ij}+\epsilon}.
\]

This derivative is checked by finite differences in `tiny_checks.py`. With every `p_i` uniform, the graph gradient vanishes and balance is satisfied. With every `p_i` concentrated on one chart, the graph term is optimized while balance is poor. Thus neither graph agreement nor balance alone solves routing, and a symmetric initialization is unacceptable.

`p_i^T p_j` is the agreement probability of two independently sampled chart identities. It is **not** exact top-1 coverage, still less exact top-1-query/top-2-reference coverage. The soft loss, hardened training coverage, and heldout full-source coverage must all be measured. Learned confidence is not a calibrated quality guarantee. A train/serve discrepancy or an unseen load tail can falsify the router despite a lower soft loss.

## 4. Local geometry objective and event accounting

Freeze `eθ`, router, chart names and memberships in the minimal model. Let `S_c` be the training members of chart c. For each original source edge whose endpoints both lie in `S_c`, sample the chart with probability proportional to a declared chart weight, renormalizing edge multiplicity so overlap does not silently multiply its total positive weight. Use

\[
L_c=\mathbb E_{(i,j)\sim E_c}[-\log q_d(f_c(x_i),f_c(x_j))]
 +\rho\,\mathbb E_{i\sim A_c,\,n\sim U(S_c\setminus\{i\})}
 [-\log(1-q_d(f_c(x_i),f_c(x_n)))],
\]

where `q_d(u,v)=[1+a(||u-v||²+ε)^b]^-1`, with the same frozen `(a,b,ρ)` across chart arms. Normalize positives and negatives separately; log their realized distributions and total weights. The anchor distribution `A_c` is declared explicitly, preferably uniform over positively supervised chart members. For an edge in multiple charts, divide its original weight by the number of containing charts; let `W_c` be the resulting positive mass in chart c and optimize `L_local=Σ_c(W_c/Σ_b W_b)L_c`. This outer weighting preserves total retained edge weights despite per-chart normalization. Any equal-chart reweighting would be a separate declared objective. Cross-chart edges are preserved in `L_z` and `L_R`; the chart objective cannot impose their Euclidean relationships when no view contains both endpoints. Report their missing mass rather than calling all edges locally retained.

In the new maps, within-chart negative populations are part of the intended intervention. They differ from P4's global negative population and cannot be presented as a pure parameter-capacity comparison. Direct source relations replace incompatible coordinate teachers. Initialize 2D decoders toward a training-normalized version of the root to establish a stable starting frame, but remove the coordinate regression objective during geometry fitting. No small residual box restricts useful deformation.

If the chart subgraph is disconnected, relative component placement may be unconstrained by attractions. Negatives and initialization do not certify meaningful coarse placement. Track components, sampled negative exposure and actual source-distance excess. If no positive edges survive for a region, its local placement is unsupported even though the function returns finite coordinates.

## 5. Why teacher averaging is not a remedy

For targets `y_ic` from multiple contexts, the identity

\[
\sum_c w_{ic}\|u_i-y_{ic}\|^2
=W_i\|u_i-\bar y_i\|^2+\sum_cw_{ic}\|y_{ic}-\bar y_i\|^2
\]

shows an irreducible pointwise coordinate target variance. The measured round-2 students were near this component's attainable floor while source recall remained poor. More decoder capacity does not remove the second term.

Explicit construction: two equally good charts of a finite planar grid have coordinates `y_i` and `-y_i`. Their unaligned average collapses every point to zero. A rigid alignment fixes this special case. More generally, take four shared points that one context lays out as a square and another as a thin rectangle: their pairwise-distance ratios disagree, so no rigid motion or uniform scale reconciles them. More flexible warping can agree by distorting neighborhoods; the local-to-global target problem has not disappeared.

Our primary output conditions on c, so it never averages these coordinate targets. If teacher supervision is added later, targets must be unique within each *named* frozen chart and independently evaluated for fitted and unseen utility. Root alignment sets orientation; it does not demonstrate cross-chart distance compatibility.

## 6. Smooth PoU blending: a conditional global option

Suppose all expert outputs `u_c(x)` already use one global frame and approximate a common desired function `f*(x)` on the supports of their nonnegative gates. For `F(x)=Σ_cp_c(x)u_c(x)`, `Σp_c=1`,

\[
\|F(x)-f^*(x)\|\le\sum_cp_c(x)\|u_c(x)-f^*(x)\|.
\]

This elementary PoU bound is useful only after the common target/gauge assumption is established. It cannot prove the existence of a useful global 2D/3D function. Independent chart teachers do not supply that assumption. The original POU approximation work addresses a common function-regression problem; our global embedding problem must establish its own compatibility.

Differentiating gives

\[
J_F=\sum_cp_cJ_{u_c}+\sum_c(u_c-F)(\nabla p_c)^\top.
\]

The second term makes gate variation amplify expert disagreement. If each local Jacobian is bounded by L and each `||u_c-F||≤D`, then `||J_F||≤L+DΣ||∇p_c||`. Low-temperature routing can increase the latter quantity. Soft weights alone neither remove folds nor preserve neighbor order.

Hard top-k followed by renormalization is generally discontinuous where expert identities exchange: an entering/leaving expert can carry a nonzero weight and a different coordinate. Sparse smooth blending requires compact supports that vanish continuously at boundaries and a nonzero normalization denominator, or compatible outputs at every switch. Dense softmax evaluates all K experts. The proposed A contract therefore uses hard named views and reports transitions; it does not market a smooth global mixture. A later F control must train global eligible pairs directly and pay for its gates/experts.

## 7. Frames, transitions and identifiability

Each chart's pairwise objective is invariant to a common translation/rotation/reflection and, if kernel scale is correspondingly changed, a scale change. Fix kernel scale, estimate one similarity transform on training-only chart anchors, then freeze it. Publish scale and reflection flags. Disconnected chart-overlap components have independent gauges. An affine overlap fit with no noncollapse constraint has the trivial zero-map solution; do not use unrestricted affine agreement as evidence of successful stitching.

For transition diagnostics, estimate rigid or similarity maps `T_ab` from shared training IDs. Use disjoint heldout overlap points to measure `||T_ab f_a(x)-f_b(x)||`. At least `d+1` suitably independent anchors are needed to determine a generic d-dimensional affine frame; practical conditioning matters more than a raw count. For 2D-root/3D-chart switching, there is no invertible similarity transform between spaces: use stable-ID correspondence and report the dimensional change.

Cycle residual `||T_ca T_bc T_ab y-y||` diagnoses inconsistent transition estimates. It can vanish for consistently wrong charts, so always pair it with source recall and distortion. Nonlinear transitions between true manifold charts can be legitimate; forcing them to be one global affine metric can erase the very advantage of an atlas.

## 8. Exact coverage decomposition and what higher dimension cannot fix

For full-population source weights `w(q,j)` summing to one, and chart ranking inclusion probability `π_B(q,j)`,

\[
C_q=\sum_{j\in V_{a(q)}}w(q,j),\quad
R_{q,B}=\sum_{j\in V_{a(q)}}w(q,j)\pi_B(q,j),\quad
1-R=(1-C)+(C-R).
\]

Better routing can reduce `1-C`; it does not automatically reduce `C-R`. Better chart geometry cannot recover excluded mass. Larger windows improve an upper bound at a payload cost. This is why comparisons must retain unchanged-root coordinates inside the same V and report payload mean/p95/p99.

Counterexample independent of optimizer: take 65 vertices of a regular simplex in R^64, embedded in the 768D source space. All 64 other points tie, so source-top15 fractional truth gives each weight `1/64`. Any window with eight eligible references has `C=8/64=12.5%`, even with a perfect 64D internal representation. No decoder or hidden dimension can beat that ceiling. For n growing at fixed K and s, balanced membership has roughly `s n/K` records per chart; a fixed atlas does not keep payload bounded.

A topological example addresses a different limitation: a continuous injective map of a 2-sphere into the plane does not exist, whereas multiple 2D charts can represent it locally. Even this does not imply the source population has that topology, nor that each local neighborhood is 2D. If the local intrinsic dimension is 20, a finite set of ordinary open 2D charts cannot turn it into a 2-manifold. Higher-dimensional *routing* can improve localization without removing the remaining display-dimensional obstruction.

## 9. Persistence versus routing stability

After freezing, `x↦(g0(x),p(x),f_c(x))` contains no query-population statistic. This gives mathematical batch/order independence. Exact floating-point equality additionally requires a qualified execution path: no active dropout/BatchNorm, no per-batch expert capacity/drop policies, deterministic chart tie breaking, fixed reduction/kernel choices, and singleton/reorder/mixed-batch/reload checks. If ordinary batched GEMM fails byte parity, a fixed-shape per-record reference kernel is the validity fallback and its latency counts.

Persistence is not perturbation robustness. A hard gate switches whenever the top-two logit margin changes sign. If all logit differences are L-Lipschitz, a point with margin Δ cannot switch under perturbations of norm less than `Δ/L`; near a boundary there is no such useful guarantee. Measure margins and shared-chart recall, not just stable re-evaluation of identical inputs.

## 10. Tiny executable results

`tiny_checks.py` ran in approximately 0.162 s with Python 3, nice 19, all requested thread variables set to one, CUDA hidden, and a 256 MiB address-space cap. An initial `python` invocation failed because that alias is absent; no numerical work ran in that attempt. No package import beyond the standard library was used.

- Gate derivative maximum absolute discrepancy: `1.82e-10`.
- Two 8×8 sheets, separated in source space and overlaid by a deliberately bad 2D overview: at the same 31 eligible nonself records, a 2D quadrant route gives `C=0.72014`, `R15=0.46146`; a route that retains the sheet coordinate gives `C=0.85486`, `R15=0.82986`. Coordinates stay `(u,v)` within each named view. Fractional source/map cutoff ties use the declared independent tie convention, so even the latter has nonzero eligible-missed mass.
- The arbitrary-frame average turns 64 distinct grid coordinates into one. The explicit named-coordinate function passes list reversal exactly.
- Parameter counts are checked in the same script and recorded in `tiny-checks.json`.

These are hand-constructed functions, not learned models, not unseen-generalization evidence, and not evidence for a specific 32D width. They establish possible mechanisms, a derivative, arithmetic, and a failure construction only.
