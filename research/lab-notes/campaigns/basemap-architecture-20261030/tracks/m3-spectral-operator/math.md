# M3 mathematics: source-probed spectral fields

This is an original proposed construction. The literature provides ingredients, not a proof that the construction improves basemaps. Bibliographic identifiers S1–S9 refer to the numbered entries in `sources.md`. All graphs below are derived from the already available encoder embeddings. No semantic graph or additional corpus is assumed.

## 1. Finite graph and spectral fields

Let training support be `X ∈ R^{n×768}`. Symmetrize the existing weighted training kNN graph by the frozen rule `W=(A+Aᵀ)/2`, remove self edges, and define `D=diag(W1)`, `P=D^{-1}W`. An isolated node receives an explicit self transition; its fraction and cohort are reported. The source graph's exact weighting and approximation provenance are part of the experiment identity.

For positive-degree nodes, `S=D^{-1/2}WD^{-1/2}` is symmetric, with eigenvalues `μ_l ∈ [-1,1]`. Write `S=U diag(μ) Uᵀ`, `L=I-S`, and `λ_l=1-μ_l ∈ [0,2]`. Then

\[
E_t(P)=e^{t(P-I)}=D^{-1/2}U\operatorname{diag}(e^{-t\lambda_l})U^TD^{1/2}.
\]

The finite-graph heat equation is `∂_t F=(P-I)F`, `F(0)=H`, so `F_t=E_t(P)H`. We do not claim that `L` estimates a manifold Laplacian. S1 requires more assumptions for that interpretation.

`H ∈ R^{n×32}` is a bank of **source-geometric functions**, for example 16 training-fit principal-component coordinates and 16 radial responses to training-only source prototypes. Centers, radii, means, scales and clipping are frozen. Neither record IDs nor arbitrary hash bins enter `H`. Center each column using the training stationary measure `π_i=D_ii/ΣD_jj`; normalize by a frozen nonzero training scale. This removes the single global stationary component on a connected graph; it does not remove every componentwise constant on a disconnected graph.

The minimal signature has four 32-channel fields:

\[
T=[F_8,\ F_1-F_2,\ F_2-F_4,\ F_4-F_8]\in\mathbb R^{n\times128}.
\]

The three difference filters vanish at `λ=0`; together with `F_8`, they sum to `F_1`. They are a multiscale functional dictionary, **not** a complete wavelet frame. Losing information in `H`, truncating a spectrum, or retaining only four bands can destroy positional distinctions. Per-channel target standardization uses training statistics with a scale floor; dividing by arbitrarily tiny band variances would undo the intended stability.

A useful hidden distance is `d_T(i,j)=||T_i-T_j||`. It is not, in general, diffusion distance: S1's full diffusion identity requires a complete appropriately weighted basis. In our proposal the probe bank is a compression that must be evaluated directly against source truth.

## 2. Why this avoids eigenvector gauge labels

For a repeated eigenvalue, replace `U_b` by `U_b Q`, with `QᵀQ=I`. The corresponding contribution to a field is

\[
D^{-1/2}U_b h(\lambda_b)U_b^TD^{1/2}H.
\]

Substituting `U_bQ` leaves it unchanged because `Q Qᵀ=I`. No arbitrary sign or basis labels are regressed. By contrast, independently learned coefficients for individual eigenvectors need not commute with `Q` and can change the field. This is the relevant S8 invariance mechanism.

Exact invariance is not graph stability. A hard rank cutoff that bisects a repeated or nearly repeated eigenspace can still change the selected projector sharply. The minimal target computation therefore uses the full operator through a polynomial, without selecting individual eigenvectors. A low-rank implementation is only admitted after a field-error audit; it must retain whole identified eigenvalue clusters, report the cutoff gap, and retain a polynomial comparator. It cannot claim the full-operator stability bound after silently changing the filter at a hard cutoff.

The same issue applies to a trainable eigenfunction alternative: minimizing weighted Dirichlet energy with an orthogonality constraint identifies a **subspace**, not unique coordinates. A decoder and every saved coefficient must transform with that subspace if its gauge changes. Freezing one basis makes serving deterministic but does not make two training runs geometrically comparable.

## 3. A pointwise out-of-sample operator with no small-eigenvalue division

Conventional Nyström extension of a right eigenfunction `Pψ_l=μ_lψ_l` is

\[
\psi_l(q)=\mu_l^{-1}\sum_i p(q,i)\psi_l(i).
\]

Here `p(q,·)` is a frozen-support row, constructed without any other arrival. Division is unstable as `μ_l→0`; using neighbors' already diffused fields also silently adds a propagation step. S2 gives the kernel-extension framework, while S3 explains why small eigenvalues must be regularized. Neither solves our source-metric utility question.

For our field target, define a different, explicit extension. A query has its own known geometric probe values `H(q)`, and a normalized support-attachment row `p_q`. The support dynamics stay fixed, and the query has no incoming support-to-query transition:

\[
P_+=\begin{bmatrix}P&0\\p_q&0\end{bmatrix},\qquad H_+=\begin{bmatrix}H\\H(q)\end{bmatrix}.
\]

This is a one-way boundary extension, not a newly fitted symmetric graph. For `k≥1`, the query row of `P_+^kH_+` is `p_qP^{k-1}H`. Consequently,

\[
F_t(q)=e^{-t}H(q)+p_qR_t(P)H,
\quad R_t(z)=\frac{e^{-t(1-z)}-e^{-t}}{z},\quad R_t(0)=te^{-t}. \tag{1}
\]

The apparent singularity is removable. Stable scalar evaluation uses `exp(-t)*expm1(t*z)/z` plus the limit near zero. Alternatively, evaluate the positive power series directly:

\[
F_t(q)=e^{-t}H(q)+e^{-t}\sum_{k=1}^{\infty}\frac{t^k}{k!}p_qP^{k-1}H. \tag{2}
\]

Thus the first term uses the query's own **geometric** field, and every diffusion time is matched. The zero-move atom is still present; we have not magically eliminated it. We have changed what information it carries. Replacing `H(q)` with an arbitrary identity code would reintroduce the earlier arbitrary-ID failure.

A useful algebraic replay condition follows. If `p_q=P_i` and `H(q)=H_i`, (2) equals the original training row `F_t(i)` exactly. Averaging already diffused neighbors instead returns `P_iF_t`, which is generally different. This replay check validates the operator formula, not the practical attachment kernel. A fresh query-neighbor rule may differ from the original graph's symmetrized row or missing reciprocal edges; that discrepancy requires its own audit.

For several arrivals, append independent rows and no arrival-to-arrival edges. Equation (1) is identical for each point regardless of batch, order, or other arrival coordinates. Computing query-query neighbors, updating training degrees, or extending a spectral basis on the augmented population would change this serving contract.

`p_q` is needed only for teacher diagnostics or an explicitly disclosed A lookup baseline. The proposed F network predicts `T(q)` from `x_q` and retains no support-search dependency. Its approximation error must be measured rather than assumed away.

## 4. Polynomial computation and cost

Use the common powers `V_k=P^kH` and Poisson coefficients at `t∈{1,2,4,8}`. Four fields share the same sparse matrix multiplications:

```text
V = H
F[t] = exp(-t) * H for each t
for k in 1..K:
    V = P @ V
    F[t] += exp(-t) * t**k / factorial(k) * V for each t
T = concat(F[8], F[1]-F[2], F[2]-F[4], F[4]-F[8])
```

Compute coefficients recursively, not with large factorials. Since `P` is row-stochastic, for each bounded field column the truncation error is at most `||H_col||_∞ Pr[Poisson(t)>K]`. At `t≤8`, `K=32` has a Chernoff upper bound below `4×10^-10`; FP32 accumulation, graph error and feature standardization can dominate it. Verify the implemented error against dense spectral evaluation on a tiny fixture. An eigensolve is not required.

Time is `O(K |E| m + S K n m)` for `m` probes and `S` scales; the sparse term normally dominates. A streamed recurrence needs two `n×m` work arrays plus `S` accumulators. For `m=32,S=4`, this is `24nm` bytes in FP32, or 768 MB at `n=1M`, before graph storage. Final targets are 512 MB at 1M and 2.048 GB at 4M. Graph symmetrization can nearly double the directed edge count. These are future construction costs, not serving costs and not work performed in this research session.

Chebyshev approximation (S4) is an alternative when filters are learned or scales are longer. A scalar uniform error `ε_poly` gives the corresponding symmetric-operator norm error at most `ε_poly`; for random-walk coordinates carry the degree weighting. A low-rank spectral approximation saves work only if its residual on **these fields** is small, not merely because its first few eigenvalues look smooth.

## 5. Stability and limits of the bound

For two row-stochastic support operators on the same indexed support, Duhamel's identity and stochastic-semigroup contraction give

\[
\|E_t(P)-E_t(P')\|_\infty\le t\|P-P'\|_\infty.
\]

Hence, columnwise,

\[
\|E_t(P)H-E_t(P')H'\|_\infty
\le \|H-H'\|_\infty+t\|P-P'\|_\infty\|H'\|_\infty. \tag{3}
\]

For `E_t-E_{2t}`, the simple perturbation bound is `3t||P-P'||_∞`. A sharper bound may be possible, but is unnecessary for the proposed experiment. For symmetric PSD generators `L,L'`, the analogous spectral-norm bound is `||e^{-tL}-e^{-tL'}||_2 ≤ t||L-L'||_2`; the toy checks this version.

These bounds avoid an inverse eigen-gap, but can be vacuous. A few missed critical graph edges can make maximum-row error large; an average ANN-recall statistic does not bound it. Normalization can amplify changes at low-degree points. A new support changes matrix dimension and probe calibration, so (3) alone does not establish population transfer. Coifman's continuum density correction requires assumptions that sparse fixed-k encoder graphs may violate. Apply it only as a new registered graph-weighting intervention, not an automatic theorem-backed repair.

The query extension is continuous in its attachment row and probe values. At time `t`, `R_t(P)` has a nonnegative series and row sum `1-e^{-t}`. Thus, columnwise,

\[
|F_t(q)-F_t'(q)|\le e^{-t}|H(q)-H'(q)|
 +(1-e^{-t})\|p_q-p'_q\|_1\|H\|_\infty
 +(1-e^{-t})\|H-H'\|_\infty
\]

when the support operator is held fixed. A kNN attachment row can itself jump at a distance tie; the bound exposes rather than removes that dependence. The F model may smooth these discontinuities or fit them badly.

## 6. Neural objective, gradients and decoding

Let `b_θ(x)∈R^128` predict standardized `T(x)`, and let `v_η(x)∈R^64` be a direct linear source bypass. Output

\[
y(x)=d_\phi([b_\theta(x),v_\eta(x)])\in\mathbb R^3.
\]

Use the matched source-relation loss `L_src(y_i,y_j)` with exactly the registered positive/negative sampler, kernel and successful-update schedule. Add a uniform-row auxiliary loss

\[
L=L_{src}+\beta\,\frac1{|B_u|}\sum_{i\in B_u}\frac{\|b_\theta(x_i)-\bar T_i\|^2}{128}.
\]

The auxiliary gradient is `2β(b_i−T_i)/(|B_u|128)` through the field head. The map-loss gradient also reaches the field head through the decoder Jacobian. Thus the higher-dimensional fields actually affect display optimization; they are not an unused retrieval code. Uniform auxiliary coverage prevents a small repeated edge endpoint set from masquerading as million-record supervision. Report `β`, gradient-norm ratios and all actual row exposure.

Neither loss is guaranteed to agree with the other. A useful ablation detaches `b` from `L_src` after pretraining; another replaces spectral targets with equally sized raw geometric probes. Those separate a fixed teacher bottleneck, joint representation learning, and generic auxiliary regularization.

If the decoder is `L_d`-Lipschitz and field error is uniformly at most `ε`, output error is at most `δ=L_d ε` with other inputs fixed. Pair distances can change by `2δ`, so a neighbor-versus-nonneighbor distance gap greater than `4δ` is sufficient for ordering preservation. Small average target MSE gives no such uniform guarantee; near ties and rare tails are precisely where this implication fails.

For nearest-centroid routing in a frozen code, an input perturbation of norm `ε` preserves the selected chart if the first-versus-second centroid distance margin exceeds `2ε`. This gives a measured boundary-risk statistic, not a guarantee of neighbor coverage. The router can consistently choose a window that excludes the actual source neighbors.

## 7. Variational eigenfunction alternative, scoped narrowly

A more ambitious teacher-free variant uses `Z_θ∈R^{n×r}` and minimizes

\[
\tfrac12\sum_{ij}W_{ij}\|Z_i-Z_j\|^2
=\operatorname{tr}(Z^T(D-W)Z),\quad Z^TDZ=I,\quad Z^TD1=0.
\]

At an unconstrained-function optimum, Lagrange multipliers give `(D-W)Z=DZΛ`. The network restricts the feasible functions, and empirical minibatch constraints only approximate the global ones. This is the connection to S5. Training uses existing edge endpoints plus a separate uniform Gram-estimation stream; it does not rebuild minibatch-only graphs. Freeze the final whitening matrix before inference.

Build fields from the learned basis and training-probe coefficients, not a decoder on arbitrary eigenvector labels. The coefficient integral uses the full declared support and is charged as training information. This variant must first show heldout field utility and small energy/orthogonality residuals. It is not necessary for the minimal proposal and is not promised within the six-hour M3 portfolio request.

## 8. Falsifying constructions

**Symmetry and probe nullspace.** On a cycle, heat-kernel diagonals are the same at every vertex. Any position representation using only those gauge-invariant structural scalars collapses the cycle. More generally, if an automorphism `J` satisfies `JP=PJ` and `JH=H`, then `JE_t(P)H=E_t(P)H`: automorphic positions get identical fields. For a circle with only even probe functions, `θ` and `−θ` remain indistinguishable at every diffusion time. A finite probe bank can therefore lose geometry even with exact arithmetic and perfect neural fitting. S9 motivates this caution; our proof follows directly from commutation.

**Over-smoothing.** In a connected graph, long-time heat converges to `1πᵀH`; after centering, all fields converge to zero. Between almost disconnected dense clusters, moderate-time fields can retain cluster identity while losing fine ordering within each cluster. A good router does not imply useful within-window coordinates.

**Small eigenvalue extension.** For a mode with `μ≈0`, an error of size `a` in `p_qψ` makes Nyström error `a/μ`. Our divided difference stays finite, but it solves the one-way field extension, not the same eigenfunction-extension problem. A method cannot claim both the classical formula and our stability without acknowledging this change.

**Unseen topology.** Add an unseen bridge population between two training clusters. A frozen F map cannot revise support connectivity; the pointwise field may place each bridge point consistently while failing the new full-population neighborhoods. Adding the bridge to the graph might improve a transductive map but would change the serving contract. Even zero fitted field error cannot decide this case.

**High-dimensional code is not a display theorem.** A 4D hypercube's 16 distinct vertices become eight exact collision pairs after dropping one coordinate. This falsifies the inference “a useful internal code automatically yields a useful 3D output.” It does not prove that every nonlinear 3D mapping of those 16 points collides, nor any universal 3D impossibility claim.

## 9. Tiny CPU witness

`cpu_sketch.py` uses a 64-node synthetic cycle and a 16-vertex hypercube. It imports NumPy only, sets a 512 MiB address-space limit, runs one thread at nice 19 with accelerators hidden, and accesses no corpus data. `cpu_results.json` records:

- Repeated-eigenspace rotation changes the raw basis by 1.045 relative Frobenius norm; operator-response error is `2.22×10^-16`.
- One-way formula versus direct augmented heat series differs by `9.44×10^-16`; fitted-row replay error is `3.33×10^-16`.
- Naively averaging diffused neighbors instead gives replay error `0.0398` on this fixture.
- Cycle heat-diagonal variation and constant-probe field variation are numerical zero; these representations cannot distinguish positions.
- A small edge perturbation changes the heat operator by `0.00545`, below the tested bound `0.01107`.
- The 4D hypercube has 16 unique rows; the chosen 3D projection has eight.

The final run took about 0.004 seconds after imports, used one thread and about 29.3 MiB process peak RSS. The inherited `getrusage` high-water value was misleading in this executor; `/proc/self/status:VmHWM` supplies the process measurement. Initial invocations failed because `python` was absent and system `python3` lacked NumPy; the existing runtime environment was then used without package installation. A repeat with `-S` avoided site startup hooks. These are algebra checks, not trained-model or corpus results.
