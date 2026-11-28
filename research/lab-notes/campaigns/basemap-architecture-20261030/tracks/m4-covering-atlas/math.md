# M4 mathematical specification, round 1

Status: proposed architecture, not a corpus result. Written independently before viewing other tracks. The words *atlas* and *lift* below name an implementation; they do not assert that the source population is a manifold or a covering space.

## 1. Representation and the serving contract

Let the frozen preprocessor produce x ∈ R^768. Retain the existing overview g₀(x) ∈ R², and learn a separate h(x) ∈ R^32. Let M(x) ⊆ {1,…,K} be a frozen, deterministic membership rule with 1 ≤ |M(x)| ≤ L. A named detail chart is

    y_c(x) = f_c(h(x)) ∈ R^d, d ∈ {2,3}, c ∈ M(x).

The output is the tuple

    A(x) = (g₀(x), {(c, y_c(x)): c ∈ M(x)}, atlas_version).

The discrete c is part of the address. No weighted mean of y_c is a valid coordinate. The same record may have different coordinates in different named charts, but its coordinate in any one chart is persistent. A selected chart c exposes V_c = {j: c ∈ M(x_j)}; ranking uses only Euclidean distances between y_c values. Hidden h distances, path distances, source reranking and minimum distance across sheets are not display distances and are not used for the primary result.

The persistent overview remains contract F. The combined system is contract A. It is not one improved global Euclidean map. Membership and every y_c depend on x and frozen state, never on other requests, arrival order or reference population. Numerical batch parity still needs the actual implementation's qualification.

## 2. Loss and the role of the higher-dimensional code

First train h using the registered source graph and sampled source-neighborhood objective at output dimension 32; then freeze it for the initial chart comparison. It can separate inputs that share g₀ coordinates and supplies the information from which the chart heads generate local coordinates. This is a useful possibility, not a guarantee that h preserves those distinctions. A frozen h bottleneck can also irreversibly lose needed information.

For an eligible training pair i,j, let C_ij = M(x_i) ∩ M(x_j) and m_ij = |C_ij|. Positive pairs with m_ij=0 remain explicitly omitted graph mass; they are not reassigned labels. For m_ij>0 use

    L_rel = E_(i,j,t,w) [ Σ_(c∈C_ij) (w/m_ij) BCE(t, q_c(i,j)) ],
    q_c(i,j) = [1 + a ||y_c(x_i)-y_c(x_j)||^(2b)]^(-1).

The graph, a,b, positive events and chart-eligible negative sampling are identical across the chart arms. Audit the realized effective weights; the equation does not make arbitrary negative samplers equivalent. It prevents overlap duplication from multiplying positive weight. Full-population source truth is used for evaluation even though this training loss only sees co-eligible pairs. A pair-balanced chart sampler needs the corresponding importance weights or becomes a different objective.

Write T_ba:R^d→R^d for a transport from chart a to chart b, defined operationally only on their declared overlap. With frozen radius r_b>0 computed from training initialization,

    e_ba(x) = T_ba(y_a(x)) - y_b(x),
    L_overlap = E_(x,a,b: a,b∈M(x)) ||e_ba(x)||²/r_b²,
    L_triangle = E_(x,a,b,c∈M(x))
                   ||T_cb(T_ba(y_a(x))) - T_ca(y_a(x))||²/r_c².

Use both directions of each overlap loss. A reciprocal flow supplies T_ab=T_ba^(-1) exactly in real arithmetic. This makes an inverse-only loss redundant; it remains a numerical canary. Triangle consistency is evaluated only when the SAME x belongs to all three domains. An arbitrary triangle in the chart adjacency graph is not evidence of a triple intersection.

The candidate is L_rel + λ_o L_overlap + λ_t L_triangle + λ_J L_J. For singular values σ_l of the transition Jacobian, set

    L_J = E_overlap Σ_l [ReLU(log σ_l - log 2)²
                         + ReLU(log 0.5 - log σ_l)²].

Thus [0.5,2] is the initial diagnostic distortion range; the exact flow is invertible outside that range too, but can distort neighbors. Use fixed r_b=max(10⁻³, initial training RMS radius of chart b) and publish those radii. The λ values are selected on training calibration and frozen before development scores. Initial grid: λ_o∈{0.03,0.1}, λ_t=λ_o/4, λ_J=0.001; a single 2,048-update calibration comparison selects the lower λ unless the higher one reduces calibration overlap error by at least 10% without worsening calibration relational loss by 1%. This selection cost and all trials count. This is not a sweep on reported dev quality. Log the unregularized component losses so small λ or scale artifacts cannot be mistaken for a mechanism failure.

For one overlap event, omitting the radius constant,

    ∂L_overlap/∂y_a = 2 J_T(y_a)^T e_ba,
    ∂L_overlap/∂y_b = -2 e_ba.

Thus overlap training can change chart geometry, whereas fitting T after the chart heads freeze cannot change endpoint rankings. The latter is an essential control. A highly flexible T may merely hide incompatible geometry; heldout errors, Jacobian distortion and neighborhood changes must be evaluated together.

## 3. Small invertible transitions

In 2D define a two-shear map

    v₂ = u₂ + s₁(u₁),
    v₁ = u₁ + s₂(v₂),
    T(u) = Q diag(exp(α₁),exp(α₂)) v + t.

Each s is a 1→16→1 tanh MLP, with 49 parameters. Q is a rotation, optionally followed by a fixed reflection chosen on training overlap; the continuous affine part has 5 parameters. Total: 103 parameters per undirected overlap pair. The inverse reverses the affine transformation and subtracts the shears in reverse order. In 3D use three cyclic additive couplings, each predicting one coordinate from the other two with a 2→16→1 network: 3×65 + 9 = 204 parameters. Fix one reflection bit per edge if needed; do not infer orientation from determinant magnitude alone.

Normalize each shear's two weight matrices to spectral norm at most sqrt(0.5), yielding |s'|≤0.5, and constrain exp(α)∈[0.5,2]. Each shear and its inverse have operator-norm upper bound 1.5 by a triangle bound. Hence a crude global bound is Lip(T),Lip(T⁻¹)≤4.5 in 2D and ≤6.75 in 3D. These are loose engineering bounds, not near-isometry. Actual singular values and composed distortion are reported. Spectral normalization changes parameterization, not the parameter count.

One global diffeomorphism has one determinant sign on its connected domain. A chart pair whose disconnected overlap components need different signs cannot be represented by this minimal transition. Record the failure by component. The ambitious model may use separate named component transitions; silently averaging signs is invalid.

## 4. What consistency does and does not imply

For exact coordinate charts φ_a:U_a→R^d, a valid coordinate transition is

    T_ba = φ_b ◦ φ_a⁻¹,
    T_aa = id,
    T_ab ◦ T_ba = id,
    T_cb ◦ T_ba = T_ca on φ_a(U_a∩U_b∩U_c).

These are coordinate identities, not statements of isometry. If charts have different intrinsic dimensions, an invertible R^d transition is the wrong object. Our head maps are not assumed injective, our windows are not proven open manifold domains, and finite overlap tests cannot establish these identities everywhere.

Suppose ||e_ba(x)||≤ε_ba and T_cb is L_cb-Lipschitz on the relevant path. Then at a common point

    ||T_cb(T_ba(y_a))-T_ca(y_a)||
       ≤ L_cb ε_ba + ε_cb + ε_ca.

A chain of m transitions with errors ε_k and Lipschitz constants L_k has endpoint error bounded by Σ_k ε_k ∏_(j>k)L_j, provided every intermediate point stays in the validated domains. Small local errors can amplify. Chaining is never the canonical placement algorithm: recompute the destination f_c(h(x)), or load its cached coordinate. A closed chain at the same point must return that point's coordinate; residual is implementation/model inconsistency.

In a decoder-mediated variant T_ba = E_b D_a, exact reconstruction D_a E_a=id on the data gives the cocycle by cancellation. If D_bE_b differs from identity by at most ε on the actual intermediate decoded points, then

    ||T_cb T_ba(u)-T_ca(u)||
      ≤ Lip(E_c) ε.

Bounds only on training points do not cover those intermediate points. A small average reconstruction error also does not control derivatives or injectivity. The 2026 autoencoder-atlas theory explicitly uses stronger regularity and non-degeneracy hypotheses; our corpus does not certify them. [Paluzo-Hidalgo and Ike, §§3–4](https://arxiv.org/html/2602.22873v1).

## 5. Gauge, holonomy and monodromy must remain distinct

Under fixed coordinate changes G_c,

    y'_c = G_c(y_c),
    T'_ba = G_b ◦ T_ba ◦ G_a⁻¹.

The chart's represented point is unchanged. Euclidean within-chart rankings and squared overlap losses are invariant under per-chart rigid changes when the transforms and translations are carried correctly. They are not invariant under arbitrary nonlinear G_c. General gauge covariance would require transforming the metric, which this Euclidean display contract deliberately does not do. Per-chart uniform scale requires corresponding kernel/radius changes. After a release, the gauges freeze; refitting them would move the user's map.

Tangent transport P_ji between DIFFERENT base points is a different operation. Products around a spatial loop can have nontrivial holonomy due to curvature. In gauge-equivariant networks, local frame changes conjugate that product. It should not in general be regularized to identity. VDM's orthogonal alignments approximate this tangent transport under manifold/sampling assumptions; their success is not a theorem about 2D chart-coordinate transports. [Cohen et al., §§2.1–2.3](https://proceedings.mlr.press/v97/cohen19d/cohen19d.pdf); [Singer and Wu, §2, Eq. 2.5 and Appendix B](https://pmc.ncbi.nlm.nih.gov/articles/PMC3886882/).

A genuine covering p:Ṁ→M has locally constant sheet multiplicity and locally invertible projection. Sheet transitions are permutations σ_ba∈S_m with σ_cb σ_ba=σ_ca on triple overlaps. Continuing a lifted point around a loop in the BASE can return to a different sheet: monodromy. This is not coordinate drift of one fixed lifted point. A branched cover fails the covering condition at branch points. Our overlapping windows usually have variable multiplicity, so they are neither a proven covering nor a proven branched covering.

Example: p(e^{it})=e^{2it} on S¹ has no global continuous section, since 2 deg(s)=1 would be required. Selecting one sheet from a base coordinate needs a cut or additional lift information. A serving system that chooses its sheet from navigation history changes the point's address with the path. M4 instead obtains a deterministic address from x and frozen state, or returns all declared alternatives. Viewer history may choose which named chart to show; it does not redefine any stored location.

Requiring every chart-to-chart transform to factor as G_b G_a⁻¹ would yield zero products on ALL graph cycles and a single common frame wherever the factorization applies. That is a useful rigid-synchronization baseline, but it can erase the very atlas flexibility being tested. We impose only warranted same-point identities, with explicit domains.

## 6. Failure constructions

**Coordinate averaging.** Two equally good local descriptions y and −y have mean zero. Both preserve every Euclidean neighborhood, while their untransported average collapses all points. T_ba=−I makes their overlap error zero without moving either chart. This establishes why raw averaging is not well defined; it does not establish that real teacher conflicts are only gauge conflicts.

**True branching/collision.** Let y_a(t,s)=(t²,s) and y_b(t,s)=(t,s). Points (t,s) and (−t,s) collide in a but differ in b. No deterministic T_ba can satisfy both targets; at |t|=0.5 the equal-weight scalar MSE floor is 0.25. A flow cannot repair information already discarded by f_a. Either change f_a, split the chart/address, or accept the lost detail. A learned sheet tag cannot infer distinctions absent from x or h.

**Perfect consistency and useless geometry.** Let every f_c be constant and every transition identity. All overlap, inverse and triangle errors are zero. Source negatives and non-collapse checks remain necessary; variance constraints alone could merely spread unrelated points.

**Perfect inverse and inconsistent triple.** T_ba=R₉₀, T_cb=R₉₀, T_ca=I are individually invertible but disagree by −u versus u on a common triple. Calling this “curvature” is incorrect: the coordinates refer to the same point.

**Reconstruction does not prove local injectivity.** On S¹ let E(e^{iθ})=exp(i[θ+0.1 sin(20θ)]), and D be the identity inclusion of the circle into R². Reconstruction error is at most 0.1, below reach(S¹)=1, yet the angular derivative reaches −1 and E folds. This cautions against inferring encoder injectivity from a C⁰ reconstruction bound. In the original CAE Theorem 1 proof, the step from two ε-close reconstructions to a contradiction with reach is not a justification of injectivity: it only bounds the two source points' distance by 2ε. We use CAE as an architectural precedent, not that proof step as a guarantee. [Original paper, §3 and Appendix A](https://arxiv.org/pdf/1912.10094).

**High local dimension.** A genuinely 4D open source region cannot be homeomorphically represented by any one 2D or 3D chart. A finite open chart cover does not reduce intrinsic dimension. Finite data can be assigned distinct coordinates without preserving neighborhoods, so absence of exact collisions is insufficient. Extra hidden dimensions and discrete labels do not remove this limitation. Splitting into more cells trades local population against payload/state and cross-boundary coverage.

**Unsupported overlap.** If an overlap is empty in the training sample, its transport is unidentified by overlap loss. If it contains a line in a 2D chart, behavior transverse to that line is unconstrained. With no lower covariance eigenvalue, even rigid alignment can be unstable. A connected graph of chart pairs is not sufficient to identify all transition functions.

## 7. Tiny checks actually run

[tiny_checks.py](tiny_checks.py) uses only Python standard-library arithmetic on 121 synthetic points. [Results](tiny-checks.json): reflected averaging yields one coordinate from 121 distinct coordinates; correct transport has zero error; inverse-flow MSE is 1.58×10⁻³³; batch reordering is exact; the fold's sampled reconstruction maximum is 0.099958 with derivative minimum −1. These are fixtures, not learned-corpus evidence.

The run used nice 19 and all five required no-GPU/thread environment settings, no worker pool, and an explicit 256 MiB address-space limit. `/proc/self/status` recorded 12,244 KiB peak resident memory. `getrusage` inherited a 541,220 KiB launcher high-water value even in a separate 9 MiB Python probe; it is retained but not used as this script's memory measurement. The first command failed because `python` was absent; a first `python3` result is retained separately before the memory-accounting clarification. No training, corpus loading or projection occurred.
