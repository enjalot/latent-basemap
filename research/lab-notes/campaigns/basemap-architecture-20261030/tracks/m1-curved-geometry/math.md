# Curved hidden geometry: derivations and failure conditions

Round 1, 2026-10-30. These are design calculations, not measurements on either embedding population. The proposal uses ordinary Euclidean display distances. Hyperbolic distances are internal training/routing quantities.

## 1. Spaces, units and actual geometric operations

Write H_c^m for sectional curvature −c, c>0, with Lorentz inner product <u,v>_L=−u_0v_0+Σ_{i=1}^m u_iv_i. Its points satisfy <z,z>_L=−1/c and z_0>0. Use an **orthonormal** tangent coordinate v∈R^m at o=(1/√c,0,…,0), so r=||v|| is an intrinsic distance:

    Exp_o(v) = (cosh(√c r)/√c, sinh(√c r) v/(√c r)).
    d_H(z,w) = acosh(−c <z,w>_L)/√c.

At r=0 use the analytic limit. On the Poincaré ball the same point is tanh(√c r/2) v/(√c r), **including the factor 1/2**. Mixing the coordinate tangent norm with the Riemannian norm silently doubles radius. These formulas follow Ganea et al. §2 and Chami et al. Proposition 3.2; the normalization issue is explicit in Mishne et al. Remark 4.1.

The minimal hidden manifold is M=E^16×H_c^16, intrinsic dimension 32, stored ambient dimension 33 if Lorentz coordinates are materialized. Use

    d_M(z,w)^2 = ||e_z−e_w||² + d_H(h_z,h_w)².

The ambitious manifold is E^32×H_cH^16×S_cS^16: intrinsic dimension 64, materialized ambient dimension 66. A sphere has radius 1/√cS and distance acos(cS <s,t>)/√cS. Factor weights are initially fixed to one; adding weights creates another scale freedom. Factor-wise squared distances add, as in Gu et al. Eq. (1). A product has zero-curvature mixed planes and different curvatures for different tangent-plane directions. It is homogeneous across position: this is **not** an arbitrary spatially varying curvature field.

For a frozen prototype p_j, compute τ_j(z), the coordinates of Log_{p_j}(z) in a frozen orthonormal tangent frame. For the hyperbolic part, let α=−c<p,h>_L and

    Log_p(h) = acosh(α)/sqrt(α²−1) · (h−αp).

The limit at p=h is zero. Parallel transport along the unique origin-to-p geodesic supplies the tangent frame. If u is a tangent vector at p, an explicit transport to q is

    PT_{p→q}(u) = u + c <q,u>_L/(1−c<p,q>_L) · (p+q).

Thus τ_j is obtained by transporting Log_p(h) back to o and dropping its zero time coordinate; no dense 17×16 frame matrix is necessary. Euclidean factors use e−p_E. Spherical factors use their log/transport only inside a safe ball excluding the antipodal cut locus.

## 2. A cancellation that rules out a superficial architecture

If the only curved operations are v→Exp_o(v)→Log_o(·) before an unconstrained Euclidean decoder G, then

    G(Log_o(Exp_o(v))) = G(v).

This is an exact reparameterization, not extra representational capacity. Repeated conjugated linear/nonlinear layers can cancel too; Ganea et al. §3.2 explicitly discusses this composition issue. In our design, curvature reaches the result through **(a)** the hidden pair metric, **(b)** prototype distances that determine named windows, and **(c)** off-origin Log_{p_j} coordinates consumed by a shared local decoder. Each route needs an ablation. The global root decoder consumes v directly, so any root benefit is attributed to hidden supervision/optimization, not a magical dimensional escape.

## 3. What curvature changes locally

For u,v∈T_oH_c, with r=||u||, s=||v|| and angle θ,

    cosh(√c d) = cosh(√c r)cosh(√c s) − sinh(√c r)sinh(√c s)cos θ.

The small-radius expansion is

    d² = ||u−v||² + c/3 · (||u||²||v||²−<u,v>²) + O(c²R⁶),

for r,s≤R in a bounded small-√cR regime. Spherical curvature reverses the sign. Curvature therefore responds to the squared area spanned by the two tangent vectors; it does not merely change radial distance. Collinear pairs have zero leading curvature signal. A learned nonzero c fitted mainly from collinear pairs is poorly identified.

Holding r,s fixed, differentiation gives

    ∂d/∂θ = sinh(√c r)sinh(√c s)sin θ / (√c sinh(√c d)).

For equal radii and θ→0 this tends to sinh(√c r)/√c, versus r in Euclidean geometry. The amplification ratio is sinh(t)/t, t=√c r. It is about 1.042 at t=.5, 1.175 at t=1, 1.813 at t=2, and 6.822 at t=4. Negative curvature can separate angular branches efficiently, but angular encoder errors and gradients are amplified by the same mechanism. There is no free precision gain.

This supports a specific hypothesis: a small number of negative-curvature factors might separate mesoscopic source neighborhoods while a Euclidean factor retains nonhierarchical variation. It does not imply that arbitrary embedding neighborhoods contain branches, or that a source kNN graph's shortest-path curvature equals the source metric's curvature.

## 4. Why bounded local charts are plausible—and limited

Let x,y lie in a hyperbolic geodesic ball B(p,ρ), and write a=Log_p(x), b=Log_p(y) in an orthonormal tangent frame. The radial singular value of DExp is 1; its transverse singular value at radius r is sinh(√c r)/(√c r). The straight tangent segment stays inside the tangent radius-ρ ball. Hadamard expansion and this derivative bound give

    ||a−b|| ≤ d_H(x,y) ≤ [sinh(√cρ)/(√cρ)] ||a−b||.

For a spherical ball with √cρ<π/2, geodesic convexity and the corresponding derivative of Exp give

    [sin(√cρ)/(√cρ)] ||a−b|| ≤ d_S(x,y) ≤ ||a−b||.

For the product, take the smallest lower and largest upper factor bounds. These are **tangent-flattening bounds**, before projection from 32/64 dimensions to display dimension d=2 or 3. They hold only when both points lie inside the specified ball. A Voronoi window can contain arbitrarily distant points; its radius must be measured, and an out-of-radius flag/parent policy must be explicit.

If a chart's relevant tangent differences actually lie in a d-dimensional subspace, a suitable orthonormal linear map preserves their norms, making these bounds useful for the display. For an approximate subspace with residuals r_i, projecting differences loses squared norm ||r_i−r_k||². A nonlinear decoder can improve a particular dataset but does not inherit the preceding bound automatically.

The tension is direct: make ρ very small and the log chart is nearly Euclidean, but many charts/state/boundaries are needed. Make ρ large and curvature-induced angular distortion and numerical sensitivity return. If local intrinsic dimension exceeds 3, shrinking curvature alone does not supply a faithful display.

## 5. Objective and gradients

Use the same registered positive graph edges, edge weights and negative events for matched arms. Let p_ik be the training relation target, q(d)=(1+a d^{2b})^−1, and ℓ=−p log q−(1−p)log(1−q). Then for d>0,

    ∂ℓ/∂d = 2b(p−q)/d.

The gradient on the manifold is (∂ℓ/∂d)∇_z d; away from coincidence ||∇_z d||_g=1. Coordinate gradients additionally inherit the encoder/Exp Jacobians. The proposed training uses Euclidean parameters and backpropagates through the geometry; it is **not** Riemannian SGD on free corpus coordinates. Pure Riemannian convergence guarantees do not apply to the neural nonconvex objective.

Initial objective:

    L = L_root(y0; source pairs) + λ_M L_metric(z; same pairs)
        + λ_norm L_scale(v).

After freezing the encoder, prototypes and assignments, train the chart decoder on direct source relations within declared named windows:

    L_chart = Σ_j E_{(i,k) in W_j} ℓ(||y_j(x_i)−y_j(x_k)||; p_ik).

Overlapping positive edges receive inverse multiplicity weight, and paired arms replay identical pair events on the common-window geometry panel. Do not invent unseen source edges or recompute evaluation truth inside a window. Cross-window positives contribute to the root/hidden losses and to routing exclusion metrics; they are not falsely labeled local negatives.

The scale regularizer is based on training-only running moments, frozen at serving: penalize deviation of each tangent factor's mean squared norm from a declared target, with fixed target units and no learnable temperature. λ_M is chosen using training-only gradient norms, then shared across arms. It is not tuned on development recall. The exact singular-distance guard must match the trainer: d² is smooth at coincidence, but d^{2b} and BCE can still need analytic limits/clamps. Report clamped pair fractions and zero-distance behavior; a finite forward value does not certify a finite backward derivative.

## 6. Curvature, scale and identifiability

For any a>0, let c'=c/a² and v'=av. Then

    d_{c'}(Exp_o^{c'}(v'),Exp_o^{c'}(w')) = a d_c(Exp_o^c(v),Exp_o^c(w)).

With a freely adjustable decoder distance temperature, this can leave predictions identical. Chami et al. Theorem 4.1 states the corresponding link-decoder scaling equivalence. Fixed temperatures, explicit norm targets and bounded c remove the easiest numerical gauge, but learned c remains a model-dependent parameter, not a measured physical curvature of the population.

Other nonidentifiabilities remain: rotations/isometries within factors, factor permutations for equal signatures, and compensating decoder changes. Frame alignment uses only declared training support and is frozen. No evaluation-dependent rotation is allowed to hide seams. Sphere normalization adds another gauge: scaling its raw ambient vector does not alter the point, while its derivative scales as 1/||a||. A norm floor and norm penalty are therefore required in the ambitious variant.

## 7. Numerical stability and a bounded implementation

Poincaré radial distance is r=2atanh(√c||z||)/√c. As t=√c r grows, the coordinate gap to the boundary is approximately 2e^−t. Distinguishing radii at fixed absolute coordinate precision eventually fails. In Lorentz coordinates, both cosh(t) and sinh(t) grow as e^t; inner products subtract terms of order e^{2t}, potentially losing a small distance. Neither model solves the finite-precision problem universally. Mishne et al. §§3–4 analyzes the tradeoff; Sala et al. §3 relates it to tree embedding precision.

A useful stable scalar expression is

    d = 2/√c · asinh(sqrt(sinh²((a−b)/2)
                         + sinh(a)sinh(b) sin²(θ/2))),

where a=√c r and b=√c s. Compute sin²(θ/2)=||u_hat−v_hat||²/4 rather than subtracting nearly equal cosines. This avoids one large cancellation but does not fix bad normalization, angular quantization or arbitrary large radii. Differentiate d² with a coincidence series, not a raw sqrt at zero. At c≈0 use the explicit Euclidean limit/series.

Minimal version bounds c∈[.01,1] and t≤4; the exact c=0 Euclidean control is a separate branch. Use FP32 or FP64 for geometric primitives, never BF16/FP16. Keep the neural body precision matched between arms. A smooth radial cap prevents unbounded t but itself attenuates radial gradients near the cap; report cap occupancy and its interaction with source cohorts. Qualification compares distance, log/exp, transport and gradients against FP64 at coincident, near-coincident, boundary and small-c cases.

The official HGCN `Hyperboloid.sqdist` implementation clamps the acosh argument above one and squared distances at 50. Such safeguards change distances/gradients. They are useful audit examples, not a drop-in scientific implementation for this proposal.

## 8. Routing stability and display counterexamples

For nearest-prototype routing by unsquared distance, let Δ=d(z,p_second)−d(z,p_first). Distances to each fixed prototype are 1-Lipschitz in the intrinsic metric. A perturbation with d(z,z')<Δ/2 cannot change the selected chart. Small Δ marks a genuine route boundary. This does not guarantee that x→z is Lipschitz with a small constant; the angular amplification above can make it large.

**Screen versus hidden distance.** In a one-dimensional diameter of the unit Poincaré disk, q=.9, a=.99 and b=.8 have Euclidean screen distances .09 and .10, so screen ranking prefers a. Hyperbolic distances are 2atanh(.99)−2atanh(.9)≈2.3489 and 2atanh(.9)−2atanh(.8)≈.7472, so intrinsic ranking prefers b. Calling the disk coordinates a faithful Euclidean display would already fail this three-point example. A trained Euclidean decoder or a named local chart must be evaluated directly.

**Display rank bottleneck.** Let a source neighborhood contain an open four-dimensional Euclidean ball. Any differentiable map to R³ has Jacobian rank ≤3, hence a local null direction. It cannot have a strictly positive local lower Lipschitz bound in all directions. Curved 32D internals do not change this rank argument. It is not a theorem about finite-population B15, but it rejects universal local metric preservation.

**No hierarchy to exploit.** In the small flat patch expansion, the added c·area²/3 term systematically expands transverse pairs even if source distances are exactly Euclidean. A sufficiently flexible network may compensate, but the simplest solution is c→0 or use only the Euclidean factor. Curvature is then unnecessary overhead.

**A hyperbolic shell can have entirely Euclidean rankings.** If all records and queries have the same intrinsic radius r, then d_H=2asinh(sinh(√c r)sin(θ/2))/√c. This is strictly increasing in angle θ, just as Euclidean chord distance is. The same-dimensional spherical/Euclidean angular representation has identical nearest-neighbor order on this shell. Radial variation or another task property must matter before curvature can improve these rankings.

**Routing can be good while charts fail.** A router may put each source cluster in a perfect window (coverage one) while every within-cluster geometry is a 10D ball. Improving coarse branch separation leaves local 2D/3D crowding untouched.

**Charts can be good while routing fails.** Two interleaved source neighborhoods may occupy a boundary between prototypes. Even a perfect chart cannot retrieve neighbors excluded from its named window. For every query, 1−R_B=(1−C)+(C−R_B).

**A sphere is not a general cycle solution.** A circle metric, a torus metric, a graph shortest-path cycle and Euclidean points sampled around a ring are different metrics. Gu et al.'s ring-of-trees construction uses an ℓ1 product; it is not a theorem for our ℓ2 Riemannian product or for arbitrary source neighborhoods. A spherical factor can also introduce antipodal nonuniqueness and unstable log charts.

## Primary derivation references

See [sources.md](sources.md) for precise primary links, read sections and scope. The local Jacobian, rank, scale, routing and screen-distance calculations above are our adaptation/derivation; the papers do not establish reusable-basemap improvements.
