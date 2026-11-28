# P4 round 2 mathematics: local tables in projected input coordinates

The model and experiment are in [round2-proposal.md](round2-proposal.md). This note establishes structural properties and counterexamples, not source-fidelity outcomes.

## 1. Full input and a separate addressing code

Let x∈R^768 be the canonical source input. The frozen parent returns P(x)∈R^3 and H(x)∈R^768. Training-only fixed affine statistics produce t(x)∈R^1536 from concat(H,x), with strictly positive scale floors. Let Q∈R^(32×1536) have orthonormal rows, fixed before outcomes, and let

```
z = (Q t - mu_z) / sigma_z,
u_j = (2/pi) atan(z_j),
u_p = (u_(2p), u_(2p+1)), p=0,...,15.
```

The displayed residual head receives **all t**, all u and the plane features. Thus z is a lookup address, not the sole information path. If two inputs have identical Q t, the table features agree, but the raw t bypass can still distinguish them. Q necessarily has a nullspace of dimension at least1504; removing the bypass would impose that large additional information loss. The parent itself may be noninjective, so retaining x as well as H matters.

On the real-valued domain,

`J_u,t = diag(2 / (pi*sigma_z,j*(1+z_j²))) Q`.

The bounded arctangent avoids a hard out-of-range clipping rule. Its derivative still becomes small in tails, and finite precision can saturate near±1. The t bypass survives address saturation. It does not make the table branch sensitive to a direction it never receives.

## 2. Bilinear field and its gradients

For one plane/resolution, T∈R^(n×n×4). Map u∈[-1,1]^2 to a=(n−1)(u+1)/2, cell i=floor(a), fractional position xi=a−i. At the upper boundary use i=n−2, xi=1. For each channel,

`g(u)=sum_(b1,b2 in {0,1}) T_(i1+b1,i2+b2) * w_b1(xi1) * w_b2(xi2)`,

where w_0(v)=1−v and w_1(v)=v. Weights are nonnegative and sum to1. The value is continuous across cell boundaries because the same boundary vertices are used. First derivatives generally jump there. No C1 claim follows.

For a table vertex v, `partial g/partial T_v=alpha_v(u)`, with support restricted to the cells incident to v. Inside a cell,

`partial g/partial u1 = (n−1)/2 * [(1−xi2)(T_10−T_00)+xi2(T_11−T_01)]`.

The second coordinate is analogous. A table-gradient update can therefore affect only nearby **projected** locations if the head and other weights are held fixed. Finer resolution narrows those regions but multiplies the coordinate derivative for fixed adjacent-value differences. A bounded output displacement is not a uniform Lipschitz bound.

For scalar linear readout `f(t)=sum_(p,l,c) w_plc g_plc(u_p(t))`, its table-parameter tangent kernel is

`K_table(t,t') = sum_(p,l,c) w_plc² sum_v alpha_plv(u_p(t))*alpha_plv(u_p(t'))`.

This follows directly by taking the inner product of table gradients. It is an **additive projected-overlap kernel**. It vanishes when no vertex is shared in any plane/level; it need not vanish for far-apart full inputs. For a nonlinear head, the readout Jacobian factors vary with t and t'; the exact formula changes, while each individual table derivative retains its local support. Head gradients, Adam moments, weight decay and shared parameters can produce global changes. We do not equate per-point sparse gradients with a wholly local training algorithm.

## 3. What resolution can approximate

Suppose a scalar target plane feature h is C² on a cell of width delta in each coordinate. Sequential one-dimensional interpolation gives

`||h-I_delta h||_infinity <= delta²/8 * (||partial_11 h||_infinity + ||partial_22 h||_infinity)`.

The cross term xy is represented exactly by bilinear interpolation; this bound does not require a mixed-derivative term. It concerns a known smooth feature function, not an observed training loss. With multiple such features and an L-Lipschitz downstream decoder, its output error is at most L times the Euclidean norm of their componentwise interpolation bounds. A tanh displacement readout contributes its cap factor and is 1-Lipschitz before that factor.

This can explain why a fine table plus a small head represents certain residuals efficiently: they must have a compact factorization through these2D projections. It does not say the source-optimal map has that factorization, that training determines its vertex values, or that high-resolution features improve unseen ranks. Arbitrarily high curvature or rare unsampled support destroys the useful bound. A larger full-input dense comparator can learn interactions absent from the chosen plane arrangement.

For an approximate coordinate solution with uniform error epsilon, each pair distance changes by at most2epsilon, and a target neighbor/distractor margin >4epsilon is preserved. Dense populations can make those margins tiny. Better field reconstruction or BCE remains insufficient without displayed source recovery.

## 4. Cost and the dimensional obstruction

Direct D-dimensional multilinear interpolation uses2^D corners per point. Hashing can cap stored entries but not this corner count: D=32 already means4,294,967,296 corners. A full dense grid also stores n^D entries. Reducing to selected planes is a structural restriction, not a computationally free equivalent.

With16 planes,4 levels n=(16,32,64,128),4 features per vertex:

```
resident table parameters = 16*4*(16²+32²+64²+128²) = 1,392,640
active table scalar reads per point = 16*4*4*4 = 1,024
raw FP32 table reads per point = 4,096 bytes before caching effects
```

All-pair planes at32D would use496 planes and43,171,840 table parameters under the same resolutions/features. At768D the pair count is294,528. Our32D address uses16 disjoint pairs after a fixed projection, not all496 pairs. Concatenation permits a nonlinear head to combine them, but does not equal a complete tensor factorization or a dedicated parameter for every joint32D cell.

The output Jacobian always has rank at most3. Greater resident field capacity does not remove a 3D crowding constraint. Its benefit, if any, is different parameter sharing and optimization at a given active-work budget.

## 5. Constructive failures

**Projected collision without source locality.** In a four-dimensional address example, z=(0,0,−100,−100) and z'=(0,0,100,100) share the first2D plane exactly despite distance282.84. Their first-plane kernel term is maximal at a shared vertex. The second plane/full bypass can distinguish them, so this is not a whole-model collision theorem. It defeats the claim that every local table update is local in source space.

**Unseen local coefficient.** Let a vertex's bilinear basis support contain no training endpoint. Two tables differing only there give identical outputs and pair losses on the entire training set, but different outputs at an unseen point in its support. A scalar readout selecting that feature is an allowed subnetwork. Weight decay can choose one arbitrary extension, not infer the missing source relation. This is an information ambiguity for that support/parameterization, not proof that the complete model must fail in every rare region.

**Sampling alias.** On coordinates u_j=j/m, the zero function and sin(pi*m*u) agree at every sample. They differ by1 at u=1/(2m). A Fourier or grid model with enough high-frequency capacity cannot infer which target was intended from those samples alone. Here there is no uniform source-domain sampling lattice or known bandwidth, so “Nyquist resolution” is not a data-derived guarantee for embedding neighborhoods. Keeping raw t avoids a forced periodic address collision; it does not provide missing supervision.

**Multiplicative suppression.** If16 plane feature scalars are all.5, their product is1/65,536; the derivative with respect to one is1/32,768. A zero in two factors can block every factor derivative for that component. Products can localize intersections, but importing that mechanism into many learned embedding planes introduces another optimization issue. This motivates concatenation in the minimum; it does not reject K-Planes' few-plane setting.

**Cap obstruction remains.** With F=P+r0*tanh(T)/sqrt(3), each point moves at most r0 and each coordinate at most r0/sqrt(3). A parent neighbor/distractor inversion gap >4r0 cannot be repaired. The actual box is stricter than the enclosing ball. The round-one clamp/dead-zone and component-cap diagnostics still apply, even though there is no latent loss in this round's head training.

**No automatic semantic scale.** A16-grid and128-grid encode different input-address resolutions. They do not define overview/detail views or source-neighborhood sizes. Zeroing levels after training changes the coordinate function and can destroy ranks. The proposal serves one fully specified endpoint field, not an unqualified continuous zoom hierarchy.

## 6. Synthetic checks and limits

[round2-checks.py](round2-checks.py) verifies table-gradient weights, continuity with a derivative kink, the unsupported-vertex construction, projected coupling, sampling aliasing, second-order interpolation error on a quadratic, parameter/work arithmetic and scalar reorder invariance. [Results](round2-checks.json) show a finite-difference error about1.3e-12 and a fourfold interpolation-error decrease when spacing halves, as expected for the chosen quadratic. This is not trained evidence. The run used one nice19 worker, prescribed single-thread variables, empty CUDA visibility, a10-second limit and256MiB address-space limit; resident high water was about12MiB. No vectors, models, checkpoints or GPU were accessed.
