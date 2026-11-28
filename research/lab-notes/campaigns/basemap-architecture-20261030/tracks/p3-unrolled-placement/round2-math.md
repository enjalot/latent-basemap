# P3 round two mathematics: bounded landmark range-stress updates

2026-10-30. These are derivations for the proposed finite map, not results from fitting a corpus. [Proposal](round2-proposal.md) fixes the experiment and [sources](round2-sources.md) distinguish inherited methods from the present construction.

## 1. State, ranges and the fixed field

The source input x is the canonical normalized 768-vector. Store M=128 training-only source prototypes u_j and learned field locations L_j in R^35. The first 32 state coordinates are ζ, the last three are the displayed y. Use the inherited small residual trunk with 35 outputs v and bounded warm state

`c = 8v / sqrt(64 + ||v||²)`, `s_0=c`.

The internal ζ coordinates already include the fixed hidden-distance normalization: they represent `sqrt(3/32) h`. Thus the hidden pair loss uses `||ζ_i-ζ_j||²`; this convention is shared by both heads.

With ε=.05 and β=.5+1.5 sigmoid(b), define

`d_j² = 2 - 2 clip(<x,u_j>,-1,1)`, `δ_j=sqrt(β² d_j²+ε²)`.

For exact unit inputs d_j² is their squared Euclidean distance. The clipped cosine expression fixes bounded behavior for stored FP32 inputs and yields 0≤d_j²≤4. It is not a source-neighbor search. β is shared across all landmarks and scales, initialized to1 with b=−log2. The source distance clip is differentiated with its ordinary interior derivative and zero outside the interval; exact endpoint derivative is defined as zero. Finite-difference qualification avoids the nondifferentiable endpoints and tests them separately for finite output. At release, the 128 stored vectors and arithmetic, rather than an ANN index or regeneration procedure, define this input feature.

At levels m_l=16,64,128, set

`ω_j^l = .95 softmax_{j≤m_l}(-d_j²/τ_l) + .05/m_l`.

Every level has positive weights summing to1. Temperatures are frozen training-only constants. They do not depend on the evolving state. Locations use the smooth parameterization `L_j = R a_j / sqrt(R²+||a_j||²)`, R=3.9, so their mathematical norms are below3.9. Locations are learned memory parameters paired with source prototypes; no constraint makes them equal to the network's output at u_j.

For one level, with λ=1, r_j=s−L_j and ρ_j=sqrt(||r_j||²+ε²), consider

`E_l(s|x) = λ/2 ||s-c||² + (1/2) Σ_j ω_j^l (ρ_j-δ_j)²`.

The displayed coordinates depend on the entire evolving 35D state through the shared radii and radial directions. This is a nonconvex range-stress field. β rescales source distances globally; it does not recover all local source geometry from128 ranges.

## 2. Explicit majorization and the actual finite computation

Let z be the current state and r_j^0=z−L_j. The augmented Euclidean norm is convex, so

`ρ_j(s) ≥ (r_j^0 · r_j(s) + ε²)/ρ_j(z)`.

Consequently the following quadratic is a global upper bound touching E_l at z:

`Q_l(s|z) = λ/2 ||s-c||² + (1/2) Σ_j ω_j [||r_j(s)||²+ε²+δ_j² - 2δ_j(r_j^0·r_j(s)+ε²)/ρ_j(z)]`.

Its Hessian is `a I`, a=λ+Σω=2. Its unique minimizer is

`T_l(z) = [λc + Σ_j ω_j (L_j + δ_j (z-L_j)/ρ_j(z))] / a`.

The released map takes exactly six damped steps, two per nested level:

`s_(t+1) = (1-η_t)s_t + η_t T_l(s_t)`, `l=floor(t/2)`, `t=0,…,5`;

`η_t=.5+.5 sigmoid(κ_t)`, with κ_t=0 initially, hence η=.75.

For a fixed level and 0≤η≤1,

`E_l(s_next)-E_l(s) ≤ -a η(2-η)/2 ||T_l(s)-s||² ≤ 0`.

This follows by completing the quadratic Q and using E≤Q with equality at s. This is an exact-arithmetic descent statement for the chosen field. A level change changes E, so the three-level schedule has no claimed common Lyapunov function. Even a single-level monotone energy sequence need not monotonically improve training BCE or heldout source ranks.

State magnitude has a useful separate bound. Since `||(s-L)/ρ||≤1`, `||c||≤8`, `||L||≤3.9` and `δ≤sqrt(16+.0025)`,

`||T_l(s)|| ≤ [8+3.9+sqrt(16+.0025)]/2 = 7.950156244 < 8`.

Every finite iterate therefore remains in the radius8 ball. This bound is independent of the current state and level; damping is a convex combination. The floating-point implementation must qualify finite outputs and the slightly relaxed `8+1e-4` radius check, rather than claim exact real-number inequalities from FP32 alone. The .0498 margin is ample relative to ordinary reduction roundoff, but no untested runtime is certified here. Use scaled norms to avoid overflow before normalization, and stop on nonfinite parameters/outputs.

## 3. Jacobian: descent is not contraction

For a fixed x and level define

`B_j = I/ρ_j - r_j r_jᵀ/ρ_j³`.

B_j is positive definite when ε>0, with transverse eigenvalues1/ρ and radial eigenvalue ε²/ρ³. Direct differentiation gives

`∇E = λ(s-c) + Σ_j ω_j(1-δ_j/ρ_j)r_j`,

`H_E = aI - Σ_j ω_j δ_j B_j`,

`D_s T = (1/a) Σ_j ω_j δ_j B_j`,

`J_t = D_s s_next = (1-η_t)I + η_t D_s T`.

Thus `H_E=a(I-D_sT)`. At a strict local minimum of one level, H_E≻0 implies the eigenvalues of D_sT are below1 and gives local contraction. At a stationary saddle with a negative Hessian direction, the corresponding update eigenvalue exceeds1. Damping with any η>0 leaves it above1. The elementary global bound is

`||D_sT||₂ ≤ Σωδ/(a ε) ≤ sqrt(16+.0025)/(.1) ≈ 40.0031`.

The finite map is smooth in c,L,δ and positive weights, apart from the declared source clip/static ball clip; it need not be well-conditioned. A bounded trajectory can have a large input derivative. Six fixed steps remain six even when an internal residual is tiny; residual stopping, line search, best-iterate selection and a batch-wide convergence test would define another model.

The mixed block connecting hidden state to displayed coordinates is

`(J_t)_(y,ζ) = -(η_t/a) Σ_j ω_j δ_j r_(j,y) r_(j,ζ)ᵀ / ρ_j³`.

This3×32 matrix can vanish if the learned field separates those coordinates, even if ζ itself has useful ranks. Its nonzero value or a large singular value establishes a dependency, not a useful dependency. Evaluate the prescribed hidden clamp and rank profiles before crediting hidden evolution.

## 4. Exact finite backward and constraints

Treat positive weights as unconstrained temporarily, with a=λ+Σω. At a fixed current s,

`D_cT = (λ/a)I`,

`D_δj T = (ω_j/a) r_j/ρ_j`,

`D_Lj T = (ω_j/a)(I-δ_j B_j)`,

`D_ωj T = [L_j + δ_j r_j/ρ_j - T]/a`.

For the damped step multiply the c,δ,L,ω partials by η; `D_η s_next=T−s`. Starting with `Dθ s_0=Dθ c`, use the ordinary chain rule through all six steps, including every reinjection of c. Compose the weight derivatives through their softmax/floor, δ through β and source distances, and all L occurrences through the bounded parameterization. No field term is detached because its source location or state initializer is called a “reference.” Only source prototypes, τ and the declared preprocessing are frozen.

For `f_R(v)=Rv/sqrt(R²+||v||²)`,

`Df_R = R[I/q - vvᵀ/q³]`, `q=sqrt(R²+||v||²)`.

This applies to the location parameterization and warm-state squash. It needs no spectral-norm projection or eigenvalue differentiation. Large raw location parameters can still yield small parameter derivatives; monitor raw/effective norms and saturation. The static comparator uses ordinary radius8 Euclidean projection after its residual; take the interior derivative at an exact boundary and identity at zero, with boundary checks separated from finite differences. β and η constraints are scalar sigmoid parameterizations, differentiated normally. Full finite BPTT, with checkpoint recomputation if necessary, is the registered method. An equilibrium/implicit backward would generally give a different derivative and is not authorized by a small forward residual.

## 5. Why this is not the first proposal's fixed moment or ordinary trilateration

The first field's equilibrium depends on `c+Vᵀq`, a fixed35D sufficient statistic, and solves a strongly convex proximal problem. Here δ_j multiplies `(s-L_j)/ρ_j(s)`. The linear functional of δ read at one state can change at later states, including its direction in R^35. There is no generic fixed projection `Vᵀδ` in the update formula that summarizes all possible states. This observation does not prove higher expressive capacity than a static decoder: the final state is still35D, source information still enters through a finite feature vector, and a neural network can approximate a finite smooth composition on a compact set.

One tempting alternative is much easier than its “iterative geometry” description suggests. In exact squared-range trilateration, subtracting the anchor0 equation from anchor j yields

`2(L_j-L_0)ᵀs = ||L_j||²-||L_0||²-δ_j²+δ_0²`.

For fixed weights W, a ridge solution is `(AᵀWA+λI)^(-1)(AᵀWb+λc)`. Fixed A,W make this an affine map of b,c and hence of the squared target ranges. For unit source vectors, differences of squared source ranges are themselves linear in x. Iterating that fixed linear problem would not add a meaningful placement mechanism. Input-dependent weights can change its normal matrix, but that is a different test. The current proposal uses unsquared smoothed range stress and evolving directions; the static64 comparator is still necessary to test whether those operations are worth their sequential cost.

## 6. Constructive failures

**Range fingerprints are incomplete.** If two unit source vectors have equal inner products with all128 u_j, they have identical δ and ω. They then follow the same trajectory whenever c agrees. In768 dimensions a source-prototype span of at most128 leaves a large orthogonal subspace. A good trunk can distinguish some such pairs; neither the field nor source landmark selection guarantees it. Dense high-dimensional distances can also concentrate so that weights are nearly uniform, or calibrated small temperatures can make them sensitive to tiny source perturbations. The .05 uniform floor prevents exact omission, not faithful local coverage.

**A branch with zero residual can be unstable.** Put equal-weight locations at ±a along one axis and let z be a perpendicular coordinate, with c_z=0 and equal target δ. Along the symmetric subspace,

`T_z(z)=δ z / [2 sqrt(a²+z²+ε²)]`.

Zero is a fixed point, yet its damped derivative is `1-η+ηδ/[2sqrt(a²+ε²)]`, exceeding1 when δ>2sqrt(a²+ε²). Nonzero fixed points have magnitude `sqrt((δ/2)²-a²-ε²)`. Reflection selects opposite branches; extra perpendicular dimensions allow further degeneracy. The finite six-step function is continuous, so this does not claim a literal finite-network discontinuity. It shows strong finite amplification and, for a converged branch selector, a potential discontinuity at a basin boundary. “Energy descends” is not a branch-robustness certificate.

**Full-shape, source-valid reversal despite descent.** Use source u_j=e_j for j=0,…,127 and

`Q=e130`, `N=cos(1e-4)e130+sin(1e-4)e131`, `D=cos(2e-4)e130+sin(2e-4)e131`.

All three have d_j²=2 for every prototype, so β=1 gives δ=sqrt(2+.0025) and every level's weights are uniform. In R^35 set each L_j's coordinate32 to alternating−.1,+.1, all other coordinates zero. Choose warm coordinate33 values `.0001, −.00005, .0003` for Q,N,D, with other coordinates zero. A sufficiently expressive common trunk can realize these three warm values; they obey the bounded-state constraint. Source and warm display both initially rank N ahead of D:

| Quantity | Q–N | Q–D |
|---|---:|---:|
| Source Euclidean distance | .0001000000 | .0002000000 |
| Warm display distance | .0001500000 | .0002000000 |
| Display distance after six η=.75 steps | 1.0468422718 | .0765573138 |

All six updates lower every point's field energy, and each level defines the same energy in this construction. Q's E falls .849287268→.510748663. The zero warm state remains an exact zero-residual saddle. Its one-step state gain is4.99638020; after six steps, the derivative with respect to c_z, including c reinjection, is17,016.971. Learned damping in the registered range cannot remove an eigenvalue greater than1. This construction disproves a universal source-fidelity or stability guarantee, not the empirical usefulness of trained landmark fields. It is reproduced by [the synthetic check](round2-check.py).

## 7. Arithmetic and storage

The common trunk has3,579,171 trainables. Field L has4,480 raw scalars, β has1 and η has6: total3,583,658. Static64 has26,083 head parameters plus β: total3,605,255, only0.60265% more than the field. Source prototypes and temperatures add98,307 FP32 values to both. The field's FP32 weights plus those values occupy14,727,860 bytes;128 uint64 source IDs add1,024 audit bytes. Preprocessing/code/configuration bytes remain separately counted.

Per point, the common trunk has7,149,568 dense multiply/add FLOPs and the prototype dots196,608. The field evaluates `2*(16+64+128)=416` displacement/range terms, roughly101,504 additional scalar-vector FLOPs under the saved accounting, plus416 square roots/divisions, state combination,128 source square roots and208 affinity exponentials. The static head has51,968 dense FLOPs plus64 SiLUs and its projection; it gets all three affinity vectors, so their preparation is common. The leading estimates are about7.448M versus7.398M operations, but counting a square root like a multiply or ignoring six kernel boundaries would be misleading. Measure wall time and serving latency.

Naively saving each center displacement for B=16,384 rows takes `B*35*416*4 = 954,204,160` bytes, about.889GiB, before radii, other autograd tensors, trunk and pair-event storage. Actual unique endpoints can differ from B and are logged. Use per-step activation checkpointing and small landmark tiles if needed; count recomputation and peak memory. Inference can stream landmark tiles and retain only current35D state, source ranges and level weights per row. It stores no35×35 state matrices; a full Jacobian is diagnostic-only on128 calibration queries. A dense debug implementation must not become the uncounted serving implementation.

## 8. What the tiny check establishes

[round2-check-results.json](round2-check-results.json) records finite differences for the energy gradient, state Jacobian and a full six-step joint parameter directional derivative, all below1e-8 absolute error; majorizer touching/bounding on a synthetic sample; own-level descent; the radius bound; parameter arithmetic; and the source-valid reversal. It uses synthetic5D/8-landmark algebra plus the explicit35D/128-landmark witness. It does not load a model, source corpus, support graph or saved numerical role. This verifies the algebra and counterexample only. It does not certify a future GPU autograd implementation, canonical serving bytes, training cost, landmark coverage or heldout quality.
