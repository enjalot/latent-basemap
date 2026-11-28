# M3 round2 mathematics — a conditional nonlinear memory resolvent

One internal field is computed per input record. The 32 graph nodes are learned network slots, never arriving records. The proposed served function is the **six-step unroll**, not an implicitly converged solution. Equilibrium analysis supplies bounds and diagnostics. No eigensolver, corpus graph extension or inverse solve appears in the forward computation.

## Definition

Let m=32, d=16 and E=m(m−1)/2=496. For each edge (i,j), i<j, let the corresponding row of incidence matrix B have +1 at i and −1 at j. Input-derived forcing F(x)∈[−1,1]^(m×d) and symmetric conductances g(x)∈[0.05,1]^E remain fixed during the six internal updates. The topology and parameter slots are fixed; numerical conductances vary with x. This is not the encoder kNN graph or a new graph dataset.

Set δ=2, λ=2, η=1/3. For an edge difference vector s∈R^16 define

`ρδ(s)=δ²(sqrt(1+||s||²/δ²)−1)`,

`a(s)=(1+||s||²/δ²)^(-1/2)`, `ψδ(s)=a(s)s`.

This radial smooth potential couples the feature channels, preserves rotations of the internal field at fixed g, and uses one reciprocal square root per edge. It behaves quadratically near zero; its gradient norm is at most δ for large differences. No observed noise model is assumed for the learned forcing.

The conditional energy and gradient are

`E_x(Z)=1/2 ||Z−F(x)||_F² + (λ/m) Σ_e g_e(x) ρδ((BZ)_e)`,

`G_x(Z)=Z−F+(λ/m)Bᵀ[g⊙ψδ(BZ)]`.

The actual operator executes

`Z_0=F`,

`Z_(t+1)=(1−η)Z_t+ηF−(ηλ/m)Bᵀ[g⊙ψδ(BZ_t)]`, t=0,…,5.

At the selected constants, start each step with `(2Z+F)/3`, compute s=Z_i−Z_j, and scatter `g_e s/[48 sqrt(1+||s||²/4)]` antisymmetrically. There is no data-dependent stop, warm start or state carried between inputs.

## Unique equilibrium and contraction

For one edge, `Jψ(s)=aI−(a³/δ²)ssᵀ`. Its eigenvalues are a in directions orthogonal to s and a³ along s, all in (0,1]. The full Hessian is

`H=I+(λ/m)(Bᵀ⊗I_d) blockdiag(g_e Jψ(s_e)) (B⊗I_d)`.

For arbitrary slot vectors v_i,

`Σ_(i<j)||v_i−v_j||² = mΣ_i||v_i||²−||Σ_i v_i||² ≤ mΣ_i||v_i||²`.

Since each edge block lies between zero and identity, `I ≼ H ≼ (1+λ)I=3I`. The energy is coercive and 1-strongly convex, so its minimizer Z*(F,g) is unique. The Jacobian of one update is `I−ηH`, symmetric with spectrum in [0,2/3]. Therefore the update is globally κ=2/3-contractive in **Frobenius norm**. This is not an entrywise-max-norm contraction claim: the radial flux has cross-channel derivatives.

For T=6,

`||Z_T−Z*||_F ≤ κ^T ||F−Z*||_F`,

and the a posteriori bound is

`||Z_6−Z*||_F ≤ [κ/(1−κ)]||Z_6−Z_5||_F = 2||Z_6−Z_5||_F`.

No seventh operator evaluation is needed for the latter certificate. Six steps do not automatically imply numerical convergence. A deliberately loose uniform bound using F∈[−1,1]^(32×16) is `2 sqrt(512)(2/3)^6≈3.973` in Frobenius norm, not a small coordinate-error guarantee. The trained and served object remains Z_6 even when the bound is loose.

The descent lemma gives

`E_x(Z_next) ≤ E_x(Z)−η(1−3η/2)||G_x(Z)||_F² = E_x(Z)−(1/6)||G_x(Z)||_F²`.

For numerical energy diagnostics use the equivalent stable expression `ρ(s)=||s||²/(sqrt(1+||s||²/δ²)+1)` to avoid subtracting nearly equal numbers. This is an internal implementation guarantee. E_x contains no source-neighbor truth; its decrease does not establish a useful basemap.

## Maximum principle, conserved means and attention interpretation

Because ψ(s)=a(s)s with 0<a≤1, each channel obeys

`Z_i^+ = ηF_i + [1−η−(ηλ/m)Σ_j g_ij a_ij]Z_i + (ηλ/m)Σ_j g_ij a_ij Z_j`.

The coefficients are nonnegative: the central coefficient is at least 1/48. They sum to one, so each channel stays inside that channel's forcing range. This maximum principle holds even though an infinity-norm Jacobian contraction was not established.

Antisymmetric flux cancels under summation. Starting at F gives **Σ_i Z_(t,i)=Σ_i F_i at every step**. Any decoder using only slot means sees exactly the same features before and after the operator. The proposed decoder must read the flattened field. The identity is an audit fixture and an explicit failure construction for mean-pooling alternatives.

The update is also constrained, input- and state-dependent positive mixing with a forcing skip. It belongs to the broad message-passing/attention family. Its distinguishing bias is a symmetric conservative flux derived from a fixed strongly convex potential, with finite-step contraction. It has no expressivity theorem excluding an attention block or nonlinear MLP. Those alternatives receive the same forcing and gate information.

For a fixed g, rotating all feature channels by any orthogonal matrix Q gives `Z_T(FQ,g)=Z_T(F,g)Q`. This is an operator property. The learned forcing head, componentwise tanh, query-gate branch and outer decoder need not share that rotation symmetry. Simultaneously permuting slots, keys, edge parameters and decoder columns preserves the network, but arbitrary memory-slot reorder alone changes it. No canonical graph eigenbasis or cross-fit coordinate alignment is inferred.

## Gate definition and input sensitivity

Let `q=tanh(W_q h+b_q)∈[−1,1]^32`. Normalize raw key rows by `max(||k_i||₂,10^-6)` so each normalized key has norm at most one. Define

`a_i=tanh(k_iᵀq)`, `θ_e=2 tanh(b_e)`,

`g_ij=0.05+0.95 sigmoid(θ_ij+a_i a_j)`.

Then |a_i|≤1. Keys and θ freeze with the release. g depends on q, not on evolving Z, so one fixed convex energy governs all six steps. Recomputing gates from Z requires a new proof.

For a q-direction dq,

`da_i=(1−a_i²)k_iᵀdq`,

`dg_ij=0.95 σ'(θ_ij+a_i a_j)(a_j da_i+a_i da_j)`.

Thus `||g(q)−g(q')||∞≤0.475||q−q'||₂`. Since `||B||₂=√m` for the complete graph and `||ψ(s_e)||₂≤δ`, the contraction argument gives

`||Z*(F,g)−Z*(F',g')||_F ≤ ||F−F'||_F +(λδ/√m)||g−g'||₂`.

For the finite unroll starting at each forcing, multiply the second term by `(1−κ^T)`. The source-to-F and source-to-q networks can still have large derivatives. This bounds the operator in its own inputs, not the whole source-to-map network.

Differentiating equilibrium stationarity gives

`H dZ* = dF − (λ/m) Bᵀ[ψδ(BZ*)⊙dg]`,

with vectorization understood. At fixed g, `∂Z*/∂F=H^-1` has eigenvalues in [1/3,1]; no forcing direction is annihilated at equilibrium. Input-conditioned g contributes the second term, which can cancel or reverse the forcing derivative. This does not prove injectivity for x↦Z(x), for the finite unroll, or for the final 3D decoder.

## Exact finite-unroll reverse mode

Do not use an equilibrium implicit gradient for a six-step forward. Given incoming adjoint V at Z_(t+1), form edge vectors s=BZ_t and v=BV, with c=ηλ/m. Then

`V_Z = (1−η)V − c Bᵀ[g⊙Jψ(s)v]`,

`V_F += ηV`,

`(V_g)_e += −c <ψδ(s_e),v_e>`.

At the end add the Z_0 adjoint to V_F, because Z_0=F. Accumulate V_g over all six steps and differentiate the shared gate formula. This is reverse-mode differentiation of the actual finite algorithm. It requires no implicit linear solve.

Save seven 32×16 states and one 496-vector of gates: 16,320 FP32 bytes/point. During backward recompute edge differences and radial factors in point chunks of at most 256. One full edge-channel array costs 31,744 bytes/point; retaining it for every step and every endpoint would defeat the intended memory design. Force/gate adjoints, common trunk activations, optimizer state and library workspace are additional.

The reference script finite-differences F and g, then chains through an input-conditioned gate. Maximum derivative discrepancies were about 1.62×10^-10, 1.83×10^-10 and 1.54×10^-11. These standard-library tests do not qualify CUDA scatter sums or the future autodiff implementation.

## What folds and what does not

If g is constant and ψ(s)=s, then

`Z_(t+1)=[I−η(I+(λ/m)L_g)]Z_t+ηF`,

so `Z_T=M_TF` for a fixed matrix polynomial. The next affine decoder layer can absorb M_T exactly. A converged fixed linear resolvent has the same issue. This remains true if F itself came from a nonlinear network.

The chosen radial flux is nonlinear, and g depends on x. The constant-g nonlinear operator is non-additive: the toy gap is 0.01670, while the fixed linear folding check differs by 1.1×10^-16. This establishes a computational difference from affine mixing, not superiority to a nonlinear feedforward model. If g barely varies and edge differences remain small relative to δ, the computation can be nearly a fixed linear filter in practice. Register that as a possible negative mechanism result.

## A stable valid operator reverses source ordering

Use the actual m=32 graph, with one nonzero feature channel: 16 slots forced to +t and 16 to −t. All keys equal `(1,…,1)/√32`, θ=0, and `q(t)=tanh(150(t−0.25))(1,…,1)`. These values obey the allowed parameterization. All conductances become

`g(t)=0.05+0.95 sigmoid(tanh²(√32 tanh(150(t−0.25))))`.

The symmetry reduces equilibrium to `u−t+2g(t)u/sqrt(1+u²)=0` for δ=2. The finite six-step model has the same two-group symmetry. Choose a source query t=0 and references t=0.25 and t=0.27. They can lie on a unit-circle arc, where Euclidean and cosine source order both put 0.25 nearer. A finite upstream network can realize the specified forcing values at these three inputs; decoder weights on the raw bypass and direct q can legally be zero.

The 608→128→3 SiLU decoder can realize `(Z_1,0,0)` exactly using two hidden units, because `SiLU(z)−SiLU(−z)=z`. With that legal readout, the six-step outputs are:

| Source parameter | Conductance | Display coordinate |
|---|---:|---:|
| 0 | 0.744497 | 0 |
| 0.25, source-nearer | 0.525000 | 0.122571 |
| 0.27, source-farther | 0.744496 | 0.108866 |

The farther source reference becomes nearer in the display. The two reference fields' energies strictly decrease; the zero query field is already at equilibrium. The objective is strongly convex, the solver is contractive, states remain bounded, and independent insertion is deterministic. This refutes a geometry guarantee from stable diffusion or energy descent; it does not reject all trained instances.

Other degenerate cases are exact: constant slot forcing makes diffusion identity; mean-only readout makes it invisible; a near-constant graph in the near-linear regime can make it almost foldable. No claim that memory nodes are semantic regions follows from their names or number.

## Synthetic evidence and limits

The [script](round2_cpu_check.py) and [receipt](round2_cpu_check.json) also check maximum principle, sharp contraction, conserved means, fixed-gate channel rotation, an a posteriori error bound, energy decrease, parameter counts and pointwise batch permutation. Sample six-step equilibrium error is 0.002112 in Frobenius norm versus bound 0.006652. All fixtures use at most 32 slots and no corpus or trained model. They establish neither basemap utility nor production numerical parity.
