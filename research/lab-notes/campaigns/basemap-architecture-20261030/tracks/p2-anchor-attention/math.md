# P2 mathematics: fixed memories and per-point relational attention

Round 1, 2026-10-30. These are proposed constructions and algebraic statements, not corpus results. Row-vector convention is used unless stated otherwise. The bibliography is [sources.md](sources.md).

## 1. The serving contract is stronger than permutation equivariance

For a frozen state Θ, the required global map is fΘ: R^768 → R^d, d∈{2,3}. A named atlas supplies fΘ(x,j) and an immutable membership predicate mΘ(x,j). For any finite arrival sets A,B containing x,

`place(x; A, Θ) = place(x; B, Θ) = fΘ(x)`.

A set-equivariant function only promises F(ΠX)=ΠF(X). It need not satisfy the equality above. For example, one scalar self-attention head with Q=K=V=X gives the old row x=0 an output equal to the batch mean. For X=[0,1] it is 1/2; for X=[0,1,3] it is 4/3. Sorting or eliminating positional encodings does not fix the changed location.

Three valid alternatives have different costs:

1. Fixed learned K,V: ordinary model parameters, O(m) memory per head.
2. Fixed source support S encoded once into M=E(S), followed by y=D(x,M): store M and all required decoder state. Every support used to form M is training exposure. Updating M creates a new map version. If M can be materialized exactly, support search is absent at serving.
3. Per-point tokens T(x) and latents Z(x): each point has its own attention problem. Batch dimension B is never an attended index. This is the ambitious proposal.

Attending to nearest source records found for x instead requires a source index, source vectors or codes, neighbor-search latency, approximation qualifications and an insertion convention. It can be a frozen A contract, but it is not the proposed compact F/A model.

## 2. Fixed key/value attention has exact simpler descriptions

Let q(x)=xWq+bq ∈ R^k, K∈R^(m×k), V∈R^(m×r), b∈R^m and τ>0. Define

`a(x)=softmax(q(x)Kᵀ/τ+b)`, `o(x)=a(x)V`.

**Softmax-MLP equivalence.** The logits equal `x(Wq Kᵀ/τ)+(bq Kᵀ/τ+b)`. This is exactly a linear-softmax-linear neural layer, with a factored logit matrix of rank at most k. Calling K a set of landmarks does not create extra input information. A nonlinear q changes the feature extractor, not this final identity. Unfactorized logits may have more parameters; equalize total trainable state or compare the quality–cost frontier instead of silently giving a baseline m×768 free weights.

**Weighted Gaussian equivalence.** For any q,kj,

`q·kj/τ + bj = -||q-kj||²/(2τ) + ||q||²/(2τ) + ||kj||²/(2τ) + bj`.

The q-only term cancels in softmax. Thus the same weights are obtained by a Gaussian RBF centered at kj, multiplied by positive amplitude `exp(||kj||²/(2τ)+bj)`. A standard equal-amplitude Gaussian is obtained by tying `bj=-||kj||²/(2τ)`. General dot-product attention and equal-amplitude RBF are not identical unless this key-norm term is handled. No second training run is needed to establish the exact equivalent implementation.

Attention logits need not define a symmetric positive-semidefinite kernel on the original input space; the smoother description uses positive affinity weights. This distinction also appears in Tsai et al., §2.2, footnote 2.

**Expressivity implication.** On a bounded fixed-dimensional input domain, this continuous map is also approximable by an ordinary sufficiently large MLP. The scientific question is efficiency, optimization and inductive bias at matched support/work/cost. This proposal makes no general separation from MLPs, RBF networks or sufficiently expressive mixtures of experts.

## 3. Gradients, stability and non-identifiability

For column-vector q and o=Vᵀa, let S(a)=diag(a)−aaᵀ. Then

`Jo,q = (1/τ) Vᵀ S(a) K`.

For upstream gradient g=∂L/∂o,

`∂L/∂sj = aj gᵀ(vj−o)`,

`∂L/∂q = (1/τ) Σj aj [gᵀ(vj−o)] kj`,

`∂L/∂kj = (aj/τ) [gᵀ(vj−o)] q`,

`∂L/∂vj = aj g`.

The query gradient is a weighted value–key cross-covariance. When all values coincide, it is exactly zero. When one attention weight saturates at one, the routing gradient approaches zero; finite-precision underflow can make distinct inputs exactly coincide. At very large τ, all points approach the same mean value. Small τ does not uniformly increase useful gradients: it increases sensitivity near cell boundaries while flattening cell interiors.

Since `||S(a)||₂≤1/2`, fixed finite K,V obey

`Lip(o∘q) ≤ ||V||₂ ||K||₂ Lip(q)/(2τ)`.

This bound is deliberately for fixed keys and values. It does not contradict the non-Lipschitz result for unrestricted dot-product self-attention in Kim et al., Theorem 3.1, where the other tokens also vary without bound. For per-point relational attention, use bounded source inputs, finite frozen parameters and explicit normalization ε; do not claim the same global bound automatically. A finite local Jacobian is not a source-neighborhood guarantee.

Token labels are not identifiable: jointly permuting rows of K,V,b leaves o unchanged. In the factored logits, replacing Wq by WqA and K by KA^(−T) also preserves the map for invertible A. Scale can move between q,K and τ. Therefore attention pictures are not automatically meaningful region explanations. Freeze named chart IDs after training and test source-region coherence independently.

## 4. Minimal architecture

Keep the existing width-1024 residual-bottleneck body G(x)∈R^1024, including its current activations, but replace its last linear output. Let

`q=xWq+bq ∈ R^64`,

`u=G(x)Wu+bu + a(x)V ∈ R^32`,

`y=SiLU(uW1+b1)W2+b2 ∈ R^3`.

K has 128 rows, and V has 128×32 entries. The direct x→q path bypasses a possible all-zero final body activation. This is a bypass hypothesis; a matched x→MLP residual must be allowed the same opportunity. If q were derived only from the already collapsed G(x), attention could not recover the lost variation.

The 32D state is not a useful geometry merely because it has 32 coordinates. With a linear decoder and no independent use, its linear part could be folded away. Here a nonlinear decoder, an explicitly controlled auxiliary relation loss, and later routing make its role testable. Setting the auxiliary weight to zero is an important control.

## 5. Ambitious architecture: relational tokens belonging to one point

The construction uses M=64 trainable anchor codes ck∈R^32 and anchor labels ek∈R^16. Initialize ck from u0 of 64 deterministic, uniformly selected training IDs before the first update; use identical IDs/initial tensors across architecture controls. These IDs already belong to the declared support and their extra initialization exposure is recorded. Thereafter ck are independent trainable parameters, not certified source medoids. No source vectors are required at export. A centroid initialization is a distinct future intervention, not an uncounted default preprocessing step.

The shared stem is `768→256`, followed by two one-linear-layer residual SiLU blocks of width 256. Its initial code is

`u0(x)=h(x)A+bA+xB+bB ∈ R^32`.

For each anchor k form

`rk(x)=[u0(x)−ck, (u0(x)−ck)⊙(u0(x)−ck), ||u0(x)−ck||², ek] ∈ R^81`.

Apply the shared token MLP 81→64→64 to obtain T(x)∈R^(64×64). Start eight learned latent slots L∈R^(8×64). One pre-LN cross-attention block produces Z1(x)=MAB(L,T(x)); one pre-LN self-attention block produces Z2(x)=SAB(Z1(x)). There are two heads of dimension 32. A projection of flattened Z2 gives p(x)∈R^32. The global decoder is 32→128→3.

Each MAB uses Q,K,V,O matrices of shape 64×64, their biases, a 64→128→64 residual FFN and separate affine LayerNorms on query, key/value and FFN input. SAB uses two LayerNorms. No BatchNorm, stochastic dropout at serving, batch statistics or state updates are allowed.

The named-chart decoder constructs `qj=linear([p(x), ej_chart])∈R^64`, reads Z2(x) through another MAB and linearly outputs yj∈R^3. The 16 chart embeddings have width 16. These latents are **per-point activations**, unlike the fixed global latent memory in §1(2). All depend on x through u0∈R^32: the 8×64 expansion cannot recover information already discarded by u0. Its possible benefit is a nonlinear representation of those 32 coordinates, not a claim of 512 independent source dimensions.

Why can this differ from fixed dictionary attention? Token keys and values depend nonlinearly on x; cross-attention routing can depend on relations to several anchors, and the latent SAB introduces interactions between those summaries. For example, whether x is between two prototypes rather than merely close to one can affect its chart coordinate. A linear additive score `vᵀq+wᵀk` followed by a monotone scalar nonlinearity has a fixed key ranking; Brody et al. diagnose that restriction. The proposed joint relation token avoids that particular additive construction. It does not prove greater expressivity than a joint MLP on all relation features, and such a baseline is required.

## 6. Losses, where geometry enters, and optimization assumptions

Use the pinned campaign's actual sampled source-pair labels tij and actual low-dimensional kernel qd, not a generic claim that any BCE is identical to current UMAP. The core trainer provides `umap`, `gcauchy` and historical `legacy_lp`; admission must bind the selected parent kernel, a,b, negative policy and sample stream. For display y and internal p,

`Lglobal = E_(i,j) [−tij log q3(yi,yj)−(1−tij)log(1−q3(yi,yj))]`,

`Lcode = E_(i,j) [−tij log q32(pi,pj)−(1−tij)log(1−q32(pi,pj))]`,

`L = Lglobal + λ Lcode`.

All architecture controls use the same pair events, code width and auxiliary loss. Use the same radial-kernel family in both spaces initially; do not import a t-SNE dimension result as a guarantee for this kernel. Choose one common λ from the reference MLP's training-calibration gradient magnitudes before development outcomes, with a fixed rule (e.g. initial auxiliary gradient norm one quarter of display gradient norm, clipped λ∈[0.01,1]). Freeze that identical value across architectures thereafter. The no-auxiliary arm uses λ=0 and is a separate objective contrast.

For radial q(s)=1/(1+a s^b), s=||yi−yj||²>0,

`∂ℓ/∂s = ab s^(b−1) q(t−q)/(1−q) = b(t−q)/s`.

Multiplying by `2(yi−yj)` gives the display-coordinate force. At s=0 the implementation needs the existing finite-gradient guard. Backpropagation continues through the nonlinear decoder, p and attention. The auxiliary force reaches p directly and can compete with the display force; log their cosine, norms, source-pair validation errors and downstream ranks. Better code relations with worse 3D ranks is a possible surrogate mismatch, not architectural success.

After global training, freeze the encoder, global decoder and p. Fit 16 training-only centers μj in p-space using a fixed registered clustering rule. Assign each record to its nearest two centers, with immutable numeric-ID tie breaking. A requested query chooses its nearest center j; candidates are records for which j is among their nearest two. No occupancy adjustment occurs at serving.

Train chart decoders only on source graph edges whose endpoints share a chart, with within-chart negatives. Weight each duplicated positive edge by the inverse number of common memberships. Report retained and excluded training-edge mass; this does not replace heldout full-source coverage. The encoder is frozen so chart fitting cannot alter routes or the overview. Chart output relations are learned directly, avoiding inconsistent teacher-coordinate averages. A similarity frame Tj is fitted on training support after chart fitting; it is a transition display convention, not a way to manufacture a global metric across charts.

## 7. Counterexamples and impossibilities relevant to the proposal

**Unseen direction.** If q1−q2 is orthogonal to every difference kj−k1, all attention weights coincide. The tiny check uses keys (−1,0),(1,0) and distinct queries (0.2,−9),(0.2,9), giving exactly equal outputs. More anchor tokens can still miss a new direction. A residual path helps only if it retained that direction.

**Convex-hull extrapolation.** A fixed-value head always lies in conv{vj}. A population extending beyond observed support cannot be extrapolated by that head alone. In a sharp memory, every point in a region approaches one prototype. The residual and nonlinear decoder avoid the simplest convex-hull bound on the entire map; neither supplies missing supervision.

**Routing blind spot.** Suppose two source neighbors lie across a routing boundary and neither is assigned to the other's selected chart. Even perfect local coordinates give zero recovery for that source-neighbor mass. Formally, for full-source weights wqj and window V(q), `R_B(q)≤C(q)=Σ_(j∈V(q))wqj`. The identity `1−R_B=(1−C)+(C−R_B)` remains binding.

**Incompatible frames.** If the same row has teacher coordinates (t,0) and (−t,0) under equally weighted contexts, a pointwise squared-error target averages to (0,0). The chart-conditioned decoder can represent both named outputs, but cannot make their average preserve either local geometry. We avoid teacher-coordinate fitting, while still measuring cross-chart motion.

**Dimension.** A continuous projection from an open region of intrinsic dimension above three cannot be globally injective into R³. That does not establish a particular finite-data B15 ceiling, and finite sets can have distinct coordinates in 2D. Internal 32D geometry can change a router or reduce optimization difficulty; it cannot repeal the final distance-space constraint. A named atlas changes the serving contract and candidate population, which must be reported.

**Collapse.** Distinct anchors do not prevent learned equal values, saturated softmax, a collapsed stem, or rank loss through repeated mixing. Residuals, shallow depth and direct input paths are safeguards to test. They are not guarantees against the observed MONET collapse.

## 8. Cost derivation and numerical checks

For a dense a→b affine layer, parameters are ab+b. The minimal 3D model has **3,642,339** trainable parameters and **14,569,356 FP32 bytes**. Its leading multiply-add count is **7,275,264 FLOPs/point**, plus nonlinearities and softmax. The existing body contributes 3,543,296 parameters before its final output.

The ambitious model, including the root and one shared chart decoder, has **499,558** parameters and **1,998,232 FP32 bytes**. Sixteen named charts share the decoder; they do not multiply the entire model by sixteen. A full component breakdown is in [cpu-results.json](cpu-results.json). Frozen routing centers, scales and frame transforms add about 3 KiB; preprocessing and record coordinate caches are additional.

The joint-MLP control replaces the initial latent slots and cross/self blocks (67,584 parameters total) with a shared token 64→8 linear layer and joint 512→64→128→64→512 MLP (83,208 parameters). It retains the same 512→32 code projection, root decoder and chart decoder. Its full total is 515,182 parameters (+3.13%). This control uses the same relation-token input but a learned compression; an uncompressed larger MLP remains a separate cost-frontier alternative. Its processor costs 229,376 leading FLOPs, versus 2,113,536 for the two attention blocks; parameter matching does not match work. The code projection is common to both and excluded from those processor counts.

For cross attention with nq queries, nk keys, width c and FFN width f, the leading count is

`2(2nq+2nk)c² + 4nq nk c + 4nq c f`.

The ambitious root is **4,064,000 FLOPs/point**; root plus one chart is **4,252,800**. Two chart outputs can share decoder K,V projections, costing another 57,728 FLOPs after the first. These are arithmetic counts, not latency predictions: tiny batched matrix operations, launches, layer normalization and memory traffic can dominate.

Activation storage grows O(B(Mc+Sc+HSM+HS²)) for batch B; there is no O(B²) attention matrix. Materialized relation tokens alone use 16 KiB per point, or 16 MiB for B=1024, before training intermediates and gradients. Training optimizer+gradient state is additional, typically about 16 bytes/parameter for FP32 parameters, gradients and two Adam moments, before activations and temporary buffers.

`cpu_checks.py` uses pure Python, one process, nice 19 and the mandated single-thread environment. It performs no fitting. Weighted-RBF equality has max absolute error 1.11e−16; the finite-difference gradient error is 3.80e−11. Row-local query order/membership checks pass exactly. The nullspace and sharp-memory examples collide exactly. The original `python` invocation was unavailable and did not run; `python3` completed immediately. These statements establish only the small implementation's algebra. Real FP32 CPU/GPU export, serialization and canonical-batch parity remain prospective qualification work.
