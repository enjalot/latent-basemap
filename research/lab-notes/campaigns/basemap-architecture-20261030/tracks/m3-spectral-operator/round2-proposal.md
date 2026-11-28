# M3 round2 — a conditional nonlinear operator over learned internal memory

**Frozen research proposal, October 30, 2026.** This is a new mechanism, not another band count for round1. Supporting derivations are in [round2-math.md](round2-math.md), primary reading in [round2-sources.md](round2-sources.md), and tiny synthetic checks in [round2_cpu_check.py](round2_cpu_check.py) / [receipt](round2_cpu_check.json). No GPU, corpus array, trained model, source-neighbor rebuild, protected reserve or queue was accessed. First-round artifacts remain historical records.

## The specific hypothesis

A per-point network may benefit from solving a small, learned **consistency problem among its own internal features** before decoding them into 3D. The chosen mechanism performs six nonlinear diffusion steps on 32 learned memory slots. Each input creates its own forcing field and edge conductances on the same fixed slot topology. The steps are part of every forward pass, receive the final map gradient, and cannot generally be absorbed into an affine head.

The advantage, if any, would be an optimization/representation bias: bounded conservative interactions, preserved slot means, and gradual reconciliation of related internal feature vectors. There is no claim that a 32-slot graph is the source manifold or that stable internal dynamics imply source fidelity. A nonlinear MLP or attention block with the same information may match or outperform it. Both are mandatory controls.

The variant is deliberately small and finite. A converged implicit layer would add stopping, backward-solve and numerical-identity questions; a fixed linear resolvent would fold; a corpus graph would reintroduce support attachment and population dependencies. The chosen finite nonlinear operator tests an actual inference computation without those additional hypotheses. It is a finite-dimensional operator, not an application of FNO's function-space universality theorem.

## Literature informs the mechanism, not the promised outcome

[GRAND](https://proceedings.mlr.press/v139/chamberlain21a/chamberlain21a.pdf), §§3–4, connects graph diffusion, attention and numerical integration. [Elastic GNN](https://arxiv.org/pdf/2107.06996), equations (7)–(12), motivates fidelity plus adaptive graph smoothing. Their graphs describe observed data; ours is a learned internal graph rebuilt numerically from each input's gates on a fixed topology. Neither paper establishes unseen 3D placement for encoder vectors.

[monDEQ](https://papers.nips.cc/paper/2020/file/798d1c2813cbdf8bcdb388db0e32d496-Paper.pdf) separates well-posed equilibrium definitions from convergent algorithms and implicit gradients. We use a simpler strongly convex radial energy and differentiate the actual finite unroll. [IGNN](https://proceedings.neurips.cc/paper/2020/file/8b5c8441a8ff8e151b191c53c1842a38-Paper.pdf) shows how equilibrium conditions can be sufficient yet restrictive; its long-range graph argument is not relevant to a complete 32-slot graph, where all slots already interact in one step.

[Set Transformer](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf), equations (6)–(10), supplies a strong learned-attention alternative. We attend only within a point's private slots, never across the arrival batch. [Understanding convolution on graphs via energies](https://arxiv.org/pdf/2206.10991), §§4–5, warns against identifying all useful graph computation with smoothing: attraction/repulsion and frequency amplification depend on the learned dynamics. The present convex operator excludes some of that expressivity by design.

The official [monDEQ solver](https://raw.githubusercontent.com/locuslab/monotone_op_net/master/splitting.py) uses tolerance-controlled iterations with aggregate tensor norms and an equilibrium backward solve. Copying that stopping rule would not establish our pointwise F contract. We specify exactly six steps and an exact finite-unroll reverse pass instead. No official code or checkpoint was executed.

## Concrete model and fixed-memory semantics

Input is the existing canonical 768-vector, with separate OpenAlex DenseOn768 and MONET frozen DINO/PCA768 models. Source preprocessing, family roles and source-truth metric remain unchanged. Upstream encoder/PCA exposure remains inherited; basemap-unseen does not mean encoder-unseen.

Use the current width1024/neck768 residual-bottleneck trunk, excluding its final output head, giving h∈R^1024. It retains the current ReLUs. Produce:

- `F=tanh(reshape(W_F h+b_F)) ∈ R^(32×16)`, a 512-value forcing field;
- `q=tanh(W_q h+b_q) ∈ R^32`, used for graph conditioning and fed directly to the decoder;
- `v=W_skip x+b_skip ∈ R^64`, the same raw-input bypass in every arm.

The 32 memory slots are parameter-indexed feature vectors. Each has a learned 32-vector key k_i, normalized to norm at most one. Each of the 496 undirected edges has one learned raw bias b_ij. Let

`a_i=tanh(k_iᵀq)`, `θ_ij=2 tanh(b_ij)`,

`g_ij(x)=0.05+0.95 sigmoid(θ_ij+a_i a_j)`.

The conditional edge-logit term is a rank-one outer product before the sigmoid; it cannot express arbitrary independent edge changes. The tanh key response bounds this term while avoiding an additional 1/√32 attenuation of already unit-normalized keys. All slots and edges are active for every input; this is not sparse expert routing. No slot stores a training example, corpus identifier, nearest neighbor or external embedding. Memory refers to learned parameters, not a cache of recent inputs. Topology, normalized keys, edge biases, operator constants and all neural weights freeze with the release. Each point starts afresh at F(x).

**Operator O6.** With δ=2, λ=2 and η=1/3, run six simultaneous updates:

```text
Z = F
for step in range(6):
    Znext = (2*Z + F)/3
    for each fixed unordered pair i<j:
        difference = Z[i] - Z[j]                # 16-vector, old state
        radial = rsqrt(1 + dot(difference,difference)/4)
        flux = (g[i,j]/48) * radial * difference
        Znext[i] -= flux
        Znext[j] += flux
    Z = Znext
u = concat(flatten(Z), q, v)                     # 608 values
coordinate = Linear_128_to_3(SiLU(Linear_608_to_128(u)))
```

The pair loop denotes simultaneous accumulation from the old state, not in-place Gauss–Seidel updates. A future implementation must retain that distinction. The graph aggregates **features within one point**, not source neighbors across points. Finite-step inference is F even though it contains a bounded internal optimization procedure.

The common forcing/gate projections expose all 1,024 trunk features before their 512/32 outputs; the decoder also sees q and the raw 64D bypass. There is no early 32D stem through which every useful distinction must pass. This still is a finite bottleneck and can lose information. The bypass changes the specific all-zero-up.ReLU failure route but does not guarantee absence of collisions.

Train all learned components jointly with the current registered direct source-relation map loss. There is no spectral teacher, field MSE, new graph target or energy-minimization auxiliary loss. The energy determines the forward computation; its parameters are learned through the displayed 3D objective. Common added linear weights use Xavier uniform, gain 0.5 for forcing/query heads and 1 otherwise; biases zero, raw edge biases zero, raw keys seeded Gaussian then normalized, LayerNorm scales/offsets 1/0 where applicable. Common modules share initialization across arms; different mixers do not have identical initial functions.

## Mathematical mechanism and its limits

Let B be the fixed incidence matrix and define the radial potential

`ρ(s)=4(sqrt(1+||s||²/4)−1)`.

For each input, O6 performs gradient steps on

`E_x(Z)=1/2||Z−F(x)||_F²+(2/32)Σ_e g_e(x)ρ((BZ)_e)`.

For fixed F,g its Hessian lies between I and 3I. Hence there is one equilibrium, the selected update contracts in Frobenius norm by at most 2/3, and energy decreases. Each coordinate also stays inside its channel's forcing range. Slot sums remain exactly unchanged, so a mean-pooling decoder would make the operator useless. Flattened readout retains the modified contrasts.

The radial flux is rotation-equivariant across its 16 channels at fixed g, while the complete network need not be. There are no graph eigenvectors to align. The slot permutation symmetry is the ordinary joint permutation of parameters and decoder columns, not an assertion of cross-fit semantic slot identities.

At equilibrium the Jacobian satisfies

`H dZ* = dF − (2/32)Bᵀ[ψ(BZ*)⊙dg]`.

For fixed g, H^-1 has eigenvalues in [1/3,1]. When g changes with input, the second term can reverse the forcing's change. The surrounding neural projections and the final 3D decoder remain unconstrained. Stable inner dynamics therefore do not imply an injective or source-faithful map.

The finite-step error certificate is `||Z6−Z*||_F≤2||Z6−Z5||_F`. We report it, but never change the served iteration count per point or call six steps converged without evidence. A larger residual is not itself a map failure: the finite unroll is the model trained by the task.

**Constructive falsifier of the tempting geometry claim.** On the actual 32-slot topology, use 16 forcing values +t and 16 −t, identical allowed keys, and a steep but bounded input gate. At source t={0,0.25,0.27}, the six-step first-slot outputs are {0,0.122571,0.108866}. The source-farther 0.27 point is displayed closer to the query than 0.25. Internal energy falls and all contraction/range conditions hold. The construction can be embedded in a unit-circle source arc, with Euclidean and cosine order agreeing. [The full construction](round2-math.md) identifies the legal gates and decoder; it is not a training result.

If g is constant and radial(s)=1, the six updates reduce to a fixed matrix polynomial acting on F, which folds into the next affine readout. With the nonlinear flux this reduction fails generally, but can hold approximately if fields are small or the decoder ignores modified contrasts. Non-affinity is a useful implementation distinction, not proof of a superior architecture class.

## Strong alternatives with identical available information

All arms have the same trunk, F, q, v, keys, edge biases, final 608→128→3 decoder, source supervision and support. They learn their own copy from matched common initialization. Different learned features after training are an expected consequence of the mixer intervention, not additional data exposure.

**M256, the primary simpler control:** replace O6 by

`Z = F + reshape(W2 SiLU(W1 concat(flatten(F), upper(g))+b1)+b2)`.

The residual MLP has input 1,008, hidden width 256 and output 512. It receives every forcing and edge weight; q and v also remain visible directly at readout. It has 389,888 more parameters than O6, a deliberate 9.2% capacity advantage to avoid a weak comparator. Its active matrix arithmetic is only about 5.5% above O6's counted affine/scalar arithmetic, but avoids most sequential edge operations. Equal parameters, FLOPs and wall time are not claimed.

**A2, the attention control:** two untied pre-LayerNorm attention blocks on the same 32×16 F slots, two heads of width 8, with 16→64→16 SiLU feed-forward layers, residual connections and no dropout. For each head add `log(g_ij)` to its query/key logits, using g_ii=1. Thus the same dynamic graph information is available as a bias; learned directed attention and channel mixing are more flexible than the symmetric conservative operator. LayerNorm is per slot, never across points. Flatten its final tokens into the common decoder. This is a strong alternative computation, not an auxiliary-label control.

Both controls preserve the full F residual path. M256's hidden residual width does not make the entire representation 256D. A2's slot tokens are learned functions of the whole trunk output, not arbitrary chunks of embedding axes. Neither can access other arriving records. Replacing O6 by zero/one steps after fitting is only an intervention on a trained function, not an independently optimized baseline.

## Forward work, state and implementation obligations

The [arithmetic receipt](round2_cpu_check.json) counts biases in parameters. FLOPs count a multiply-add as two. Transcendentals, reductions, bias additions, activation comparisons, memory traffic and launch overhead are separately visible rather than assigned an arbitrary FLOP equivalent.

| Item | O6 | A2 | M256 |
|---|---:|---:|---:|
| Common trainable components | 4,229,971 | 4,229,971 | 4,229,971 |
| Mixer-only extra parameters | 0 | 6,560 | 389,888 |
| Total parameters | **4,229,971** | **4,236,531** | **4,619,859** |
| FP32 weight bytes | 16,919,884 | 16,946,124 | 18,479,436 |
| Common affine FLOPs/point | 8,448,768 | same | same |
| Mixer scalar/matmul FLOPs/point | 300,864 | 524,288 | 778,240 |
| Mixer nonlinear work | 2,976 reciprocal square roots | 4,096 softmax exponentials; 496 gate logs; 4,096 FFN SiLUs; 128 LayerNorm reciprocal square roots | 256 SiLUs |
| Sequential mixer stages | 6 graph updates | 2 attention+FFN blocks | 1 two-affine residual block |

Common work also includes 576 tanh evaluations, 496 sigmoid evaluations, 128 decoder SiLUs, 4,352 trunk ReLUs, 1,536 residual additions and 5,091 affine-bias additions. Gate edge products/scaling add about 2K arithmetic operations; precomputing g/48 adds 496 multiplies for O6. Keys can be normalized and θ transformed once per optimizer update, or once per frozen release, rather than once per point. MONET's inherited 1536×768 PCA matrix is another 4.5 MiB, with its arithmetic and encoder costs outside these head counts.

For an explicit primitive convention, the O6 scalar count is `6×(6Ed+2E+3md)` with E=496, d=16, m=32: differences, squared norms, scale/add, flux and two scatters, plus each forcing update; reciprocal square roots are separate. M256 additionally uses 768 bias and 512 residual additions. A2 additionally uses 46,080 scalar additions/multiplies, 128 softmax reciprocals and 3,968 maximum comparisons under ordinary stable row-softmax and two-pass LayerNorm: 14,464 LayerNorm arithmetic, 9,216 linear bias additions, 2,048 residual additions, 8,192 logit scale/bias operations, 4,096 softmax subtractions, 3,968 softmax-sum additions and 4,096 probability multiplies. The table separately lists its exponentials, logs, SiLUs and reciprocal square roots. Fused kernels can change these implementation counts and memory traffic; they must not be presented as measured device latency.

The 496×16 edge differences are **temporary**, not a new persistent 512D map cache. A naive autodiff implementation retaining six dense edge-channel tapes can waste memory. Use the explicit finite-unroll backward in the math note: save seven 32×16 states and g (16,320 bytes/point), recompute radial factors in point chunks ≤256, accumulate adjoints through the actual six steps. Force/gate/adjoint buffers add roughly 6 KB/point, plus ordinary network activations. At 20K evaluated endpoint rows, these operator tapes and adjoints are roughly 450 MB, before common-network memory. Each edge-channel scratch array for a 256-point chunk is about 8.1 MB. The cost pilot must test the actual deduplication/endpoint count and enforce the full GPU peak, not infer it from weights.

The backward recomputation and scatter operations are charged. No equilibrium implicit-gradient shortcut, hidden factorization or uncounted per-point m×m inverse is permitted. Validate forward and reverse against the small reference, including cross-channel derivatives. Fixed-order deterministic reductions or qualified numerical tolerances are required; mathematical batch independence alone is insufficient for production parity.

All resident components are active for every point. The learned graph parameters occupy only 6,080 bytes already included in weights; int64 edge-index pairs add 7,936 bytes. There is no reference lookup/index beyond the application's ordinary placed-coordinate index. Store only 3D coordinates for large reference tiers: 12 MB/million rows/frame, before IDs and indexes. Caching F, g and all iterates for a million rows would be several GB and is explicitly excluded. Calibration diagnostics stream at most 8,192 rows.

## Serving and navigation contract

`root(canonical_x[B,768], release) -> coordinates[B,3]` freezes preprocessing, all parameters, topology, six-step arithmetic identity and root frame. No other record, arrival order, query batch composition, shared convergence norm or arrival optimization enters it. Tests include singleton, mixed-batch, reordered, reloaded and independently inserted parity. The learned memory graph is inside every point's forward pass; it is not a mutable graph of the served population.

Adding served references leaves this function unchanged but can change crowding, candidate budgets and all rank-based scores. New-source covariate shift changes the distribution of forcing fields and conductances without rebuilding memory. Retraining on a different source population changes the learned operator and requires a new release/frame. There is no source-neighbor attachment step whose identity can change independently of the operator.

This proposal supplies **one global F view**. `memberships(x,release)` returns only `root`; there are no learned chart IDs and the 32 slots must not be called 32 windows. Root-region selection can use the existing spatial index and must name its population revision if content-dependent. There is no new arbitrary-viewport-to-detail selector or chart transition. Higher-dimensional states affect the displayed coordinates through flattened readout, which is the first capability tested. Point-selected named views, finer window resolution and continuous zoom remain unestablished; no atlas work is smuggled into the follow-up.

## Current evidence and what this changes

The [04:06 update](../../evidence/context-update-0406.md) strengthens native 3D as a contextual baseline. Local native3D at clean262,144 improves B15 by +1.948 pp OpenAlex and +3.024 MONET, with B250 +6.808/+5.356; these remain frozen-support layouts. The separate native global-root dimension gains do not establish a local-versus-global winner. OpenAlex small A4M neural 2D→3D at clean6,275,644 changes B250 9.010%→15.514%; at 16M serving references, 3D still has zero-B15 87.109%. Those density/arithmetic scopes differ from clean1M CUDA scoring.

The [navigation contract](../../navigation-contract.md) distinguishes a source-coherent partition from a usable overview window; O6 claims neither from its slots. The earlier 03:36 correction separating neural H0 and native H1 remains in force. Refresh final baselines after the active campaign closes.

Unlike round1, O6 does not propagate arbitrary IDs, distill local coordinates, or predict source-graph spectral targets. There is no fitted-versus-practical-attachment mismatch or teacher search bank. That removes those particular dependencies; it does not remove objective failures, output crowding, source-population shift, or the possibility that a plain MLP uses the same information better. The current loss and 3D display remain the same across arms, and may still squander rich hidden features.

## Bounded discriminator: choose this instead of round1, not in addition

The M3 envelope is a conditional **2-hour screen plus at most 4 additional GPU-stage hours inside the aggregate 48-hour program**. Round1 and round2 screens are alternatives unless the coordinator reallocates the portfolio. This proposal does not enlarge that budget.

Initial question: does O6 improve the native 3D map enough to justify its actual forward/training cost over both same-information controls?

Six fits: O6/A2/M256 × OpenAlex/MONET, A1M support, 100,000 successful updates, matched common initialization and source event policy. Replay actual events where compatible; output-dependent adaptive negatives can diverge and must be disclosed. Record attempted/successful updates, unique endpoint rows/families/positive edges, repeated positive/negative events, per-node forcing/gradient activity, and total known-role exposure union. All memory slots are activated, but activation count is not a distinct-example count. No auxiliary-row stream or teacher labels are added.

Use current registered source objective and optimizer schedule. An unchanged native 3D incumbent supplies utility context, with A4M/support/work differences labeled. O6 versus M256 is the primary mechanism contrast; O6 versus A2 is an indispensable alternate-computation contrast. An operator gain only over a weak/degraded control is not incumbent utility.

Forecast GPU ledger: six fit/projection stages ×0.25 h=1.50 h; cost/numerical/serving qualification 0.20 h; bounded mechanism diagnostics 0.10 h; failure allowance 0.20 h; total 2 h. Diagnostic spend is below the common 15% ceiling. A cost-only pilot on training/calibration inputs must forecast **all six** fits and complete scoring, including backward recomputation. If 100K updates do not fit, reduce the common horizon before inspecting quality or leave the card unadmitted. A short truncated candidate alone is not the comparison.

Separate initial caps: 24 CPU-core hours for compatible-truth validation, exact scoring, source-severity gathers and receipts; 4 GiB new host working memory; 8 GiB GPU peak; 4 GiB new scratch; 2 GiB retained. There is no source-graph construction, teacher generation, support search or new source array copy. Reuse matching existing exact source truth by manifest. If absent, 4,096×1M×768 exhaustive dot products add about 6.291 TFLOPs/source and require a new cost receipt. Full exact 3D scoring still scans 4.096 billion query/reference pairs/model; source-distance excess at the largest budget can read about 41M source rows/model, about 126 GB logically. Those I/O costs are not erased by a cheap operator.

Retain six heads/selected optimizer checkpoints, per-query scores, manifests and streamed coordinates. Avoid every-prefix full coordinate/hidden-state caches. Recheck free-space floors and runtime availability at future admission; the research session reserves no device and deletes nothing.

**Primary utility evaluation:** existing 4,096 development queries, full clean1M references, exact source-top15 and map ranks. Preserve B15/B250/B2000, 0.01%/0.1%/1% full-population budgets, zero fractions, inverse-budget/unreachable tails, source-distance excess, collisions, source/support-distance cohorts, occupancy, and bounded RNX/trustworthiness/continuity. Fitted and unseen diagnostic panels remain separate. Confirmation/predecessor reserves stay sealed.

Planning effect margin: +0.5 pp B15 versus M256, with A2 visible in the same declared contrast family. Harm limits: −1 pp B250/B2000 and +1 pp zero-B15. Report paired query-family intervals conditional on fit/support/reference roles; they do not cover seed or support variance. A cost result can be useful at equivalent quality, using a proposed 20% measured cost margin and explicit geometry non-inferiority, rather than relying on an interval merely crossing zero. Count full placement preprocessing/state and warm singleton/p95/batch throughput.

**Mechanism diagnostics:** on the frozen 8,192-row calibration panel, inspect g variability, slot covariance/rank, radial-factor distribution, gradient/flux activity, preserved means, six-step error certificates and the decoder's response to replacing slot contrasts by zero. These are dependence/implementation diagnostics, not alternate-map source scores. A near-constant gate and near-unit radial factors make a near-linear explanation plausible. No low-energy or low-residual threshold substitutes for map utility.

## One conditional follow-up

If O6 is useful versus both controls and the remaining question is whether **input-conditioned conductances** matter, compare it with O6-static at common Wshort=323,102 successful updates. Static uses `g_ij=0.05+0.95 sigmoid(θ_ij)` but retains the same F, direct q decoder input, v, nonlinear flux and six steps. It therefore removes the gate's conditional coupling without removing q's information from the network. Compute the masked key path for work reporting; its 1,024 key parameters have no gradient in the static arm and are reported as inactive. This control is not an affine operator: nonlinear radial diffusion remains.

For each source, continue the matched O6 screen fit to Wshort and train one static arm from the same original common initialization to Wshort. Count the reused 100K prefix once in resources and as exposure in the descendant; do not claim identical trajectories or new replication. The result tests conditional versus static nonlinear graph computation at the declared horizon. A2/M256 remain short-horizon controls; no deeper strongest-control utility claim is available without reallocating work to them.

Forecast four fit/projection tasks: two O6 continuations ×0.65 h plus two static fits ×0.95 h=3.20 h; qualification/scoring projections 0.40 h; one cause-specific diagnostic/failure allowance 0.40 h; total 4 h. Additional CPU cap 12 core-hours, same host/GPU/scratch/retention ceilings, no new source support. No 4M-density ladder, new seed, 2D output, chart training or equilibrium-solver sweep is promised within this branch. Dense universality remains unresolved.

If the initial outcome instead shows poor optimization, weak intervals or little actual nonlinear activity, this conditional comparison is not automatically spent. The coordinator can stop, or admit one specifically priced repair within the remaining allocation. Missing decisive controls, inadequate exposure and infeasible runtime are attribution-, exposure- or resource-limited outcomes, not family rejections.

## Recommendation between the two M3 mechanisms

For an architecture-focused slot, **prefer round2's initial O6/A2/M256 discriminator over round1's spectral-label study**, conditional on cost qualification. It changes inference computation materially and avoids large teacher/search preparation. Round1 remains the cleaner test of graph-derived auxiliary supervision and has passed its minimal design review; it is a useful alternative if training priors are the priority.

The strongest objection to round2 is that the graph has no independently established semantic geometry. It may be an expensive constrained feature mixer whose stable smoothing suppresses precisely the distinctions a 3D map needs. M256 has the same information with fewer sequential operations, and A2 has more flexible interaction rules at nearly identical parameter count. If either matches the full source-quality profile more cheaply, there is no reason to retain this operator merely because its mathematics is well behaved. A useful negative would establish that result for this fixed 32-slot, six-step recipe, not for every memory graph or nonlinear operator.
