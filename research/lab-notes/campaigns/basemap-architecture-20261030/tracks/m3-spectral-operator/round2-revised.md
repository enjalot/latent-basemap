# M3 round2 revised — a conditional nonlinear operator over learned internal memory

**Revised research proposal, October 30, 2026.** This replaces the prospective recipe and interpretation of [the frozen original](round2-proposal.md), which remains unchanged. It addresses R2-1–R2-3 in the [independent review](../../reviews/m3-spectral-operator/round2-review.md); [response](round2-response.md) and [scientific recipe](round2-training-recipe.json) bind the repairs. This is a new mechanism, not another band count for round1. Supporting derivations are in [round2-math.md](round2-math.md), primary reading in [round2-sources.md](round2-sources.md), and tiny synthetic checks in [round2_cpu_check.py](round2_cpu_check.py) / [receipt](round2_cpu_check.json). No GPU, corpus array, trained model, source-neighbor rebuild, protected reserve or queue was accessed. First-round artifacts remain historical records.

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

The conditional edge-logit term is a rank-one outer product before the sigmoid; it cannot express arbitrary independent edge changes. It also obeys g(q)=g(−q), so the gates alone lose that sign distinction even though direct q reaches the decoder. The tanh key response bounds this term while avoiding an additional 1/√32 attenuation of already unit-normalized keys. All slots and edges are active for every input; this is not sparse expert routing. No slot stores a training example, corpus identifier, nearest neighbor or external embedding. Memory refers to learned parameters, not a cache of recent inputs. Topology, normalized keys, edge biases, operator constants and all neural weights freeze with the release. Each point starts afresh at F(x).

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

Train all learned components jointly with the exact source-relation map objective specified below and in the frozen scientific recipe. There is no spectral teacher, field MSE, new graph target or energy-minimization auxiliary loss. The energy determines the forward computation; its parameters are learned through the displayed 3D objective. Common added linear weights use Xavier uniform, gain 0.5 for forcing/query heads and 1 otherwise; biases zero, raw edge biases zero, raw keys seeded Gaussian then normalized, LayerNorm scales/offsets 1/0 where applicable. Common modules share initialization across arms; different mixers do not have identical initial functions.

## Frozen scientific recipe and continuation clock

[round2-training-recipe.json](round2-training-recipe.json) is the normative prospective configuration. It records source/role/graph bindings copied from existing JSON metadata, all 68 resolved constructor defaults, explicit overrides, the optimizer, sampler and numerical policy, and hashes of the read-only implementations. It is a scientific specification requiring a qualified custom-model adapter, not a claim that an existing runner can instantiate O6. No constructor default, environment variable or later “current recipe” may override it silently. The [revision manifest](round2-revision-manifest.json) hashes this configuration. Referenced corpus arrays and checkpoints were not opened or rehashed in this research session.

The historical recipe anchor is `UC-U2-capacity-support-v1`, SHA256 `78ec53ee7c9e25126e34bf4d02f6f9780d166fffeda81f5805e108f2a1f7ddb0`. Its `controlled_config(..., target_updates=650874)` and successful-update rank policy establish the source objective and clock. We use new model initialization, 3D output and the explicit precision/implementation overrides below. Historical native heads remain contextual baselines, not newly matched controls.

| Binding | OpenAlex | MONET |
|---|---|---|
| Source/role manifest | `data/openalex/roles.json`, SHA `9b886dbaf918d488efd635d29b7054332c10da19606b5d66d41d4d65010d018c` | `data/monet/roles.json`, SHA `e120ad9b9e0a46366509c0ddd501f83651a5ae25f92ba9e9ec475a84c70a8135` |
| Training role | Existing `train_A_1000000`: 1,000,000 rows, 999,860 complete families | Existing `train_A_1000000`: 1,000,000 rows, 999,976 complete families |
| Existing graph | `openalex-A-1000000`; 24,197,696 directed fuzzy edges | `monet-A-1000000-v3`; 25,183,998 directed fuzzy edges |
| Frozen edge-array SHA from metadata | `a20a66a0911703f12d0585fdb4e70a9c7c23fef3989596593619f11bca80d7fb` | `0df1e773635e49268c5d17bf8690735311f3a784bec3cde7a5fe0a4f40714125` |
| Diagnostics/evaluation | First 8,192 calibration entries for mechanism diagnostics; all 4,096 dev entries; first 1,000,000 entries of the frozen clean-reference order | Same role rule, separately bound identities |

The role paths above are relative to `/data2/latent-basemap-research/universality-capacity-20261028/`; graph directories are under `/data/latent-basemap/sandbox/universality-capacity-20261028/graphs/`. The JSON carries absolute paths, source-manifest identities, ordered selector/ID hashes, graph manifests and the historical normalized-input digests. The existing graph supplies training edges only; no new graph is constructed. Calibration receives no gradients. Confirmation and predecessor reserves remain closed. Full-role identity verification is required at future admission, including an exact compatible source-truth manifest; this review does not certify currently archived array availability.

| Scientific item | Exact rule for every initial arm and the conditional follow-up |
|---|---|
| Input | Inherited OpenAlex DenseOn768 or byte-verified MONET frozen DINO/PCA768 representation; FP32 L2 normalization, then the same deterministic FP16 roundtrip at the neural boundary during training and placement. No fitted normalization, changed PCA or feature augmentation. Canonical source truth retains its registered source metric. |
| Model start | Fresh seed-42 initialization; no pretrained basemap checkpoint. Width 1,024, neck 768, two residual neck blocks; common F/q/v/decoder and the defined mixer. Common parameter tensors must hash identically across arms. |
| Pair batch | 16,384 nominal pairs: 1,638 positives and 14,746 negatives. Short final positive chunks of a graph pass are kept, with 14,746 negatives; actual counts are recorded. No gradient accumulation or batch reduction. |
| Positive events | Uniform permutation of the existing directed-edge list without replacement per graph pass; binary target 1; no membership-weighted sampling, edge filtering or new positive construction. Fuzzy graph weights are not targets in this recipe. |
| Negative events | Uniform support-row anchors, independent rank offsets of magnitude uniformly drawn from integers 1…250,000 and equiprobable signs, modulo N. Target 0. No neighbor rejection, grouping, injection or family filtering beyond the inherited support role. |
| Rank refresh | At u=0 and every 29,813 successful updates. Project the current 3D model along a standard-normal unit direction from isolated seed `271028+refresh_ordinal`. Decode in 4,096-point chunks. Stable ascending sort with support-row index breaking projection ties. This bounded chunk/tie rule is an explicit override of the historical implementation. |
| Endpoint handling | Reuse each unique endpoint's forward result within the batch, then gather back to the full pair list. Every loss and batch statistic preserves pair/endpoint multiplicity. No dropout or BatchNorm. Set `ENDPOINT_REUSE=1`, `GROUPED_NEGATIVES=0`, `PER_BATCH_EDGE_THRESHOLD=400000000`; the bound graphs stay on the without-replacement path. |
| Map kernel | `Q=1/(1+1.9328*(||y_i−y_j||²)^0.7905)`, 3D Euclidean distance, FP32. Use the bound zero-distance derivative guard and probability clamp `[1e-7,1−1e-7]`; no local source-scale normalization or kernel annealing. |
| Pair loss | Positive BCE `−log(Q)`; negative BCE transformed to `4*tanh(−log(1−Q)/4)`. Positive weight 1; negative base weight `0.5^0.75=0.5946035575013605`. |
| Existing fog weighting | Add weight 1 to negatives with map distance in `[0.1R,0.4R]`, where R is the detached p90 radius about the detached mean of **all pair endpoint occurrences**. Use FP32 Euclidean 3D values; quantile uses linear interpolation. Final loss is `sum(w*loss)/sum(w)`. This is an output-dependent training objective, not a semantic target. |
| Other objectives | Correlation, density, anchor hold, replay, derivative matching, mid-near, spectral supervision, internal-energy losses and all other optional terms are disabled; corresponding weights/paths are zero/empty in the resolved configuration. |
| Optimizer | AdamW, peak LR 0.001, β=(0.9,0.999), ε=1e-8, weight decay 0.01 on every active parameter including biases/norm scales; no AMSGrad. `foreach=False`, `fused=False`, no capturable/differentiable optimizer. Clip global gradient L2 norm at 1 after unscaling; no value clipping. |
| Precision | FP32 stored parameters, optimizer states and gradients. FP16 autocast **only in the common trunk**. Cast h to FP32; forcing/query/skip heads, gates, all mixers, decoder, map kernel and loss execute with autocast disabled in FP32. GradScaler starts at 65,536, growth factor 2, backoff 0.5, growth interval 2,000. No TF32; deterministic algorithms; cuDNN benchmarking disabled. |
| Numerical failures | Follow the bound trainer's finite-loss/gradient checks and skip accounting; failed attempts do not consume the successful-update or LR clock. Nonfinite saved weights or a broken source/graph/numerical contract stop the arm. Every consumed event and attempted stage cost remains recorded. No arm-specific stability repair after development scores. |

The bound `core.py` supplies exact BCE, clipping, failure and checkpoint semantics; `edge_list_dataset.py` supplies the sampler and endpoint restoration. Their hashes and the resolved defaults are in the recipe. The post-trunk FP32 policy, endpoint reuse, deterministic refresh sorting/chunks and explicitly selected AdamW execution mode are prospective common overrides, not claims of bitwise identity to historical native training. The cost pilot must measure these exact choices. Framework/kernel versions, custom finite-unroll backward, deterministic reductions and resume parity must be qualified and content-bound before quality inspection. A fused replacement requires numerical parity; a changed scientific recipe requires a new registration.

**Initialization without construction-order confounding.** Give each tensor a CPU Torch generator seeded by `int.from_bytes(SHA256(UTF8("M3-R2-v1|42|"+name))[:8], "little") mod (2^63−1)`. Common names are `trunk.proj_in`, `trunk.down`, `trunk.blocks.0`, `trunk.blocks.1`, `trunk.up`, `forcing`, `query`, `skip`, `decoder.0`, `decoder.2`, each with `.weight/.bias`, plus `raw_keys` and `raw_edges`. Trunk weights and biases are uniform in ±1/√fan_in. Added affine weights use Xavier uniform with bound `gain*sqrt(6/(fan_in+fan_out))`, gain 0.5 for forcing/query and 1 otherwise; added biases are zero. Raw keys start as standard-normal rows normalized to unit norm using floor 1e-6, then use the same normalization in forward computation. Edge raw parameters are zero. A2's names are `mixer.blocks.{0,1}.{q,k,v,out,ffn_in,ffn_out}` plus two independent `ln1/ln2` scale/bias pairs per block; M256 uses `mixer.in/out`. LayerNorm scales/biases are 1/0. Export the initial tensor hashes at admission. Common initial tensors match; whole model functions generally do not.

**One LR clock, three stopping points.** Let u be the number of successful positive-LR optimizer updates already completed. The next update uses

`lr(u)=0.001 * 0.5 * (1+cos(pi*u/650874))`, with zero warmup and zero floor.

The screen stops at s=100,000. A cost-only qualification may choose one smaller integer s for **all six** arms before any development quality is inspected; H=650,874 and every prefix LR remain unchanged. The screen is an unfinished prefix of this schedule, not a complete short anneal. Reducing s neither compresses rank refreshes nor changes batch/negative policy. Common update count does not make the output-conditioned negative identities or AMP-skip histories identical.

On a permitted O6 continuation, resume at u=s with the complete weights, Adam moments/step, scaler, scheduler counter, sampler generator/permutation/cursor, current rank arrays and refresh ordinal, all other RNG states and exposure counters. Resume to u=323,102 without reinitializing any of them. The static arm starts fresh at u=0 from the same common initialization and follows the identical H=650,874 formula to u=323,102. Reuse an already-completed rank refresh at a stop boundary; do not repeat it. The loader state must preserve an interrupted graph pass. A cost-reduced prefix changes only where the O6 checkpoint is taken, not the eventual clock. No completed 100K cosine schedule may be restarted or stretched into this comparison.

This recipe still allows architecture-dependent optimizer and sampler trajectories. The initial experiment compares complete architecture packages under the same input information, objective, sampler policy and work clock. It does not isolate weight tying, symmetry, number of steps, nonlinear expansion or individual inductive biases.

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

**A2, the attention control:** two untied pre-LayerNorm blocks, each operating on a point's 32×16 field. For block l∈{0,1}, let N=LN1_l(Z), Q=N WQ_l+bQ_l, K=N WK_l+bK_l, V=N WV_l+bV_l. Each projection maps 16→16; split its last axis into two heads of width 8. For each head,

`P_h = row_softmax(Q_h K_hᵀ / sqrt(8) + log(G))`,

with G_ij=g_ij for i≠j and G_ii=1. Concatenate the two P_h V_h outputs in head order, then apply an affine 16→16 output projection and add the original Z. Call this result Y. The block output is

`Y + Linear_64_to_16(SiLU(Linear_16_to_64(LN2_l(Y))))`.

All six linear projections per block include biases. Each LayerNorm has independent learned 16-vectors of scale/bias, epsilon 1e-5 inside the square root and population variance `(1/16)Σ_c(z_c−mean(z))²`. Stable softmax subtracts each row maximum; all 32 keys, including self, remain eligible. There is no mask, dropout, positional embedding, extra normalization, across-point attention or residual scaling. Every A2 operation after the trunk uses FP32. Initialize the projection weights with Xavier uniform gain 1, biases zero, LayerNorm scale/bias 1/0, using the parameter-name RNG rule above.

This is our explicit pre-LayerNorm adaptation, not an exact reproduction of Set Transformer's post-LayerNorm MAB. The same gate information enters as a logit bias, while learned directed attention and channel mixing are more flexible than O6's symmetric conservative flux. Flatten the final block output into the common decoder. Parameter and forward counts in the original receipt remain unchanged.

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

The 496×16 edge differences are **temporary**, not a new persistent 512D map cache. A naive autodiff implementation retaining six dense edge-channel tapes can waste memory. Use the explicit finite-unroll backward in the math note: save seven 32×16 states and g (16,320 bytes/point), recompute radial factors in point chunks ≤256, accumulate adjoints through the actual six steps. Force/gate/adjoint buffers add roughly 6 KB/point, plus ordinary network activations. At 20K evaluated endpoint rows, these operator tapes and adjoints are roughly 450 MB, before common-network memory; 20K is an example, not a bound. A full 16,384-pair batch can contain up to 32,768 unique endpoints, giving roughly 736 MB with a 6,144-byte adjoint allowance. Each edge-channel scratch array for a 256-point chunk is about 8.1 MB. The cost pilot must test the actual deduplication/endpoint count and enforce the full GPU peak, including input/graph residency, all common activations and workspace.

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

Use the bound source objective and successful-update schedule in the scientific recipe; the screen stopping point does not determine its cosine horizon. An unchanged native 3D incumbent supplies utility context, with A4M/support/work differences labeled. O6 versus M256 is the primary mechanism contrast; O6 versus A2 is an indispensable alternate-computation contrast. An operator gain only over a weak/degraded control is not incumbent utility.

Forecast GPU ledger: six fit/projection stages ×0.25 h=1.50 h; cost/numerical/serving qualification 0.20 h; bounded mechanism diagnostics 0.10 h; failure allowance 0.20 h; total 2 h. Diagnostic spend is below the common 15% ceiling. A cost-only pilot on training/calibration inputs must forecast **all six** fits and complete scoring, including backward recomputation. If 100K updates do not fit, reduce the common stopping prefix s before inspecting quality, retain H=650,874, or leave the card unadmitted. A short truncated candidate alone is not the comparison.

Separate initial caps: 24 CPU-core hours for compatible-truth validation, exact scoring, source-severity gathers and receipts; 4 GiB new host working memory; 8 GiB GPU peak; 4 GiB new scratch; 2 GiB retained. There is no source-graph construction, teacher generation, support search or new source-array disk copy. Transient input loading, device residency and graph/sampler state are included in the caps. Reuse matching existing exact source truth by manifest. If absent, 4,096×1M×768 exhaustive dot products add about 6.291 TFLOPs/source and require a new cost receipt. Full exact 3D scoring still scans 4.096 billion query/reference pairs/model; source-distance excess at the largest budget can read about 41M source rows/model, about 126 GB logically. Those I/O costs are not erased by a cheap operator.

Retain six heads/selected optimizer checkpoints, per-query scores, manifests and streamed coordinates. Avoid every-prefix full coordinate/hidden-state caches. Recheck free-space floors and runtime availability at future admission; the research session reserves no device and deletes nothing.

**Primary utility evaluation:** existing 4,096 development queries, full clean1M references, exact source-top15 and map ranks. Preserve B15/B250/B2000, 0.01%/0.1%/1% full-population budgets, zero fractions, inverse-budget/unreachable tails, source-distance excess, collisions, source/support-distance cohorts, occupancy, and bounded RNX/trustworthiness/continuity. Fitted and unseen diagnostic panels remain separate. Confirmation/predecessor reserves stay sealed.

The prospective interpretation is per source and uses both declared architecture contrasts. All differences below are O6 minus the named comparator, in percentage points; lower zero-B15 is better. Paired 95% query-family intervals condition on the fixed fit/support/reference roles. They are pointwise exploratory intervals, not simultaneous familywise or seed/support uncertainty. Publish the complete contrast family and exposed-development selection history.

| Observation at the common screen prefix | Interpretation and permitted next question |
|---|---|
| O6−M256: estimated B15 gain ≥+0.5 pp with lower interval bound >0 | Primary simpler-model advantage, conditional on the other metrics and this recipe. |
| O6−A2: estimated B15 gain ≥+0.5 pp with lower interval bound >0 | Same useful-effect rule for the strong attention alternative; visibility alone is insufficient. |
| For **each** contrast, B250 and B2000 lower interval bounds >−1 pp, and zero-B15 upper bound <+1 pp | The predeclared broader/tail harm limits are excluded at this interval level. All other full-profile metrics remain visible; this does not certify every form of geometry. |
| Both quality rows and all harm conditions hold in one source, and conductance conditioning remains the named uncertainty | That source may enter the single dynamic-versus-static follow-up within its remaining envelope. It is a prospective research trigger, not deployment promotion. |
| Only one comparator is beaten, estimates are smaller, intervals remain uncertain, or a harm bound is unresolved/exceeded | Report the scoped advantage, uncertainty or tradeoff. The specified conditioning follow-up is not automatically activated; the already bounded diagnostic allowance may address a named implementation/exposure uncertainty without adding a fit. |
| One source qualifies and the other does not | Source-specific continuation is permitted only for the qualifying source; no pooling, winner substitution or cross-source generalization. Unspent work is not automatically reallocated. |

**Cost selection is deferred.** Training time, complete placement singleton p95, batch throughput, weights and full serving state remain descriptive profiles. The original suggestion of a 20% cheaper-at-equivalent-quality route is withdrawn from this card: no cost endpoint, B15 non-inferiority claim or cost-based follow-up trigger is selected after observing results. A future cost-selection study would need its own prospective endpoint/margins and allocation. A 20% change in any descriptive column alone is not an admitted utility decision here.

**Mechanism diagnostics:** on the frozen 8,192-row calibration panel, inspect g variability, slot covariance/rank, radial-factor distribution, gradient/flux activity, preserved means, six-step error certificates and the decoder's response to replacing slot contrasts by zero. These are dependence/implementation diagnostics, not alternate-map source scores. A near-constant gate and near-unit radial factors make a near-linear explanation plausible. No low-energy or low-residual threshold substitutes for map utility.

## One conditional follow-up

If a source meets the stated screen profile against both controls and the remaining question is whether **input-conditioned conductances** matter, compare O6 with O6-static at common Wshort=323,102 successful updates. The repaired static arm uses 496 independent constants:

`g_static,e = 0.05 + 0.95 sigmoid(3 tanh(c_e))`, with `c_e=0` initially.

It retains F, direct q input, raw bypass, nonlinear radial flux, six steps and decoder. O6's dynamic logit is `ell_e=2 tanh(b_e)+a_i a_j∈(−3,3)`. For any such value, `c_e=atanh(ell_e/3)` is finite and produces the same conductance. In particular, every graph attainable by a constant-input O6 gate is included in the static family, edge by edge. This removes the review's narrower-range defect without adding a fit.

The static family is deliberately strong: its independent logits can realize constant edge matrices that the original parameterization may not. Matching representable constant graphs does **not** match parameter gradients, regularization geometry, initial graph functions or optimizer trajectories. Static starts with all g=0.525; dynamic starts at b=0 but generally nonzero a_i a_j. The follow-up therefore compares learned conditional computation with a full-range constant-graph package under the same declared training policy. It cannot isolate a reparameterization-free causal effect or promise global optimization of either family.

The 1,024 raw keys remain resident in the static arm but frozen, with no gradients, Adam moments or decay; trainable count is 4,228,947 versus 4,229,971 resident parameters. The same q projection remains trainable through the decoder. Compute and discard the detached key-response/edge-product path for its forward work receipt; it never enters the static gates. Static adds one `3*tanh(c_e)` transform per edge per optimizer update/release, has no dynamic gate branch in reverse mode and can precompute its gates for inference. Charge both the specified masked-path measurement and the deployable precomputed-static path separately; neither is a conditioning-only latency claim. Its nonlinear radial operator remains non-affine.

For each qualifying source, resume the matched O6 screen fit from successful update s (normally 100,000) to Wshort, preserving its optimizer/scaler/scheduler, sampler, rank and RNG state. Train one static arm from the same original common initialization at u=0 to Wshort. Both use the same cosine horizon H=650,874 from the start; no restart, warmup or schedule stretching occurs. Count the reused prefix once in resources and fully in descendant exposure. A2/M256 remain at the common short prefix, so the follow-up does not establish superiority to equally continued strong controls. A one-source branch has two fit/projection tasks; the two-source maximum remains four.

Maximum two-source forecast: two O6 continuations ×0.65 h plus two static fits ×0.95 h=3.20 h; qualification/scoring projections 0.40 h; one cause-specific diagnostic/failure allowance 0.40 h; total 4 h. A one-source branch has 1.60 h for its two fit/projection tasks plus 0.20 h qualification/scoring and 0.20 h diagnostic/failure allowance: at most 2 h. Additional CPU caps are respectively 12 or 6 core-hours, with the same host/GPU/scratch/retention ceilings and no new support. The cost forecast must be recomputed if the screen prefix s was reduced; remaining O6 work is Wshort−s. No extra hours follow automatically. No 4M-density ladder, new seed, 2D output, chart training or equilibrium-solver sweep is promised within this branch. Dense universality remains unresolved.

If the initial outcome instead shows poor optimization, weak intervals or little actual nonlinear activity, this conditional comparison is not automatically spent. The coordinator can stop, or admit one specifically priced repair within the remaining allocation. Missing decisive controls, inadequate exposure and infeasible runtime are attribution-, exposure- or resource-limited outcomes, not family rejections.

## Recommendation between the two M3 mechanisms

For an architecture-focused slot, **prefer round2's initial O6/A2/M256 discriminator over round1's spectral-label study**, conditional on cost qualification. It changes inference computation materially and avoids large teacher/search preparation. Round1 remains the cleaner test of graph-derived auxiliary supervision and has passed its minimal design review; it is a useful alternative if training priors are the priority.

The strongest objection to round2 is that the graph has no independently established semantic geometry. It may be an expensive constrained feature mixer whose stable smoothing suppresses precisely the distinctions a 3D map needs. M256 has the same information with fewer sequential operations, and A2 has more flexible interaction rules at nearly identical parameter count. If either matches the full source-quality profile more cheaply, there is no reason to retain this operator merely because its mathematics is well behaved. A useful negative would establish that result for this fixed 32-slot, six-step recipe, not for every memory graph or nonlinear operator.
