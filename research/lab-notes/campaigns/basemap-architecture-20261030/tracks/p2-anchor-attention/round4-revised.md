# P2 R4 revised — a compact source-memory attention alternative

**Revision scope:** R4-1 from the [frozen independent review](../../reviews/p2-anchor-attention/round4-review.md), SHA256 `571ee6e671c6ab33fca3ceb443ea47bda20a6177b7f84542e3ed50fa2df5e408`. Only the virtual chart-bias initialization and direct training-state roster are clarified. Original proposal/math/sources/checks remain preserved. The two-arm roster, all counts, emitted-coordinate and timing contracts, three-hour alternative inside the existing48-hour portfolio, and archived recommendation are unchanged. This is a documentary repair, with no new numerical run or execution authorization.

**Independent fourth proposal; research only, not admitted.** This submission preserves R1–R3 and the R3 revision. Its campaign evidence boundary is the frozen [06:45 update](../../evidence/context-update-0645.md), not a live outcome selected during drafting. It reads the frozen [M3 R3 proposal](../m3-spectral-operator/round3-proposal.md), SHA256 `60b62675e2f90e7e9801d456cd378f83b286e03905d79da375a7c7a823074633`, and the common selection, admission, precision and learning-record contracts. No developing peer R4 draft, corpus/model/graph array, GPU or queue was accessed. [Math](round4-math.md), [sources](round4-sources.md) and [bounded checks](round4-checks.json) accompany the design.

**Decision:** keep R2 as the first attention-specific discriminator and R3 as the simpler local-window candidate when its retained overview qualifies. Archive the new R4 pair as a cost-explicit alternative. Its attention is genuinely input-dependent, but the memory branch sees only32 frozen source projections; the full raw-value bypass does not make that mixer an injective source encoder. It adds a source-anchor prior rather than a new kind of attention. A measured inability to afford R2, together with a qualified overview and an explicit interest in the source-memory prior, could change this ordering.

The alternative is nevertheless concrete:32 frozen source anchors generate relation tokens, one small self-attention block mixes them, and a raw-source value gate produces a requested local3D coordinate. Its indispensable comparator folds the **entire token bank's affine access** into a strong full-value gate with linear and squared-anchor features. The two models have117,203 and117,123 trainable parameters. Neither gets a corpus-neighbor lookup at insertion.

## 1. What this question adds

The 06:45 evidence separates changes in fitted support, insertion anchors and local geometry. Denser insertion anchors helped existing native insertion under fixed large geometry; more fitted support with the old insertion index did not supply the same benefit. Those native results are not evidence for this small feed-forward memory. They make it essential to give both proposed heads identical anchors, source information, window membership and exposure.

| Proposal | Information reaching its mixer | Main question and remaining restriction |
|---|---|---|
| R1 | Common learned32D source code before anchor/slot computation | Dynamic mixing after compression; fixed-query pooling is normalized gating. It cannot restore the code's omitted directions. |
| R2 | Injective768D source bank represented as16 learned-view tokens, before p32 | Stronger attention-versus-gating question before a narrow code. The arbitrary fixed view basis and shared encoder cost remain explicit. |
| R3 | Source x directly into chart-specific24+8 projection, versus a full-value gate | Economical local specialization without attention. Each chart still starts with a linear32D restriction; the gate can express functions outside that class. |
| **R4** | Query relations to32 frozen source anchors; full raw x also enters controller/value paths | Compact local attention under a source-derived prior. The relation mixer itself depends on only32 linear source measurements. |
| Frozen M3 R3 |64 source anchors, learned K/V, source attachment, input-conditioned anchor relation weights and full1024D trunk | Six nonlinear diffusion steps versus two attention blocks, with a relation-alignment factorial. Its views filter one global output; it fits no chart-local head. |

R4 neither propagates a simplex nor minimizes an internal energy. It adds no graph kernel, relation permutation fit, diffusion iteration or corpus graph. Its32 memory slots are **internal references, not32 user windows**. The16 user views remain the common fixed source-centroid windows. A comparison with R2 or M3 scores would change multiple mechanisms, producers and recipes and would not isolate tokenization.

## 2. Frozen memory and its information

Use OpenAlex's existing canonical A1M source role and graph. Select the first8192 distinct training IDs in its immutable order. Copy no corpus-wide source array. Follow M3's exact selection convention: start with canonical FP32 vectors, convert to FP64 and normalize once in FP64; reject nonfinite/zero vectors. Choose32 anchors by farthest-first Euclidean distance, starting at the smallest immutable ID and breaking ties by immutable ID. Accumulate distances in fixed coordinate order from norm/dot products, clamp negative roundoff to zero, and update one minimum-distance vector. Fewer than32 distinct usable vectors fails preparation. Round the selected normalized vectors once to FP32 U:[32,768]; freeze IDs, order, normalization and producer hashes.

Compute C=UU^T in binary64 from stored U, then E=C R, where R:[32,16] has entries±1/4 determined by the low bit of SHA256 over UTF8 `P2-R4-gram-sketch-v1|row|column`. Accumulate products in index order and round E once to FP32. Freeze E:[32,16], R's generator/hash and producer arithmetic. E sketches anchor-to-anchor inner products; it does not contain source-neighbor labels, teacher coordinates or a learned graph. R depends on anchor names, not arbitrary source-axis labels.

Both arms inherit the identical U/E/ID artifacts and candidate-panel exposure. G's initialization consumes E through the full-bank folding described below; its trained forward need not read E again. The artifact remains available in its release for a transparent same-producer audit. E is a deterministic function of U, not another information source. Both arms inspect all32 anchors for each record. This is constant-size model state, not nearest-source search through a changing corpus or an arrival-batch graph.

No M3 fit is required. If a completed, qualified M3 memory producer has exactly matching input-role/preprocessing/selection/arithmetic identities, the first32 rows of its64-anchor sequence can be reused with their existing producer cost attributed to this consumer. The anchor prefix alone does not provide E or authorize reuse of its relation matrix, trunk, training labels or outputs. Otherwise this card performs and pays its own bounded32-anchor producer. No presumed work from another proposal is free.

## 3. Exact models and the mandatory control

Input x:[768] is the release's canonical vector, normalized once under the existing source contract. Requested j is one of16 eligible chart IDs. Define s=4xU^T:[32]. Learn a,b:[16] and chart embeddings e:[16,16], and create

`T_i=E_i+s_i a+s_i^2 b+e_j`, so T:[32,16].

**A, relation attention.** One pre-normalized residual self-attention block has two heads of width8, biased16→16 Q/K/V/output maps, followed by a16→32→16 SiLU FFN. Both LayerNorms use population variance, epsilon1e-5, learned scale and offset. There is no dropout, positional encoding or batch statistic. Form p=mean_rows(T'):[16]. Independently form h=SiLU(x W_h+beta_j):[64]. The output is

`g=1+affine([h,p]:80→768)`,
`y=(x*g) W_y+delta : [3]`.

Every endpoint's memory tensor is private to that record. No point's coordinate depends on another arriving record or on the current reference population.

**G, full-information gated control.** A joint affine controller over full x and every component of T can be algebraically rewritten as `xB+(s*s)D+zeta_j`; linear s terms fold into xB and fixed E/chart terms into zeta. The math gives the exact identity. Therefore the control directly trains

`u=SiLU(xB+(s*s)D+zeta_j):[72]`,
`g=1+uV+eta:[768]`,
`y=(x*g)W_y+delta:[3]`,

where B:[768,72], D:[32,72], zeta:[16,72], V:[72,768]. This direct parameterization contains every width72 affine/SiLU controller over the full512-feature token bank and raw x; with nonzero b and free source/chart coefficients, the converse also holds. It is not a control crippled by a shared22/32 code or by pooling away token identities. It removes redundant token work and parameterization, while changing optimization. It does not claim to express every finite attention block exactly.

The source-memory information is common, but computation, width, nonlinear depth, factorization, activation layout and optimization differ. A positive result supports the **concrete dynamic relation-mixing package versus this strong folded full-value gate**, not an isolated effect of attention's name, source anchors, permutation invariance, or full-source access. There is no third learned-memory, no-anchor or misaligned-memory fit. Without those contrasts, no source-anchoring advantage is identified.

### Initialization and gradients

Freeze named initialization streams under seed2026103041 and module tags. A uses Xavier-uniform for nonzero affine matrices, zero affine biases, LayerNorm scale1/offset0, a/b and e drawn independently from Normal(0,.02²). Its outer80→768 gate matrix and eta are zero. W_y uses Xavier-uniform and delta zero.

For G's initial controller, sample virtual B_x:[768,72] and32 B_i:[16,72] as one full1280→72 Xavier-uniform matrix. **Set the virtual per-chart bias beta_virtual:[16,72] to exactly zero for every chart.** It is distinct from A's beta:[16,64]. Using the same initial a,b,e and fixed U/E, define C_i=a B_i and initialize

`B^(0)=B_x+4 U^T C`,
`D_i^(0)=b B_i`,
`zeta_j^(0)=sum_i E_i B_i + e_j sum_i B_i + beta_virtual_j = sum_i E_i B_i + e_j sum_i B_i`.

Compute these folds in binary64 from the declared initial tensors and round each resulting B,D,zeta element once to binary32. Serialize/hash that initial direct state, then discard B_x, every B_i, beta_virtual and all temporary C/fold buffers. No virtual tensor survives in the training model, optimizer, checkpoint or serving state, and none is trained or reconstructed during updates. G's complete trainable tensor roster is **B:[768,72], D:[32,72], zeta:[16,72], V:[72,768], eta:[768], W_y:[768,3], delta:[3]**. The a/b/e values used by this one-time G initializer are copied initial values only, not additional G parameters; U/E remain frozen shared artifacts. The word “freeze” in the original math's initialization paragraph means freeze the serialized initial evidence, not freeze the subsequently trained direct coefficients. This paragraph supersedes that original initialization recipe; the algebraic function-class statement still allows an arbitrary virtual beta.

Initialize V and eta to zero and copy exactly the same W_y/delta as A. Both initial outputs equal xW_y. Their controller functions and optimization are not otherwise matched. Zero outer gate matrices delay first data gradients into the token/controller internals while allowing those outer matrices to move; this is common and declared. The zero virtual bias matters despite equal initial coordinates because the first gradient of G's outer V depends on its initialized controller activation u.

U/E never receive gradients. A backpropagates through both Q/K score paths, values, softmax, FFN and layer norms. It must not detach memory tokens as if they were fixed K/V. Both raw source paths receive their ordinary product-rule gradients. G trains its direct coefficients rather than reconstructing virtual tensors after each update. Weight decay therefore has different geometry despite matched parameter counts.

## 4. Why this survives compilation, and why that is not enough

Static anchor relationships are fully compiled into E. A single cross-read of genuinely fixed K/V is an ordinary affine-softmax-affine layer; a finite-feature linear-attention read can cache its key/value sufficient statistics. Neither makes the model a persistent corpus index. The [primary methods](round4-sources.md) support those exact distinctions.

A's Q/K/V depend on the current T(x,j). The pairwise softmax weights and their gradients generally cannot be replaced with one fixed matrix. Yet mean pooling of one attention head is exactly normalized gated pooling with gates equal to the mean of its attention rows. The computational difference is how those gates are computed from pair interactions. G already sees a complete equivalent encoding of the same relation bank and can learn nonlinear interactions. No expressivity or data-efficiency separation favoring A is established.

The important restriction is that T, and hence the entire attention branch, factors through s=4xU^T. It has at most32 source directions. Unit-source pairs differing along ker(U) can have identical memory responses and unchanged router membership. The full output can distinguish them through h or raw-value gating; attention itself cannot. Expanding the complete gated outputs also yields global linear-source-bank upper bounds339 for A and323 for G, so neither raw-value bypass establishes injectivity. R2's injective pre-compression bank asks a broader mixer question.

The source Gram and query-inner-product definitions are invariant to a jointly applied orthogonal source-basis change in real arithmetic. This avoids treating embedding axes as semantic features in the memory branch. The elementwise raw-value gates and Adam training do not inherit general rotation invariance. Likewise, A's joint memory-row permutation equivariance is a mathematical symmetry, not a byte-persistence guarantee or a misalignment intervention.

If the anchors are orthonormal, their Gram matrix is I and E is just the fixed signed sketch R: there is no cross-anchor relation left to exploit. The math bounds departure from that case. Report the Gram dispersion `||C−I||_F/||I||_F`, sketch rank and training-panel relation ranges before fitting; these are descriptive diagnostics, not a license to select another memory after quality. Farthest-first can also favor outliers rather than typical population regions.

The tiny check verifies full-bank folding, attention gradients, normalized-pooling identity, finite-feature static-memory caching and its failure when K/V change, counts and an anchor-blind source pair. It does not qualify a trained FP32 release.

## 5. Actual view and emitted-coordinate operation

Reuse the **same16-centroid source router** defined in the R3 revision: trained only on the fixed65536 A1M IDs, nearest-two membership, nearest-one default, frozen centers/IDs and deterministic ties. A/G/root-restricted share memberships exactly. Memory-anchor identity never selects a view. No fit changes coordinates or membership after release.

`root(x)` returns the qualified retained overview; `memberships(x)` returns ordered eligible IDs and flags; `place(x,j)` returns the chart's emitted coordinate or ineligible; `select_region(rectangle)` remains unsupported. Switches recenter on the destination coordinate, preserve shared IDs and apply the declared visibility rule. There is no candidate union or continuous-pan promise. Two memberships over16 views imply average payload N/8 over view IDs, not over query-selected views; this does not provide useful100M resolution.

The exact retained overview is `openalex-A4000000-w1024-d3-s42`, checkpoint650874, inference SHA256 `19353ac0eaa0d33097fe1d768243b4549ce2071e810b0096320fa8af51d4a63d`. Its known4M training rows/3,999,472 families and historical1.1448318-hour fit stage belong to the full atlas, along with uncounted-here original preparation dependencies and unknown upstream exposure. The [metadata capsule](round3-evidence.json) is read-only provenance, not a new qualification. No root hidden representation or root coordinate target enters either local pair loss.

Adopt the **exact R3 revised emitted-coordinate, correspondence, degeneracy, seam and timing contracts** in [round3-revised.md](round3-revised.md), with the R4 model names and R4 role-selection tags. In particular: raw network binary32; fixed-order CPU binary64 positive-similarity transform; one binary32 emission; exact emitted coordinates for every primary rank, tail and collision; finite qualified raw-coordinate fallback on predeclared frame degeneracy; nonfinite/unsupported/unqualified charts remain invalid. Map distances promote emitted values to binary64 and sum squared components in order without FMA. Both heads use identical prospective alignment IDs and qualified root targets. Real similarity invariance is not a claim that FP32 frame emission preserves ranks.

For warm detail timing, use the same fixed host-to-host nearest-one protocol:4096 hashed A1M timing IDs, five paired sweeps with a complete warmup before each measured sweep, identical ordering, transfers/router/frame work, pooled nearest-rank singleton p95 and total-time B256 throughput. Change tag to `R4-detail-timing-v1` under role-selection seed2026103044. Other cold/warm batches, second view and full new-arrival timing remain separate diagnostics. Charge canonical per-record fallback, memory loading, source retrieval where applicable and the qualified parent. An ID-only API does not get embeddings for free.

If the exact parent cannot qualify or roles cannot be joined, this integrated local card remains deferred. Its isolated A/G contrast could be defined separately, but that would be a new recorded card and would not inherit an incumbent-utility or atlas claim.

## 6. One complete future comparison

**Card ID `SBA-P2-R4-source-memory-local-v1`, proposed alternative, currently archived.** OpenAlex A1M only; two fresh heads A/G; fixed common source router/memory; exposed4096-query panel; clean1M references. No new truth producer is hidden: reuse requires exact truth/role/metric/weight hashes, otherwise admission stops or explicitly prices that producer before spending. Exclude the verified union of all known overview/head/router/memory/frame fitting families and query families; do not infer role nesting from names.

The local sampler, objective, optimizer, exposure floor and transactional protocol are exactly the R3 revised recipe, with exhaustive overrides: the models/initialization above; event seed2026103042; role/uncertainty seeds2026103044/2026103045 with component tags; memory producer above; and the resource slot below. The router itself may reuse the exact R3 seed/artifact. Each successful update has16384 ordered pairs (1638 weighted-sampled eligible positives,14746 chart-conditioned uniform negatives), unit effective BCE weights, displayed3D `clamp(1/(1+d²),1e-7,1-1e-7)` and no extra memory/hidden/teacher/overlap loss. FP32/no AMP/TF32; AdamW1e-3, betas(.9,.999), epsilon1e-8, clip1; matrix weights decay1e-4, biases/norms/a/b/e do not. Dense chart tables follow the global optimizer clock.

Select one common slice size from512/2048/16384 using only fully measured cost-qualified paths. Warm up1024 successful steps; cosine horizon131072 is fixed, with no restart. Retain common32768 and65536 states;65536 is primary,32768 only a weaker cost-selected prefix before quality. Match full event/chart/weight hashes. A failure rolls back all committed state, retries the identical batch once, then stops to the last common retained qualified checkpoint; no skipped event or free reconstruction. Every chart needs1024 distinct positive endpoints before fitting and80% positive-member exposure at the evaluated endpoint. Low support or active learning leaves a short negative unresolved.

**Primary:** A−G emitted default-view B15 on identical candidates V(q), where V contains references whose nearest-two memberships include the query's nearest-one chart. Truth remains full-reference source-top15. Report B15/250/2000 and relative budgets.01%,.1%,1% of the full reference population, with actual window clipping; complete fractional ties; C, R,1−C,C−R,R/C where defined; zero/inverse-budget tails; source-distance severity and emitted collisions. C must match exactly across all three maps. Missing/nonfinite/unsupported positive-weight chart cells make the complete primary unscorable, never silently dropped or rerouted.

Use natural point weights1/4096 or existing prospectively bound normalized inverse inclusion weights, never equal-chart weighting. Use2000 paired family bootstrap replicates with seed2026103045 and shared resamples, retaining base weights. This is one support/initialization pair and exploratory exposed-development uncertainty, not training-seed robustness or a power guarantee. Freeze region/support-distance/boundary cohorts before quality;≥128 query families supports their interval harm gate, while smaller cohorts remain visible as uncertain/unmeasured.

The relative attention effect requires A−G B15≥.5pp with interval excluding zero; broad/relative budgets must exclude worse than−1pp harm, zero-B15 must exclude an increase worse than+1pp, and supported cohorts exclude worse than−2pp B15 harm. Useful new local geometry independently requires A−root/same-window≥.5pp with interval excluding zero and the same harms. G−root/same-window is a predeclared utility contrast. A relative win below the incumbent remains a relative result, not an atlas pass.

To call this particular compact attention **worth its registered local serving cost**, additionally require warm singleton p95(A)/p95(G)≤2 and B256 throughput(A)/throughput(G)≥.5. These are explicit planning ceilings on a local-operation tradeoff, not literature guarantees or changes to R3's20% efficiency gate. Report actual ratios and complete arrival costs even when the ceilings pass. A quality effect outside them remains a measured geometry/cost tradeoff; it is not erased or automatically promoted.

Equivalence requires the full A−G B15 interval inside[−.5,+.5]pp and the harm rules; an interval crossing zero is inconclusive. An upper bound below+.5pp rules out that useful relative margin only for this recipe, fitted state and population. A/G parity favors the simpler folded gate for this memory setting; it does not refute R2, other attention forms, learned routing or source-prior value. A gain does not identify anchoring itself without a separately selected information-matched prior intervention.

No additional fit, seed, anchor count, density panel or source is automatically triggered. A follow-up must name its new question, decisive comparator and allocation under the selection policy; an unchanged diagnostic stays inside the cumulative15% ceiling. Preserve valid hidden/local findings if a global output is poor; no new global readout is fitted here.

## 7. Complete state, work and bounded allocation

| Head | Trainable parameters | Learned FP32 bytes | Shared U/E/IDs | Leading local FLOPs including32 anchor projections |
|---|---:|---:|---:|---:|
| A attention plus raw-value gate |117,203|468,812|100,608 bytes|471,552|
| G folded full-value gate |117,123|468,492|100,608 bytes|279,552|

The80-parameter difference is about.068%. One chart accesses116,003 versus116,043 parameter elements. Near-equal resident and active weights do not equal activation cost, arithmetic, function class or optimization. A uses about1.69 times G's leading local arithmetic. Adding the inherited root and common router gives7,580,160 versus7,388,160 leading first-arrival operations, only about2.60% more for A before traffic/nonlinearities/frame work. No timing is predicted from those counts.

The32-anchor producer uses the24MiB FP32/48MiB FP64 candidate panel, a bounded minimum-distance vector, at most402.7M selection dot operations and about1.61M Gram/sketch operations. It uses no new corpus graph. Source-role loading, existing graph/sampler residency, frame construction, exact scoring, host transfers and initialization folding are charged. There is no full-feature token cache over the corpus.

At32768 endpoint occurrences, A's attention probabilities alone use256MiB; one token tensor64MiB; the FFN activation128MiB; raw inputs and each gate/value tensor96MiB. G's controller activation is9MiB. These are not peak claims. The complete liveness inventory includes source/graph buffers, all autograd saves, optimizer/snapshots, producer, reference arrays, scorer tiles, checkpoint atomic copies and indexes. Root+two-local-coordinate/ID/membership caches still require46bytes per record before container/index overhead.

**Alternative ceiling:3 occupied GPU-stage hours**, replacing a P2 breadth/local slot within the existing48-hour program, with no automatic continuation. Reserve.15h complete pilot/qualification,1.25h paired fits,.85h projection/profiles,.75h producer/router/frame/I/O/failure work. CPU≤24core-hours,≤16GiB process-host peak,≤8GiB device peak,≤2GiB simultaneous newly owned retained-plus-scratch files,≤1GiB newly retained,≤96hours wall and both volumes'60GiB free-space floor. CPU/GPU/retention commitments also obey the stricter remaining portfolio/P2 ceilings; a card cap is not a reservation.

The first cost probe uses the common.10GPU-stage-hour,1CPU-core-hour,30minute,8GiB host,8GiB device,1GiB scratch,64MiB receipt limits, inside the.15h reservation. A subsequent tranche must be explicitly selected before it starts; no endless qualification restarts. Time both actual models, all successful-event/snapshot overhead, canonical fallback, source producer, pinned transfer/frame output and scorer liveness at the target reference count. Apply at least1.25 variable-work headroom plus measured fixed work. Two65536 heads in1.25 fit hours require an equal-rate approximation36.41updates/s with that headroom; the32768 pair requires18.20/s. Actual forecasts use each arm's own rate. If the complete pair/scorer roster cannot fit, leave it unadmitted rather than dropping G or calling a shorter undeclared run sufficient.

The scorer roster contains A/G at each retained common endpoint plus one reusable root/same-window profile, all on identical1M reference IDs and the4096-query panel. Several budgets share each exact rank stream. Declared source-distance severity, inverse tails, complete ties and bootstrap summaries are included; raw-head debug geometry cannot substitute. Frame-specific emitted maps need separate qualified coordinates. Reuse an existing root/truth/route/anchor artifact only after an exact identity join; model-specific reference projection/scoring remains charged. Preserve required common checkpoints and compact results; discard only owned reconstructible scratch after dependent receipts validate.

Standalone local-comparison cost includes the entire memory producer, two fits, router, frames and scores above. The complete atlas additionally inherits the named native3D producer's14,185,484 weight bytes,4M exposure, historical≈1.145-hour fit stage and upstream dependencies. Incremental reuse can avoid only already ledgered identical artifacts, not fresh qualification, new heads, emitted projections or scoring. Reconstructing a missing root is outside this card and would make a from-scratch atlas cost larger. No R2 encoder or M3 fit is assumed free.

## 8. Recommendation across four rounds

1. For useful persistent local windows under a reusable qualified overview, retain **R3's direct-source projection/full-value pair** as the first P2 local candidate. R4 has not shown why a source memory is needed.
2. For the owner's attention-before-compression question, prefer **R2's injective source-view A/G screen**. Its mixer actually sees a full source bank before p32; its matched mixer arithmetic is also much closer. If its root utility fails but its features remain valid, the separately specified retained-root local-access card in the selection policy remains an independent question, not a retroactive pass.
3. Keep **R4 archived** as a compact local attention alternative when R2's encoder is not affordable, a qualified root exists, and the source-memory prior is explicitly worth testing. Its full-bank folding control is part of the candidate, not an optional fallback. A clear measured quality/cost benefit would justify a later prior/tokenization question; it would not identify it already.
4. Keep **R1** as the narrow early-code fallback. Its exact fixed-query gating equivalence and code restriction remain useful negative design knowledge.

What changed in this round is the control: source-memory token access has a cheap exact affine folding, so attention must beat a direct full-value nonlinear gate that gets all those features. This does not establish that anchors, attention or a32D relation bank improve basemap geometry. The next agent should select one complete question under the existing budget, bind its emitted-coordinate and source-information joins, and preserve an unselected R4 as an explicit alternative rather than adding another automatic fit.
