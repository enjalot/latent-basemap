# P1 preserved round-one revision: learned routing and persistent local charts

This revision supersedes the experiment and sampler specifications in [round1-proposal.md](round1-proposal.md) and [math.md](math.md), which remain untouched. It responds to the independent [R1–R7 review](../../reviews/p1-latent-atlas/round1-review.md). The original [primary-source bibliography](sources.md), common-frame PoU analysis, incompatible-teacher construction and coverage decomposition remain applicable. This is a proposed, untrained architecture. The only new execution is the bounded synthetic fixture in [round1-revision-checks.py](round1-revision-checks.py), with its [result](round1-revision-checks.json).

The initial question is narrower and more identifiable: **does a source-trained 32D feature package improve hard window coverage over strong root/PCA controls at comparable loading, and does chart conditioning improve geometry beyond exactly the same local objective and filtering?** An internal-dimension explanation requires a subsequent matched learned2 comparison. Sharing superiority, seamless zoom, global stitching and full-density adequacy are not claims of the initial experiment.

## 1. Retained mechanism, corrected evidence and contract

The mechanism remains a learned pointwise code, a frozen hard router and a reusable decoder conditioned on a named chart. Source relations train the code, router and charts directly. The displayed output is a persistent pair `(atlas_version, chart_id, coordinate_2D_or_3D)`, plus a separate frozen global overview. Different chart coordinates are never averaged into a fictitious global frame. This avoids the incompatible-coordinate-target variance in the earlier local-teacher students. It changes the serving contract and local negative population relative to the old full-eligibility residual experts; increasing their count would not make the same intervention.

For the revised initial screen, **retain the actual A4M small neural 2D parent**, use **1M registered new support**, clean **1M references**, OpenAlex first, K=16 and top-one membership. The entire root's **4M fitting exposure** is inherited information. Calling this a 1M-only trained system would be false. Root initialization, root2 routing and all root controls share that parent. Newly fitted PCA/code/router/head state may use only the registered 1M support and permitted training-family roles. Family-disjoint development and sealed confirmation remain unchanged. Upstream encoder exposure and MONET's historical 1536→768 PCA, if MONET is later selected, remain inherited too.

The coordinator's [03:36 update](../../evidence/context-update-0336.md) gives the appropriate contextual neural-root ceilings: OpenAlex A4M K16 C=79.60% [78.86,80.27], mean payload 62,515; MONET 91.16% [90.56,91.74], 62,540, at clean1M references. The native-atlas overview's 61.55%/73.89% and 106/171 ms insertion medians concern different support, insertion and reference populations. They are neither the P1 baseline nor a neural inference latency forecast. Bind the exact A4M parent, tree-fitting population, tree and query/reference manifests before admission; if any binding differs from H0, recompute the paired control and do not borrow its numbers.

The original snapshot is preserved. The later exposed [batch2 report](../../../basemap-universality-capacity/batch2/report.md), read at update `2026-10-30T03:58:53.483106+00:00`, reports global neural full-work native3D B15 gains in both spaces: OpenAlex +2.075 pp [1.851,2.318], MONET +3.237 [2.871,3.615]. The separate native local-detail MONET 3D−2D result at 262,144 references is +3.024 pp, while its global native-root dimension control is +4.110 pp. Neither comparison establishes local3D superiority over global3D or hidden-code dimensional benefit.

Serving accepts canonical x, atlas version and optional chart ID. With frozen membership M(x), a requested chart outside M(x) returns `eligible=false` and the overview. Ranking within an admitted chart uses displayed coordinates only; no source-support search, latent-distance reranking, arrival optimization or query-batch capacity rule is allowed. A selected record can follow a chart pointer. A root pixel can correspond to multiple fragmented chart footprints, so unique seamless detail selection from a pixel is not established. Exact singleton/reorder/mixed-batch/reload/duplicate-vector parity remains a prerequisite; a fixed-shape per-record fallback is allowed only with its measured cost.

## 2. Minimal architecture and the registered router

The minimal encoder remains `768→512→512→32`, SiLU hidden layers and a linear output: **672,800 parameters**. The decoder remains `[z32, chart_embedding16]→128→128→2`: **23,042 shared parameters**, plus 256 chart-embedding values. There is no final ReLU or small residual box. A shared MLP and sparse chart selection are sufficient here; neither an attention mechanism nor more than 16 experts is introduced.

The router is now written honestly as **norm-bounded affine logits**, `l_c(z)=A_c z+b_c`, softmax during training and lowest-ID argmax at serving. It has the same **528 parameters**. The original free-center/free-bias distance gate is exactly this family because its common `−||z||²/t` term cancels. Its centers did not necessarily represent geometric centroids, and temperature alone did not bound slopes. The serialized specification uses no learned or calibrated temperature: it is fixed to one.

Normalize each frozen root2/PCA32/learned32 representation using its training mean and one global RMS vector norm. Do not normalize individual root points to the unit circle. Require finite RMS >10^-8; otherwise mark the representation invalid. Initialize seeds by k-means++ sampling without Lloyd iterations on the first 65,536 registered training IDs, with a fixed seed; a zero-distance remainder is filled by lowest unused row ID and logged. Set `A_c=2 μ_c`, `b_c=−||μ_c||²`, then project every row to `||A_c||₂≤8` and clip every bias to [−8,8] after every update. Panel IDs, seed and tie rules are serialized. These are one declared numerical policy, not parameters tuned on development coverage. Soft graph agreement, balance and confidence use the original starting coefficients: `lambda_b=K²`, `lambda_h=0.01`, agreement epsilon 10^-8, Adam 10^-3.

The pairwise logit differences are then at most 16-Lipschitz in normalized code. A top-two gap Δ certifies no hard switch for code perturbation less than Δ/16. No source-space perturbation certificate follows without an encoder bound. Store row norms, gaps and confidence distributions. The exact hard/soft bridge is `|1[a_i=a_j]−p_i·p_j|≤η_i+η_j`, where `η_i=1−max_c p_ic`. Small soft balance with large η is weak evidence about hard coverage.

**Hard qualification is compulsory before interpreting decoder results.** On the full training support require zero empty charts and every top-one chart fraction in `[0.25/K,4/K]`; this is a broad collapse alarm, not the utility payload band. Report hard training source-edge coverage and clean-reference/development-query full-source15 C separately, full training/reference loads, query-weighted payload mean/p95/p99, empty charts, pmax/η/top-two gaps and soft loss. A failed training alarm ends that router's decoder branch and is reported as a failure of this registered routing recipe. No post hoc quota assignment, query-batch balancing or extra sharpening fit repairs it. An unseen load tail can fail utility even when training qualifies. The load band is deliberately insufficient to prove a good router; matched-payload C remains the mechanism endpoint.

The revised synthetic fixture sets `p0=1/16+10^-6`, all others `1/16−10^-6/15`. Soft balance is 1.0667×10^-12, but 100% hard load goes to chart 0 and the alarm rejects it. This closes a specification gap; it is not evidence that training will pass. Top-two is a separate membership policy with its own qualification.

New minimal 2D state remains **696,626 parameters**, **2,786,504 FP32 bytes**. With the retained small root: **4,241,972 parameters**, **16,967,888 bytes**, plus preprocessing, normalization and metadata. Approximate new-path forward work is 1.39 MFLOPs, plus about 7.08 MFLOPs for the overview. These are arithmetic, not timings.

## 3. Complete loss and sampler specification

### Source-code and router stages

Use the already registered directed source graph after the declared self/family exclusions. Do not rebuild it or alter neighbor roles. Code-stage anchors are uniformly cycled over globally positive-degree support IDs; a positive neighbor is sampled proportional to that row's source weight. Draw 16 independent negatives uniformly from all training IDs excluding the anchor, its family, and any original source-positive neighbor in either direction. Conditional rejection must implement that exact uniform set; count attempts and never silently cap/resample the anchor. If an allowed set is empty, record it and use no negative contribution for that anchor; such an anchor is not evidence of contrastive learning. Cycles are shuffled using a registered seed.

The code loss is the original sampled distance softmax ranking loss with temperature one. Its positive-anchor estimand is explicitly **uniform anchors, not original edge mass**. Its 0.01 regularizer is now `||mean(z)||² + (mean(||z−mean(z)||²)−1)²`: a total-variance target shared by learned2 and learned32. This supersedes the earlier per-coordinate 1/m rule. Neither rule guarantees full rank or prevents a stationary constant code; report covariance effective rank, collisions, nonfinite values, fitted ranking and unseen diagnostics. Identical loss form, event stream and hyperparameters can therefore be used in the width comparison.

The router uses original edge mass: for N+ global positive-degree anchors, row degree d_i and total directed mass W_G, uniformly cycle i, sample j with probability w_ij/d_i, and multiply the graph-agreement loss by `N+ d_i/W_G`. For each update draw a separate uniform batch of 1,024 training IDs for balance and entropy, including zero-degree IDs. The encoder is frozen throughout router training. Soft balance uses minibatch estimates; hard load reporting is training-wide. No balanced-soft-loss guarantee is asserted.

### Local positive objective, including overlap

For fixed membership sets M(i), let `S_c={i:c∈M(i)}`. For each directed source edge define `J_ij=M(i)∩M(j)` and

```
alpha_ijc = w_ij / |J_ij|, if c∈J_ij; otherwise 0
d_ic = sum_j alpha_ijc
W_c = sum_i d_ic; W = sum_c W_c
I+ = {(c,i):d_ic>0}; A = |I+|
```

If W=0, local training is undefined and that head stage fails. A chart with W_c=0 has no positive supervision and is reported explicitly. Primary membership is top-one, but this formula also defines a future top-two objective without multiplying an overlapping edge's weight.

Cycle **positive chart-anchor incidences** `(c,i)∈I+` uniformly, rather than promising a contradictory simultaneous chart-mass draw. Given an incidence, sample j with `alpha_ijc/d_ic`. Multiply its positive loss by

`v_ic = A d_ic/W`.

At fixed parameters, its expected weighted event mass is exactly

`(1/A) (alpha_ijc/d_ic) (A d_ic/W) = alpha_ijc/W`.

Summing over shared charts restores `w_ij/W` for each retained edge. Excluded edges retain zero local weight and their missing source mass is reported. Every positive incidence appears once before reuse, but zero-retained-degree IDs cannot be called positively supervised. Random reshuffling has this fixed-parameter/full-cycle marginal; it is not a claim that every sequential optimizer update is conditionally i.i.d. unbiased after earlier updates. No importance clipping is allowed. Report weight max/p99, effective sample size and realized chart exposure.

### Independently uniform local negatives and explicit kernel

For each of five negative pair events, independently of the positive event:

1. Draw chart c with probability W_c/W.
2. Draw i uniformly from **all** S_c, including zero-positive-degree members.
3. Draw n uniformly from `D_ic = S_c \ {self, whole family, all original source-positive neighbors in either direction}`.

If D_ic is empty, that draw contributes zero. Do not resample c/i to hide empty-set mass; report its frequency and weight. This choice preserves a declared uniform anchor distribution and makes unsupported local members visible. A chart with W_c=0 contributes no negatives under this objective either.

Set `a=b=1`, `epsilon=10^-6`, `rho=5` and `r_neg=5`. For squared displayed distance s, use

```
q = 1/(1+s+epsilon)
l_plus(s) = log1p(s+epsilon)
l_minus(s) = log1p(s+epsilon) - log(s+epsilon)
```

Evaluate these expressions and loss reductions in FP32; no unspecified q-clipping is substituted. The complete objective is

```
L = sum_(c,i,j) (alpha_ijc/W) l_plus(||y_ic-y_jc||²)
    + rho * sum_c (W_c/W)/|S_c| * sum_i∈S_c
      [1[|D_ic|>0] / |D_ic| * sum_n∈D_ic l_minus(||y_ic-y_nc||²)].
```

A sampled training item is `v_ic*l_plus + (rho/r_neg)*sum_5 independent l_minus`; each update minimizes the arithmetic mean of its 1,024 items, without normalizing by the realized sum of importance weights. Negative anchors do **not** inherit the positive-edge degree distribution. This is a new explicit source-relation objective, not a claim to reproduce the pinned UMAP implementation's effective loss. [Damrich–Hamprecht](https://proceedings.neurips.cc/paper/2021/file/2de5d16682c3c35007e4e92982f1a2ba-Paper.pdf) motivates auditing the actual event distribution, not importing its theorem to this sampler.

The exact synthetic fixture enumerates an eight-node weighted graph with overlapping memberships, excluded cross-chart edges, same-family exclusions and three zero-retained-degree incidences. Total directed graph weight is 28, retained weight 16, chart masses 4 and 12, A=8. Corrected positive expectation and target both equal **3155/1456** for its nonconstant test loss; five-negative expectation and target both equal **3193/528**. Every individual rational event mass agrees, not just their summed scalar loss. Uncorrected cycling has L1 distribution error **1/2**. Zero-positive-degree incidences receive negative mass **1/8**. A second two-node positive graph checks the empty-negative case: empty mass one, negative contribution zero. These are exact rational identities for arbitrary frozen per-event losses and therefore also establish equality of differentiable finite-sum gradients at a fixed parameter value. They do not test stochastic convergence or the future GPU sampler; runtime parity with this fixture is an admission prerequisite.

## 4. Four decoder fits, with claims bound to controls

Routing roster: R0 is the frozen A4M root balanced tree; R1 is the registered affine router on root2; R2 on training-fitted PCA32; R3 on learned32. R1–R3 receive identical router schedules and source events, with their respective frozen features. Root/tree and PCA preparation count. No 768D router, global-objective fifth head or independent-decoder sweep is admitted in the initial roster.

| Head | Frozen input | Frozen local membership/events/weights | Chart input | Identified contrast |
|---|---|---|---|---|
| H1 | PCA32 | R2; identical to H2 | Actual R2 ID | PCA atlas baseline |
| H2 | Learned32 | Exactly H1's R2 event stream and weights | Actual R2 ID | H2−H1: learned decoder-feature package under fixed eligibility |
| H3 | Learned32 | R3 | Actual R3 ID | H3−H2: routing package; membership and local target distribution change |
| H4 | Same learned32 | **Exactly H3's R3 event stream and weights** | One learned constant vector | H3−H4 inside R3: chart-conditioning effect beyond the same local objective |

H4 is one global coordinate function, with **no chart-specific transform, centering, scale or normalization**. It can be filtered by R2 or R3 at evaluation without changing its coordinates. H3 and H4 use the same `[32+16]→128→128→2` shape; H4 has one trainable 16-vector instead of 16 vectors, hence **240 fewer active embedding parameters**. No fictitious inactive parameters are counted as matched capacity. This is the intended conditioning intervention; it does not isolate parameter sharing against independent networks.

Use a single training-root mean/RMS normalization, identical across heads. Initialize one constant-chart decoder from PCA features and one from learned features by 1,024 root-regression updates of batch 1,024 on the same training IDs. Clone the latter decoder into H2/H3/H4. All actual-ID embeddings initially equal the learned constant vector, and H4 starts from that same vector, so H3/H4 outputs are exactly identical before local fitting. The shared chart-input weight columns remain trainable. H1 receives the identical initialization policy, not an identical fitted function under different inputs. Remove root regression completely during local fitting. No chart-specific post-transform is used for the primary comparison; a later rendering transform is separately versioned and cannot alter H4's null.

Serialize event-generator versions, graph/membership hashes, seeds, cycle positions and event-stream checksums. H1/H2 and H3/H4 must have identical positive IDs, chart IDs, importance weights and independently drawn negative pair events at each successful update, including skip/empty cases. Reusing a seed without verifying generated events is insufficient. R2/R3 streams intentionally differ; record retained weight, unique positive incidences/IDs/edges, negative exclusions/empty mass and work for each.

**Eligible-reference panels are identical within each claimed contrast.** For each query use the declared router's chart and all reference records with that chart membership. Score unchanged root coordinates inside both R2 and R3 panels and globally. Score H4 inside **both** R2 and R3 panels and globally. H1/H2 are compared only in their common R2 view; H3/H4 only in their common R3 view. An H3 chart evaluated on ineligible records is not a substitute for a matched panel. Root-in-window gains isolate filtering; H3−H4 isolates conditioning; H3−root-in-R3 alone identifies only a local-geometry package. H4-global quality need not be good, since H4 was trained on local events.

Prospective claim ladder:

1. **Validity:** persistent pointwise projection, declared eligibility, exact export parity and complete state/cost accounting.
2. **Learned feature/routing package:** R3 versus nondominated R0/R1/R2 at matched payload. Extra code-stage supervision and work are part of this package.
3. **Conditional chart geometry:** H3−H4 in identical R3 panels; H2−H1 separately tests features under R2. H3−H2 is not a fixed-objective router-only contrast.
4. **Higher internal dimension:** requires a matched `768→512→512→2` code, with identical body, support, source objective, event stream, optimizer, initial body weights and schedules, plus the same affine-router recipe. Learned32 adds 30×513=**15,390 encoder parameters** and 480 router parameters. Report equal-event and predeclared equal-time checkpoints. This is an output-width intervention in this family, not proof that 32D is inherently necessary. It initially concerns routing C/payload; a local-chart dimension claim needs its own geometry comparison.

The initial test may establish rungs 1–3 without rung 4. It must then say **dimension attribution unresolved**. If higher-dimensional attribution remains the scientific question, learned2 has priority over a full late-joint run. The next diagnostic is not automatically charged to an already exhausted allowance.

## 5. Bounded initial screen and complete work ledger

Every trainable code/router/head stage retains fixed half/full checkpoints at **40,960/81,920 successful updates**, with 1,024 positive anchors or incidences per update. Full exposure is **N=83,886,080** positive events per stage. Checkpoints describe the trajectory of one fixed fit, not seed replication. Geometry uses the final registered code/router; half-stage model exports must not be used to create extra unbudgeted router/head fits. Half checkpoints of the respective stages provide learning diagnostics; all primary paired contrasts use the full registered versions.

The code must visit every globally positive-degree allowed support ID; report any graph-zero-degree IDs separately. Local heads visit every retained positive incidence before reuse, not every source ID necessarily. Count actual unique anchors/endpoints/edges, families and positive/negative occurrences per chart. The inherited A4M root is additional training information; these repeated 83.9M events are not 83.9M unique records. New 1M support and evaluation populations remain disjoint under the frozen role manifests.

| Stage | Upper-bound arithmetic before within-batch endpoint reuse | Initial GPU-stage-hour cap |
|---|---|---:|
| Cost/validity pilot and two root initializations | Two 1,024-update initializations =2,097,152 record events; pilot below | 0.15 |
| Learned32 code and cache construction | N positives, 16N=1,342,177,280 negatives, at most 18N=1,509,949,440 encoder endpoint occurrences | 0.40 |
| R1/R2/R3 routers, feature/edge preparation | 3N=251,658,240 positive edges; separate 3N uniform balance/entropy draws; ≤9N=754,974,720 feature-row occurrences | 0.15 |
| H1–H4, with matched event streams | 4N=335,544,320 positives; 20N=1,677,721,600 negative pairs; ≤48N=4,026,531,840 decoder endpoint occurrences | 0.60 |
| Projection, exact panels and serving profiles | Every required control, identical-window and global profiles; population-bound truth reuse only | 0.40 |
| Bounded failure/forecast reserve | Pilot overhead overruns or registered diagnostics, not new fits | 0.30 |
| **Complete initial cap** | **No run is admitted on parameter scaling alone** | **2.00** |

One code stage has at most **2.0286×10^15 dense forward FLOPs**, before backward. Without endpoint reuse its source-row gather volume is **4,638,564,679,680 bytes**. Four local heads have at most **1.83481×10^14 dense forward FLOPs** and **515,396,075,520 bytes** of FP32 32D feature gathers. Independent negative anchors make **12**, not seven, decoder endpoint occurrences per positive item. Actual distinct endpoints can be much smaller, but that saving must be measured.

Deduplicate code-stage endpoints by row ID within an update; gather outputs back into the unchanged event loss, preserving multiplicities and weights. In a conditioned head deduplicate by `(row ID, chart ID)`. Use the same keys for H4 in the primary timing comparison; an optimized row-only H4 serving path may be reported additionally. No cross-update code cache is legal while that encoder changes. After freezing, use **FP32** cached root2/PCA32/learned32 features; logical training caches total **264,000,000 bytes**, plus memberships, row maps and source graph. FP32 loss computation and fixed execution precision must be declared. No BatchNorm/dropout or data-dependent batch normalization is used. A 1M×768 FP32 source matrix occupies 3.072 GB in existing storage; it is not included in the small code cache or claimed to be free.

Before overheads, the code cap requires **56.89 updates/s**, the three-router cap **455.11 aggregate updates/s**, and the four-head cap **151.70 aggregate updates/s**. These are admission requirements, not achieved rates. The original one-fifth-parameters timing argument is withdrawn as evidence that the roster fits.

**Future cost-only pilot, a prerequisite rather than current work:** after resource authorization, time 384 code updates, 192 updates per router and 128 per head with the real event construction, deduplication, transfers, backward and optimizer; include both negative-empty and normal paths. Reset all pilot weights/random states before official fits. Time PCA/root-feature construction, two initialization fits, original-edge partitioning and cache serialization separately. Use the exact already-qualified training-only PCA artifact if its population binding matches; otherwise charge a streaming 768×768 covariance/eigendecomposition fit and deterministic component signs. Time a 65,536-row complete projection and a bounded 128-query×65,536-reference exact-scoring fixture. Qualify cold/warm I/O, peak memory, output parity and sampler parity against the synthetic fixture. Pilot work counts inside the two hours and companion CPU cap.

Forecast the **whole roster** with measured rates, cache/preparation costs and a 1.25 headroom factor. Existing exact truth can be reused only when query/reference/source bindings and ties match; otherwise its construction is included in the forecast. If all required controls/exposures/profiles cannot fit two GPU-stage hours and **16 companion CPU-core hours**, do not start a candidate-only decoder comparison. Report a routing-only endpoint if complete routing fits, otherwise resource limitation. Incomplete or underexposed geometry cannot reject the architecture family. New retained artifacts are capped at **1 GiB**; caches are reconstructible scratch, no copied full embedding dataset. If those limits fail, revise admission before work, not after observing candidate quality.

## 6. Decisions and the single conditional deeper allocation

For routing require at least **10% relative reduction in excluded mass (1−C)** versus every nondominated prespecified control that lies within **±5% mean and ±10% p95 payload**. If no such comparison exists, report the C/payload frontier, not a routing pass. Report p99 and common boundary cohorts regardless. Nominal K is not a load match. R0 is the actual inherited neural tree, not the weaker native-atlas tree.

For chart conditioning register H3−H4 **B15 ≥+0.5 pp** in the same R3 panel, with no more than **−0.5 pp** at B250/B2000 and full tails retained. Separately report H3−root-in-R3, H2−H1, H3−H2 and H3−root-all; none substitutes for H3−H4. Freeze the whole contrast/checkpoint family, including all routing and head comparisons, before quality outcomes and apply the campaign's family-level interval/multiplicity convention. Intervals remain conditional on fixed fits and support draws. Fitted-quality adequacy and exposure are prerequisites to interpreting an unchanged recipe's negative result. Promotion remains unassessed.

Use full-population source truth and complete fractional ties. For each query report `C=sum_eligible w`, `R_B=sum_eligible w*pi_B`, excluded mass `1−C` and eligible-missed mass `C−R_B`. Retain B15/B250/B2000 and 0.01%/0.1%/1% of **full R**, clipped integer budgets, zero-recovery frequencies, conditional recall with **C=0 marked undefined**, inverse-recovery budgets including unreachable values, source-distance excess, collisions and cohort tails. Keep fitted-query/fitted-reference, unseen-query/fitted-reference and unseen-query/unseen-reference panels distinct. A 262,144-reference checkpoint is diagnostic and cannot replace clean1M. No single favorable B15 score closes utility.

The track still requests **two hours initially and at most four additional hours if selected**, maximum **six of the 48 portfolio GPU-stage hours**. Select **one** deeper question prospectively; unused time returns to the portfolio.

**Dimension-first diagnostic:** if the explanation of a routing gain is still higher dimension, run the matched learned2 code and root-equivalent affine router at the same 40,960/81,920 schedule on the same 1M support, with full clean1M routing profiles. This adds one code stage N and one router stage N, not four new chart heads. Use a bounded **1.25-hour request** inside the four-hour ceiling: pilot/preparation 0.15, code 0.50, router 0.15, evaluation 0.25, reserve 0.20. Reuse initial learned32 checkpoints and event manifests, retaining measured end-to-end cost as well as equal-event comparisons. Predeclare now the time-matching rule: save each router every 1,024 updates with its cumulative stage time; let t_m be full code/preparation/cache time and u_m full router time at width m; compare the last saved state within common budget `T=max(t_2,t_32)+min(u_2,u_32)`. Both full codes are available by T, and an earlier completed router keeps its final state. Charge preparation/code before router time; exclude queue waiting and unrelated control fits. Hardware, precision and batch policy must match. This rule depends on measured costs only and adds at most 80 tiny router exports plus one paired profile, not another fit. Report the time-grid discrepancy explicitly. If the initial exports cannot support that rule, the time-matched contrast is unresolved rather than improvised after quality. Admission may reject the forecast. If the diagnostic cannot fit, dimension attribution remains unresolved; do not replace it with a dimension claim from PCA. This diagnostic alone does not identify 2D-versus32D chart-decoder utility.

**Alternatively, fixed-routing joint geometry:** only if dimension attribution is already resolved or explicitly withdrawn, select a single-space full-architecture staged/joint comparison, with **OpenAlex chosen before its deeper outcomes**, up to 2M new support if its registered graph/roles permit and the same inherited A4M root. This is one four-hour card, not a two-space promise. The full code is `768→1024→768`, two residual 768 blocks, `768→1024→64` with SiLU: **3,608,896 parameters**. The 3D decoder is `64→256→256→3`, with per-chart two-layer FiLM (1,024 values) and rank-four middle adapters (2,048 values), K16 affine routing. Shared new state is **3,742,291 parameters**; staged with root **7,287,637**, **29,150,548 FP32 bytes**. This remains a concrete full model, not an assumed successful escalation. A hypernetwork producing 1,024 FiLM values from 32 chart coordinates via width64 costs 69,184 parameters including embeddings versus 16,384 direct FiLM values; it is not used at K16.

The earlier adaptive-membership late-joint proposal is **withdrawn from the registered comparison**. Freezing router parameters alone does not freeze eligibility when geometry gradients change its encoder. Instead export a frozen routing encoder `e_r=e_0` and router `R_0`, and clone a geometry encoder `e_g=e_0` for the joint branch. Every training and unseen point always routes with `R_0(e_r(x))`. Staged uses the same e_0 for both roles; joint changes only e_g. This freezes the actual pointwise routing function, not merely a saved training-membership table.

| Block | Encoder gradients | Router gradients | Decoder gradients | Event/membership status |
|---|---|---|---|---|
| Shared code, 81,920 updates | e_0 from source-code loss | None | None | Global training source stream |
| Shared router, 81,920 | None; e_r=e_0 frozen | R_0 from declared router objective | None | Hard memberships frozen on completion |
| Shared constant-chart initialization, 1,024 | None | None | Root regression only | Training IDs; then clone branches |
| Staged geometry, 81,920 | None; e_g aliases e_r | None | Local loss | Fixed R_0/e_r local events |
| Joint first 61,440 geometry updates | e_g from `L_local+0.1 L_code` | None; e_r remains frozen | Local loss | **Same local IDs/weights as staged**, plus declared source-code replay |
| Joint last 20,480 updates | None; cache frozen final e_g | None | Local loss | Same remaining local IDs/weights as staged |

The staged branch's code loss is constant with respect to its trainable state; no phantom encoder-gradient work is charged to it. Joint code replay uses **62,914,560** positive items, each with 16 negatives. Joint first-phase local fitting has up to 12 encoder endpoint occurrences per item in addition to 18 for replay, before endpoint reuse. Report this work difference and retain a predeclared equal-time comparison as well as equal-local-event endpoints. The full roster consists of one shared N-event code stage, one N-event router, one initialization and two N-event local branches; it does not reuse the original 969,306-update two-space forecast. Planning cap: pilot 0.25 h, shared code/router/preparation 1.25 h, two local branches 1.50 h, projections/profiles 0.70 h, reserve 0.30 h = **4.00 h**, subject to a new complete measured forecast. Companion cap 24 CPU-core hours and 1.5 GiB retained. If the two-space, 4M-reference or original longer-horizon extension is desired, it needs a new allocation; it is not hidden here.

The frozen route copy costs the joint system another **3,608,896 parameters**, **14,435,584 FP32 bytes** and about **7.21 MFLOPs per placement**: total with root **10,896,533 parameters**, **43,586,132 bytes**. Staged can alias the two encoders, joint cannot. These costs are part of its utility frontier. The exact local event and membership hashes must agree between arms, and gained/lost positive and negative event mass must be **zero**. Hard C and payload must be identical; any change is an implementation failure. This comparison asks whether adapting geometry features helps under fixed eligibility, not whether joint training improves routing.

An adaptive-membership joint package could be researched later, but must compare fixed original-membership/pair panels with refreshed panels, separately report gained/lost edge and negative mass, hard C/load and quality at every refresh, and pay its additional cost. It has no guarantee against dropping hard examples. The revised scalar fixture demonstrates the problem even with the new epsilon: a negative-pair step moves z_i from −0.01 to +0.0120409 across a frozen sign gate. Adaptive routing, independent-head sharing and top-two seam sweeps are not additional arms funded by this four-hour card.

## 7. Seam applicability, scale and unresolved failure modes

| Policy | Applicable measurements | Inapplicable or additional work |
|---|---|---|
| **Primary top-one, s=1** | Cross-boundary source-edge exclusion, C/load, boundary cohorts, finite within-chart coordinates, collisions; stable-ID root→chart motion and neighbor turnover | Same-point cross-chart displacement, shared-ID transitions and overlap cycles are **N/A**, never zero. Out-of-membership decoder calls are extrapolation diagnostics only. |
| **Separate top-two, s=2** | Its own hard coverage/payload qualification; admissible shared-ID displacement; transition conditioning and heldout residuals; cycles where overlap graph permits | Requires new memberships, overlap-debiased training and coordinates for both admitted charts. Top-one heads do not become a qualified top-two system by evaluating them twice. |
| **Parent overview/fallback** | Persistent root position, parent→child correspondence; root full-eligibility C=1 under the same exclusions; fallback frequency, root quality and full payload/cost | No cross-chart overlap exists merely because a parent exists. Different dimensions do not have an invertible similarity transition. An automatic fallback rule is not part of the initial service; it would be frozen and scored as a separate policy. |

For a future top-two version, fit transition maps only on shared training IDs with enough independent anchors and checked conditioning; evaluate on heldout shared IDs. Affine fits need at least d+1 affinely independent anchors; counts alone do not guarantee conditioning. Similarities/rigid maps impose different restricted families. A small residual or cycle does not establish a common source-faithful global metric. These transitions are **descriptive alignment diagnostics**, not an implemented navigation operation or continuity guarantee. A navigation policy would need its own specified path, admissibility and latency accounting.

Top-one 2D preplaced raw storage remains **28 bytes/record** under the original format; top-two is **40 bytes in 2D or 48 in 3D**, before indexes and serialization. No full-population hidden-code cache is needed for serving. Time preprocessing, overview, code(s), routing, decoder and transfers cold/warm at singleton and batches 32/256/1024, and account separately for record loading/search/rendering. At K16 a balanced top-one chart still contains roughly R/16 records, millions at 100M. Hidden dimensionality does not remove this density problem or the remaining 2D/3D crowding inside each window.

The best adverse explanation remains that PCA supplies all useful localization, local training/filtering accounts for every apparent chart gain, or the source graph has no useful balanced partition. H4 now makes the second explanation directly testable. Rank collapse, shared-decoder undercapacity, negative-population bias, finite support, disconnected chart components and poor unseen projection remain empirical risks. The new sampler defines the intended objective; it does not prove that objective aligns with source recall. The PoU bounds require a common target/frame and cannot rescue incompatible coordinate teachers. A named partition is not a theorem-backed low-dimensional manifold atlas.

All original artifacts are preserved. The synthetic revision checks completed in under 0.01 s of in-process wall time using standard Python, nice19, one worker, CUDA hidden, all specified thread variables set to one and a 256 MiB address-space limit. No GPU, model, corpus, graph rebuild or queue was used. The initial screen and every runtime pilot remain future prerequisites, not work performed during this research response.
