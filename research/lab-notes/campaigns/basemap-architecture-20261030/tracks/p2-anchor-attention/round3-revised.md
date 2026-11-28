# P2 round 3 revised — emitted geometry and fixed detail workload

**Researcher revision for independent closure; research only, not admitted.** This supersedes the execution details of the frozen [original proposal](round3-proposal.md) while preserving its two-arm scientific question, producer, allocation and useful-effect gates. It answers [R3-1 and R3-2](../../reviews/p2-anchor-attention/round3-review.md); see the [response](round3-response.md) and [revision receipt](round3-revision-checks.json). Producer evidence is frozen to the metadata read at2026-10-30T06:02:50.430038Z, including the report snapshot updated05:58:00.246526 UTC. Primary-paper method checks continued during drafting. Earlier R1/R2 artifacts are unchanged. I read the third-round brief and common contracts, my frozen earlier proposals/reviews, primary papers and small existing fit metadata. I read no developing third-round peer proposal or developing review, loaded no model/corpus/graph arrays, and did no GPU/queue/controller work. [Math](round3-math.md), [primary sources](round3-sources.md), [producer metadata](round3-evidence.json), and a [tiny synthetic check](round3-checks.json) accompany this proposal.

The proposed mechanism is **chart-specific linear source projection before the local32D bottleneck**:24 learned source channels are shared and8 are selected through a separate learned matrix for each named chart. A common decoder produces3D. It costs about123K resident local parameters and competes with an equally sized **full-source gated-value head**. Both receive the original768D source vector; the gate is not crippled by a narrower shared source projection.

For fixed named charts, this is a static family of small MLPs with factor sharing. No runtime hypernetwork or attention is required. The scientific question is whether this conditional specialization gives useful **default-view geometry versus local-placement cost**, not whether a more elaborate name makes a map better.

I recommend a **three-hour initial two-head card**, replacing the first allocation to the previous P2 cards if a retained overview qualifies for reuse. One paired continuation can compete for the remainder of the original six-hour P2 ceiling. This is an alternative inside the portfolio's48hours, not a new tranche. A missing reusable producer defers this particular integration card; it does not license a free root fit.

## 1. What changes from the first two rounds

R1 compresses source x into a common32D code before its anchor/attention computation. A fixed-ID chart cannot recover any direction discarded there. Its revised comparison fairly asks whether dynamic slot mixing helps after that compression.

R2 preserves an injective full-source token bank, applies attention or gating before p32, and gives chart decoders a retained raw-value route. It is the stronger test of **pre-compression attention versus multiplicative mixing**. It also requires a new encoder and a materially larger forward path.

R3 removes that encoder requirement from the local scientific comparison. It asks whether a much smaller, chart-specific source projection suffices for local geometry. It reuses an overview only for the overview API, same-window baseline and post-fit frame registration. Neither its hidden representations nor coordinates are training targets for the local heads.

These are different information/optimization packages. A cross-round score difference would not isolate attention, feature access or conditional projection. The direct R3 pair holds source input, source-pair supervision, chart events, routing and resident local capacity approximately fixed.

A positive full-input local result need not prove that an existing code lost information. A sufficient code can still be harder for a restricted decoder to use. Likewise, two eligible3D chart outputs have only six components; no registered rank48 construction proves an unavoidable32D obstruction for that served interface.

## 2. Alternatives considered and why this one

| Form | Mechanism and limitation | Disposition |
|---|---|---|
| FiLM or generated decoder weights after p32, conditioner sees only p/chart | Every output still factors through p. It can change use of retained features but cannot restore its nullspace. | Not an access repair. |
| FiLM on source coordinates before projection / BatchEnsemble-style source and output scaling | Changes chart-specific source nullspaces very cheaply; the resulting matrix need not have rank one. Its diagonal source factorization depends on the embedding basis. | Serious cheaper alternative, not rejected; no third fit in this card. |
| Hypernetwork from finite chart embeddings | Can generate different source matrices, but all finite chart weights can be generated before serving. A shared source-side factor can retain a hidden common bottleneck. | Use explicit factors and count them; avoid an unnecessary generator. |
| Input-dependent CondConv-style matrix mixture | More dynamic conditional computation. Its source-side mixture is a gated function; convolutional spatial reuse does not automatically transfer to a single vector. | Deferred; the full-value gate already tests strong input-dependent conditioning. |
| Full per-chart768→32 matrices | Flexible, but16 charts plus decoder require398,339 parameter-equivalent coefficients in the matched dense layout. | Defined compilation/frontier alternative, not an additional training arm. |
| **Shared24 source channels plus8 chart-specific channels, then shared32D mixing/decoder** | Direct source access changes with chart; parameter sharing remains explicit. Each chart is still a lossy32D map and can miss nonlinear local structure. | **Chosen P head.** |
| Full-input conditional MLP784→155→3 |122,399 parameters; its shared155D source projection is wider than P's entire152D linear source bank, so the R2 shared22 objection does not automatically apply. | Valid unfunded alternative; keep claims scoped to the mandatory gated control. |

[FiLM](https://ojs.aaai.org/index.php/AAAI/article/download/11671/11530), [BatchEnsemble](https://arxiv.org/pdf/2002.06715), [HyperNetworks](https://arxiv.org/pdf/1609.09106), [LoRA](https://arxiv.org/pdf/2106.09685), and [CondConv](https://papers.neurips.cc/paper_files/paper/2019/file/f2201f5191c4e92cc5af043eebfd0946-Paper.pdf) supply the conditioning/factorization ideas. Their results do not establish source-neighbor geometry. This source projection trains from scratch; it is not LoRA's frozen-pretrained-weight protocol.

## 3. Explicit local computation

Input x:[768] is the versioned canonical source vector. Its inherited normalization/preprocessing is applied exactly once. Chart IDs are fixed integers0–15. Source attention across arriving records, neighbor retrieval and arrival optimization are absent.

**P: conditional projection.** Learn S:[768,24], A:[16,768,8], C:[32,32], b:[16,32] and one shared32→128→3 decoder:

```text
t_j = concat(x S, x A_j)              # [32]
h_j = t_j C + b_j                    # [32]
y_j = affine128→3(
          SiLU(affine32→128(SiLU(h_j))))
```

The chart-specific A_j reads x before any shared narrow code. A fixed chart's effective source matrix is P_j=[S,A_j]C. Differences P_j−P_k have rank at most8 because they share the final8 rows of C. All named preactivations together depend on at most24+16*8=152 linear source directions. The model is not injective; it is an explicit sharing/specialization hypothesis.

Initialize one source matrix768×32 with named-module Xavier-uniform weights; use its first24 columns for S and copy its last8 columns into every A_j. Initialize C to identity, every b_j to zero, and decoder affines with Xavier-uniform/zero biases. All charts initially share the same P function and specialize through their event gradients. This is not a claim of equal initial functions with G.

**G: mandatory full-value gated control.** Learn G0:[768,77], beta:[16,77], V:[77,768], eta:[768] and W:[768,3],delta:[3]:

```text
r_j = SiLU(x G0 + beta_j)             # [77], full-source controller
g_j = 1 + r_j V + eta                # [768]
y_j = (x * g_j) W + delta            # [3], full raw-value path
```

G0/W use Xavier-uniform, beta/eta/delta are zero, and V starts at zero so the initial gate is one. The controller's first data gradients are initially suppressed while the outer gate weights can move; this is a declared optimization difference. The raw x path remains available. There is no shared22 or p-only value bottleneck.

Both sets of parameters train from scratch on the same scientific events. No R2 bank, hidden Z, teacher coordinate or root code is supplied to either. They differ in specialization, factorization, nonlinear depth, active parameters and optimization. P allocates98,816 parameters to chart-specific source factors/biases; G has1,232 chart-specific controller offsets and a much larger active shared computation. Thus this tests allocating capacity to fixed chart subspaces versus full-value input-dependent gating. It does not isolate conditioning's presence or prove that the selected allocation is necessary.

## 4. Mechanism, failure and what can compile

The [math note](round3-math.md) derives gradients through the selected source factors. For g_h=∂L/∂h_j and [q_s,q_a]=g_h C^T,

`grad_S=x^T q_s`, `grad_Aj=x^T q_a`, `grad_C=t_j^T g_h`.

Shared factors receive all charts' gradients; A_j specializes using its chart events. This can reduce interference or starve local capacity. The router stays frozen and has no gradient. Neither an auxiliary latent loss nor an overlap objective is added unilaterally.

The chosen function class can absorb an orthogonal source-basis change through S→R^T S and A_j→R^T A_j. That is a function-class property, not rotation-invariant Adam training. Unlike diagonal source gating, it does not require the input axes themselves to have semantic meanings.

At release, compute P_j=[S,A_j]C if desired. The sixteen resulting fixed matrices give the same real-arithmetic functions. This can save one small matrix multiplication, but increases local coefficient state from491,532 to1,593,356 bytes and loses the cheap shared24 reuse when two charts are independently evaluated. FP32 reassociation may change coordinates; a dense export is a separately hashed and qualified release, not an asserted byte-identical shortcut. The primary training/serving implementation is factorized.

**Constructive limitation:** all P outputs ignore ker([S,A_1,...,A_16]^T). There are unit-source pairs in this nullspace that also retain identical nearest-centroid memberships and map identically in every chart. A full-value gate can read one such omitted direction. This is a fixed-model ambient construction, not a claim that real data require all768 directions or that a relearned projection cannot select the relevant direction. Its purpose is to keep the projection's compression cost explicit.

A generated chart matrix cannot evade such a restriction if its source-side columns all lie in one shared low-dimensional basis. Conversely, finite chart conditioning can help without attention at all. If P wins, credit its conditional projection/sharing recipe; if G wins, input-dependent full-value modulation is an adequate simpler explanation to pursue before invoking attention.

The math note gives a stronger synthetic limitation on a unit-sphere neighborhood with fixed membership. G can exactly represent a scalar sum of17 input/value interactions whose tangent Hessian cannot equal that of any linear32D projection followed by a smooth decoder. The proof includes the sphere's isotropic curvature term. This is a function-class separation for this projection family, not useful geometry evidence or a lower bound on arbitrary nonlinear32D codes. It strengthens the case for retaining G as the decisive control.

## 5. Overview producer and inherited information

Use the existing native3D OpenAlex producer **openalex-A4000000-w1024-d3-s42, endpoint650874**. Its read-only fit metadata is

`/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/artifacts/fits/openalex-A4000000-w1024-d3-s42/fit.json`,

SHA256 `c4556b688d95286eb278ca76ac99622d1fb707fadef030cd01a745babdd0c1e8`.

The metadata references final inference artifact `model-u650874.pt`, SHA256 `19353ac0eaa0d33097fe1d768243b4549ce2071e810b0096320fa8af51d4a63d`. **No weights were loaded in this research session.** The [evidence capsule](round3-evidence.json) retains paths, hashes, exact support counts, configuration and historical timing.

It reports4,000,000 training rows in3,999,472 families,3,546,371 parameters,14,185,484 FP32 parameter bytes, and4,121.3944 elapsed seconds for that fit stage (about1.145hours). This is a historical producer cost, not a forecast or the complete cost of its graph/preprocessing/projections. Its training recipe includes different negative sampling and AMP; comparing a new local head with its coordinates is a package/baseline utility comparison, not a pure architecture experiment.

Reuse requires matching inference artifact, canonical preprocessing, training-family exclusions and output identities, plus fresh exact timed-path singleton/reorder/mixed-batch/reload qualification. Its recorded reload check alone does not establish those requirements. If published coordinate caches do not match the new query/reference manifests, charge fresh projection. Keep all unknown upstream encoder exposure explicitly unknown.

The new heads use the existing A1M training role and its existing graph. Verify the actual role union with the producer's4M role rather than assuming nesting from names. Even if A1M is nested, the complete F+A release inherits4M basemap exposure. The local-head fit itself sees only its declared1M source/edge information; root outputs enter no local training loss.

If the retained producer cannot be reused/qualified, this three-hour integration card is deferred. A self-contained reconstruction would additionally need a producer fit—historically at least the reported1.145-hour stage on its original setup—its input/graph preparation, projection and qualification. Those costs are not funded here and cannot be inferred from a faster local head. The coordinator can choose the self-contained R2 root discriminator instead.

## 6. Stable windows and the actual user operation

Fit one common16-centroid router in canonical source space on65,536 deterministic IDs from A1M. Use k-means++ with a frozen seed, at most20 Lloyd iterations, empty centers retaining previous values, and immutable chart IDs to resolve ties. Hash centroid bytes and all input/selection manifests. This is frozen training-derived state, not source-neighbor lookup at inference.

Every record has its nearest-two memberships. The default selected chart is nearest-one. Use exactly this router for P/G and the unchanged-root/same-window baseline. No learned-code routing claim is made.

```text
root(x, release) -> retained overview coordinate F0(x)
memberships(x, release) -> ordered two chart IDs, distance margins, flags
place(x, j, release) -> fixed local coordinate if eligible; else ineligible
select_region(rectangle, release) -> unsupported
switch(record, from_j, to_j, release)
    -> canonical destination if eligible, common-ID status, visibility rule
```

The capability is **point-selected named views**, with overview fallback. Selecting an overview rectangle is not supplied by source centroids. At a switch, recenter on the selected record's canonical destination; preserve common IDs, remove departing-only records and add arriving-only records, with optional visibility fading. Do not invent a globally meaningful interpolation between unrelated chart coordinates.

### Emitted-coordinate and alignment contract (R3-1)

**Every primary quality score, contrast, tail, exact-collision count and validity check uses the FP32 coordinates actually returned by the release API, for both queries and references.** This includes the frozen frame or the predeclared fallback. Raw-head geometry is only a labeled diagnostic and cannot satisfy a utility or efficiency-quality gate. The root/same-window baseline uses the unchanged root's own qualified emitted FP32 coordinates. A real nonzero similarity preserves ranks; finite-precision emission need not.

The raw local network evaluates with the registered FP32/no-TF32 path. Export raw coordinates as three IEEE754 binary32 numbers. For a valid frame, promote those exact numbers to binary64 and compute `s*(y R)+t` on CPU, with each three-term row-vector dot accumulated in increasing coordinate order, separate multiplication/addition without FMA, then multiply by binary64 s and add binary64 t. Round each final component once to binary32, round-to-nearest ties-to-even. Store and return those exact three binary32 values. A batch path must reproduce the same emitted values; otherwise the canonical per-record path is used and timed. The release records CPU/runtime/BLAS/compiler versions and the transform bytes.

Map distances promote the emitted binary32 coordinates to binary64, subtract corresponding components, square, and add in coordinate order0,1,2 without FMA. Complete ties are equality under this registered distance arithmetic; fractional tie inclusion remains unchanged. An accelerated index/scorer must match the canonical ranking/tie contract. A deterministic transform can still change ranks or create distinct-input collisions; persistence qualification cannot substitute for emitted-quality scoring.

Before the pilot, freeze one correspondence-ID set per chart: sort eligible A1M training/alignment-fit IDs by SHA256 of the existing role-selection seed2026103034 and tag `R3-frame-v1|chart_id|stable_id`, tie by immutable ID, and take the first min(4096,count). P and G use exactly the same IDs and qualified root targets. No heldout source truth participates. At each retained checkpoint, fit its frame in binary64 from those exact raw-head/root binary32 correspondences: center both sets; use the proper-rotation Kabsch solution (determinant+1); fit the least-squares positive scalar s and translation t. Pin and hash the solver implementation and exact fitted output, then freeze the release transform. This is downstream root-derived alignment information, charged to both complete packages.

The degeneracy rule is prospective: fewer than4 usable pairs; a nonfinite correspondence; source or target centered RMS at most2^-20; cross-covariance smallest singular value at most1e-8 times the largest; nonfinite solver output; or fitted s outside[2^-20,2^20] fails frame fitting. A nonfinite raw head/root or an unqualified serving operation remains an invalid chart/producer under the existing missing-cell rule. **With finite qualified raw coordinates, a degenerate or failed finite frame fit releases the raw-head binary32 coordinates unchanged, flagged `raw-frame-fallback`.** This fallback is a valid, predeclared coordinate frame, not a reason to drop its query mass or reroute. It is frozen before quality and included in primary scores and timing. Any nonfinite transformed emission makes that release invalid; it is not rescued after inspecting quality.

Freeze training-footprint boxes from the exact emitted alignment coordinates. For seam diagnostics, define rho_j as the binary64 RMS of the same root correspondence coordinates around their root mean; normalize an overlap pair's emitted-coordinate RMS disagreement by sqrt((rho_j^2+rho_k^2)/2). A nonfinite or at-most2^-20 denominator makes that seam diagnostic undefined with its affected mass reported; it does not alter source-neighbor scores. Heldout overlap IDs are frozen separately from frame fitting. Report frame/fallback flags, heldout normalized residuals, source/overview boundaries, footprint contamination, payload and appearing/disappearing membership. No universal seam or continuous-pan claim follows.

The bounded fixture uses q=0, a=2^-26 and b=2^-25 followed by translation+1. Raw FP32 values distinguish a from b; emitted FP32 coordinates all equal1, changing B1 recovery from1 to1/2 under complete fractional ties. The [receipt](round3-revision-checks.json) confirms this rounding distinction and the raw fallback. It predicts no actual fitted frame failure.

With nearest-two membership, total reference memberships are exactly2N. Thus average payload **over the16 chart IDs** is N/8:125,000 at1M references and12.5M at100M. The query-weighted default-view mean can differ and tails can be worse. This card tests local neural geometry at1M; it does not establish useful100M window resolution.

## 7. Common training, exact evaluation and decision

### Training contract

Use existing canonical A1M source IDs and the existing graph, without rebuilding neighbors. Restrict original positive edges to endpoints with a shared eligible chart. Sample original eligible edges proportional to their frozen weights, then choose one shared chart uniformly. This counts each edge's mass once. Negative events draw chart ID from the induced positive-chart mass distribution, then two nonself training members uniformly. Cache no trained-encoder features because neither head uses them.

Each committed scientific update has16,384 ordered events:1,638 positive labels1 followed by14,746 negatives0. Original edge weights enter positive sampling once; the sampled BCE terms have unit effective weight, with no second edge-weight multiplication. A counter-indexed stream uses protocol/role tags and little-endian uint64 seed, successful-update, event, endpoint and rejection-attempt indices. Uniform integer draws use rejection sampling; positive-edge draws use the canonical float64 cumulative weights and a53-bit uniform variate. The seeds are2026103031 initialization,2026103032 chart events,2026103033 router/frame fitting,2026103034 role selections and2026103035 uncertainty, with separate component tags. Materialize and hash IDs, original edge weights, sampler implementation and preprocessing before the pilot. Ordered IDs, labels, chart IDs and effective weights enter each batch digest and cumulative SHA256 witness; preserve first/last and fixed intermediate witnesses.

Both heads use mean3D BCE with `q=clamp(1/(1+||y_i−y_k||²),1e−7,1−1e−7)`. No auxiliary32D loss, teacher coordinate loss, overlap objective or adaptive learned-map negative sampler is added. FP32, no AMP/TF32, no dropout, batch statistics or stochastic serving. AdamW uses lr1e−3, betas(.9,.999), epsilon1e−8, global gradient clip1 and decay1e−4 on source/projection/decoder weight matrices only. Chart biases and all ordinary biases are not decayed. Treat chart factor tables as dense parameters with zero data gradients for unused slices; optimizer moment updates/weight decay follow the same global committed-step rule, not a hidden per-chart clock.

The cost-only pilot freezes one common event-slice size from{512,2048,16384}, choosing the fastest completely measured, memory-qualified paired path inside its hard cap; an unmeasured size is ineligible. Use canonical event order for both heads; scale each slice's summed BCE by1/16,384, accumulate gradients and clip/step once per complete batch. The selected slice size and accumulation implementation are hashed before quality work. The pilot measures this exact path, including full committed-state snapshots. Warm up1,024 committed updates, then cosine decay toward1e−5 at the registered full horizon131,072. The initial card retains and reports complete model/optimizer/scheduler/sampler/RNG states at32,768 and the primary65,536, with event witnesses and serving qualifications; continuing retains131,072 and never restarts the schedule. A cost-selected32,768-only result is explicitly a weaker prefix.

Before each attempted batch, preserve the last committed model, optimizer, scheduler, sampler, counter and relevant RNG states. Nonfinite loss, gradients, parameters or optimizer state restores that transaction and retries exactly the same events, arithmetic and learning rate once. Commit the successful count and event witness only after all checks pass. Repeated failure aborts the paired contrast to its last common retained qualified checkpoint; if none exists, there is no paired quality claim. No event is skipped, and reconstructing an unsaved common step is not free.

Require at least1,024 distinct eligible positive endpoints per chart before fitting; at the compared endpoint require≥80% of each chart's training members to receive positive supervision. Report original/eligible edge mass, distinct endpoints/families/edges, repeated events, per-chart work and shared/local gradient norms. Low support or continuing strong learning leaves the tested horizon unresolved, not the family rejected.

### Primary default-view estimand

Use one frozen exposed4,096-query panel and a common clean1M reference role, excluding the union of all known producer/head fitting families and query families. Keep source truth, IDs, preprocessing, weights and family assignments identical. Reuse existing native3D scores only if those exact contracts match; otherwise rescore it. No sealed role is opened.

For each query q, freeze `j*(q)=nearest centroid(q)`, with immutable-ID ties. Let V(q) contain those reference records whose nearest-two memberships include j*. **P, G and unchanged root coordinates all rank precisely this V(q)**. Full-reference source-top-15 truth is never recomputed inside the window. Budgets are15,250,2000 and ceilings of0.01%,0.1%,1% of the full eligible reference count, with actual clipping to |V(q)| recorded. Complete source/map boundary ties use independent fractional inclusion.

The primary is one contribution per query. Ordinary self-weighted queries have weight1/4096; if the existing design specifies unequal inclusion probabilities, use its normalized inverse-probability weights frozen before pilot. Missing necessary design weights block admission. Additional rare strata and chart-balanced summaries remain secondary. Use paired family resampling with2,000 common replicates and the frozen3035/default-view-bootstrap tag, retaining/renormalizing the original base weights in every replicate. These are conditional exploratory95% intervals, not simultaneous confirmation or seed robustness.

Let t_i(q) be each record's fractional membership in full-reference source-top-15, summing to15, and m_i(q,b) its fractional membership among the map's first min(b,|V(q)|) candidates. Define C(q)=sum_{i in V(q)}t_i(q)/15 and R_b(q)=sum_{i in V(q)}t_i(q)m_i(q,b)/15. Report C,R_b,1−C,C−R_b and conditional R_b/C where C>0: exclusion and map-geometry losses add to1−R_b. Report zero/inverse-budget tails, false-neighbor severity, distinct-input collisions and source-region/support-distance/boundary cohorts. C must reproduce exactly across P/G/root/same-window. A valid empty window contributes C=R_b=0.

A missing, nonfinite, unqualified or support-limited chart keeps its assigned positive-weight queries in the planned population. The complete primary is incomplete/unscorable and cannot pass. Report affected query/family/cohort mass. Do not reroute to the second chart or silently renormalize over successes. A descriptive supported-only panel is fixed from common support/event rules before head quality and cannot replace the primary. Operational overview fallback is separately labeled.

### One main question and predeclared outcomes

The primary contrast is **P−G default-view B15**, with the full six-budget/cost profile. Predeclare P−root/same-window and G−root/same-window as local utility contrasts. Root/all remains contextual. No second-view oracle, candidate union or chart-balanced average can satisfy a gate.

- **Useful local geometry:** the candidate head must improve root/same-window B15 by≥0.5pp with paired interval excluding zero. Every broad/relative budget must exclude harm worse than−1pp; zero-B15 must exclude an increase worse than+1pp; supported-cohort B15 must exclude losses worse than−2pp. Distinct-input collision validity remains explicit.
- **Projection quality advantage:** P−G B15≥0.5pp with paired interval excluding zero, plus those harm bounds. This supports this specialization/sharing recipe at its measured cost.
- **Projection local-efficiency result:** P−G B15 lower95% bound exceeds−0.5pp, the other harm bounds pass, P has useful local geometry, and measured p95 singleton **detail-placement latency** is≥20% lower with no B256 throughput regression. This is a local-operation result; new-arrival root+route+chart cost is reported separately.
- **Equivalence/null:** an interval overlapping zero is not equivalence. Tight recall is practically equivalent only if its full paired95% interval lies within[−0.5,+0.5]pp, with the stated other retention bounds. If G wins or P is slower with no useful quality advantage, choose the actual cost/utility point; attention has not been tested by this result.

A P−G advantage without the root/same-window useful-local gate is a relative recipe result, not a useful-atlas pass. Freeze regional/support-distance/boundary cohort definitions from the shared evaluation manifest before the pilot. Use≥128 query families for a cohort's interval-based harm gate; retain smaller cohorts in the primary population and report their uncertainty rather than declaring them safe or removing them. The overall paired primary cannot be replaced by whichever cohort is favorable.

Cheap diagnostics are effective P_j singular spectra/principal-angle overlap, per-chart factor/gradient use, support mass, code/output collisions and the complete heldout rank/tail profile. Factor norms alone are not invariant to reparameterization. A hidden-code or training-loss win is not a displayed-geometry pass. No new global readout is fitted or required to improve before interpreting useful local geometry.

The paired continuation is considered only for adequate support with an active learning curve or a bounded uncertainty that another common horizon can address. It is predeclared continued primary work, not an uncharged diagnostic. Invalid serving, irreparable nonfinite behavior, or convincing domination with adequate exposure stops that unchanged variant. Any additional diagnostic request stays within the coordinator's cumulative15% rule and original ceiling; none is automatically included.

## 8. State, active work and complete serving cost

| Local head | Resident trainable parameters | FP32 bytes | Active parameter elements, one chart | Leading FLOPs, first chart |
|---|---:|---:|---:|---:|
| P conditional projection |122,883|491,532|30,243|60,160|
| G full-value gate |122,579|490,316|121,424|241,152 +768 products|

The counts differ by304 parameters, about0.247%. They do not equate active capacity or actual kernel cost. The reviewer also gives a useful limit on G: each output can be expanded into a linear source term plus77 products of SiLU(linear source) and linear source. Across three outputs, this factors through at most77+77*3+3=311 fixed linear measurements. Full-value access therefore does not mean injectivity, and G does not retain arbitrary768D information. This does not recreate a shared32D control or erase the unit-sphere separation. The expanded form is explanatory, not a required larger export. P's second chart can reuse xS and adds23,296 leading FLOPs; G can reuse xG0 and adds122,880 plus768 products. The comparison is equal events and similar resident parameters, with measured time as an outcome, not padded arithmetic.

Add the frozen producer's14,185,484 parameter bytes, source centroids49,152 bytes plus64 centroid-norm bytes, frame/registry state, preprocessing and software. Source-route dot products add24,576 leading FLOPs. The complete first-arrival root+route+chart estimates are7,168,768 for P and7,349,760 for G before nonlinearities/traffic. The difference is only about2.46%; do not market the local arithmetic reduction as a20% complete-arrival gain.

### One fixed efficiency workload (R3-2)

The existing20% p95 gate uses **warm, host-to-host, default-view vector placement** only. Its input is one already-canonical768D binary32 vector in a preallocated pinned host buffer. Its output is the nearest-one chart ID, membership/fallback flags and exact emitted binary32 local coordinates in a host buffer. The requested chart is always the common router's nearest-one default, recomputed within the call; no oracle, second-view substitution or caller-provided precomputed membership enters this gate. The call includes host dispatch, H2D input transfer, the qualified common router, the local head, raw D2H output transfer, CPU frame/fallback processing, output/flag materialization and synchronization. The overview is resident as part of the atlas but is not executed in this local operation.

The candidate head, router, overview and frozen frame registry are loaded before warm timing. Their state and input/output work buffers stay resident. No xS/xG0, gate, membership, output or prior request result is reused between calls; ordinary hardware caches are warm. Source retrieval from disk, an external encoder and stable-ID lookup are outside this declared vector API, and have separate end-to-end service costs. Inputs are host-resident, not preloaded on the GPU. Timing uses a monotonic CPU nanosecond clock immediately before dispatch and after all GPU work, returned host outputs and CPU frame processing complete. There is no outstanding asynchronous work at either boundary. CPU/GPU reservations, clocks and concurrent workload status are recorded; an interrupted interval is marked invalid, never selectively retained as the primary pass.

Use the first4096 distinct A1M training IDs under the role-selection seed2026103034 and tag `R3-detail-timing-v1`, with immutable-ID hash ties. Freeze ordered IDs, canonical-input hashes, request order and router-default outputs before candidate quality. P/G receive exactly these same requests in this same order. No development-query latency selection is allowed. There are five paired sweeps. For each arm in each sweep, load its resident state, perform exactly one charged, untimed4096-request warmup sweep, then one measured4096-request sweep. Alternate arm order P/G then G/P across the five paired sweeps; loading and warmup remain outside the warm latency observation but inside the card's work ledger. Every one of the20,480 measured request durations per arm enters its pooled nearest-rank p95, at index ceil(.95*N) after sorting. An interrupted sweep makes the complete primary timing set unavailable; do not drop or replace only its slow observations.

The primary singleton ratio is `p95_P / p95_G <= .80`. Do not choose cold, second-view, device-resident, frame-free or chart-balanced cases instead. Report each sweep's p50/p95/p99 and paired ratio as stability diagnostics; the registered pooled ratio alone supplies this gate. No timing-confidence or cross-hardware claim follows from one pinned environment.

The corresponding B256 gate uses those same4096 IDs, contiguous ordered blocks of256, and the same five paired-sweep arm order. For each arm/sweep, load the state, run one charged16-batch warmup sweep, then one measured16-batch sweep. Each batch contains each record's own nearest-one request; keep natural chart frequencies. Use the identical host-to-host boundaries and emitted-coordinate path, including transfer and synchronization. A qualified grouped batch implementation may be used; if only per-record canonical execution preserves output bytes, the B256 call performs that fallback and its entire time is charged. Throughput is exactly20,480 returned records divided by the sum of all80 measured batch-call durations for each arm. Require `throughput_P / throughput_G >= 1`. There is no selection among averages or best repetitions; interruption invalidates the complete timing set.

The two primary timing cases reuse the proposal's existing singleton/B256 measurements; they add no fit or allowance. Cold/warm B32/B1024, explicit second-view placement and complete new-arrival raw encoder-output→preprocessing→root→route→default chart/frame remain labeled diagnostics with their own boundaries. Complete first-arrival cost never inherits this local20% claim. A stable record ID alone is insufficient: an ID-facing service must fetch x or precomputed local coordinates and charge storage/I/O. The local vector API does not promise free embedding retrieval.

Exact batch/order/reload qualification applies to the **timed** root, memberships, all eligible local coordinates and frames. If canonical per-record execution is needed, charge its cost. Grouping by chart or using faster GEMM shapes must not make coordinates depend on the incoming batch. Dense compiled exports need their own release and qualification; ordinary algebraic equality is not byte identity.

Training requires source inputs but no full R2 encoder recomputation or8KiB/record feature cache. At32,768 endpoint occurrences, source input alone is96MiB; a P128-wide activation is16MiB, and each G768-wide gate/value tensor is96MiB. Measure peak memory rather than adding only these examples. A coordinate cache with root plus two chart coordinates, two uint8 memberships and a uint64 stable ID uses46bytes/record before indexes/containers. Otherwise all view members need source input availability and decoding; loading/search/rendering costs are additional to point placement.

## 9. Budget, dependency accounting and recommendation across rounds

**Initial card ceiling:3 GPU-stage hours**, with CPU/search/scoring≤32core-hours, newly retained artifacts≤1GiB and fresh scratch/free-space admission. The current [portfolio admission contract](../../admission-and-budget.md) is binding: first cost probe≤.10GPU-stage hours,1CPU-core hour,30minutes wall,8GiB full process-host peak,8GiB device peak,1GiB new scratch and64MiB retained receipts. Any subsequent cost-only tranche must be selected prospectively inside the existing.15h qualification reservation. Full-card caps are16GiB host working memory,8GiB device memory,2GiB simultaneous new retained-plus-scratch files,1GiB retained, a96-hour wall stop, and the common60GiB per-volume free-space floor. These are prospective ceilings, not measured feasibility. The conditional phase shares the existing40CPU-core-hour whole-P2 ceiling; it does not receive another32hours automatically. Reserve0.15h hard-stop pilot/qualification,1.40h two-head fitting,0.80h projection/profiles and0.65h router/frame construction, I/O, qualification and failure allowance. CPU work is also reported in its separate ledger; the GPU-stage reservation is a cap, not an assertion that CPU clustering consumes GPU time.

The pilot times the complete actual training/serving paths on training/calibration inputs, including sampling, hash witnesses, source loading, snapshots, transfer, optimizer and required fallback. At most512 warmup and4,096 timed updates per arm if the shared hard cap permits; it is not an obligation to overrun it. Inspect no quality outcome, discard pilot weights and restart each scientific fit from its declared initial artifact. The newer portfolio contract requires at least1.25 variable-work headroom, superseding the original1.20 figure. Require forecast `1.25*sum_arm(updates/measured_rate_arm)` plus all complete measured fixed/nonfit work within the card and peak allocated/reserved memory below80% of timestamped available memory.

Two65,536 heads require131,072 updates: a necessary equal-rate approximation of26.01updates/s in1.40h before, or32.51/s after, the binding1.25 allowance. If infeasible, prospectively select both32,768 endpoints from cost only (13.00/s before or16.25/s after allowance), or mark the card resource-limited. Do not drop G, reduce support after inspecting quality, or call one longer head matched.

One **conditional three-hour continuation**, if selected, can extend the same two fits to131,072 with the same router/source population and no new arm. From65,536 prefixes that needs another131,072 total updates; from32,768 prefixes196,608. Recompute measured forecasts from the actual common retained prefix. Reserve the same1.40h continuation fit slot and remaining slots for complete qualification/profiles/failure work. If it does not fit, retain the shorter result. There is no automatic seed, rank, chart-count, source or attention sweep.

The standalone scientific local pair includes its full source-router construction, source loading, events and scoring. The **complete atlas** additionally inherits the named producer, its historical≈1.145-hour fit stage,4M exposure, graph/preprocessing producer dependencies,14.19MB weights and root inference. Those historical costs are reported once, not charged again as new GPU work when the identical artifact is reused. New projection/qualification is charged. If reuse fails, fresh producer reconstruction is outside this3h roster and remains deferred; do not claim a three-hour from-scratch atlas.

**Recommendation:**

1. **First scarce allocation:** this R3 two-head3h card, conditional on reuse qualification, if the immediate priority is useful persistent local windows. It tests a small direct-source alternative before paying for a new full-feature encoder. A useful gate result remains valuable even if P loses.
2. **Attention-specific next question:** R2 remains the preferred independent screen when the owner/coordinator wants to know whether normalized pre-compression mixing earns more than multiplicative mixing. A R3 gain does not require attention; a R3 negative does not refute R2. Its extra encoder work must have its own selected allocation inside48hours.
3. **Archived fallback:** retain R1 as the simpler, design-closed early-code attention comparison. Its fixed-query part is gated pooling and its local interface cannot bypass p32. Prefer it only if the pre-compression test is infeasible and that narrower mixer question remains worth asking.
4. **What changes this order:** failure to qualify/reuse the retained overview favors the self-contained R2 root screen; measured R3 placement cost dominated by input I/O, inadequate local support, or clear superiority of the gate weakens the projection case. A strong P quality/cost win reduces the reason to add attention for this window use case. Evidence of useful routing needs a separate learned-router comparison; none of these local results grants it.

Across all three rounds, the surviving architectural opportunity is access to useful source distinctions in a persistent chart. Attention is one possible mixer, not the evidence itself. The remaining unknowns are trained geometry, deployment qualification/cost, regional coverage, seed/basis/support robustness and useful resolution at dense scale.

