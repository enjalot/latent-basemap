# M1: bounded curved routing with frozen tangent charts

**Status:** independent round-1 proposal for adversarial review, 2026-10-30. No GPU work or corpus experiment was performed. The strongest candidate is a small Euclidean–hyperbolic bottleneck that controls named windows and local coordinates. The spherical/product/attention extension is a conditional architecture, not the recommended first expenditure.

The claim to test is narrow: **a bounded negative-curvature factor can improve the coverage–payload tradeoff of reusable windows, or improve a shared decoder's local 3D geometry, beyond a matched Euclidean code and a Euclidean radial warp.** Hidden retrieval quality alone is not success. A better 3D root would be useful additional evidence, but the most plausible payoff is contract A: frozen named charts, source-free insertion and declared transitions from a fixed root.

## 1. What the proposal changes

The current residual MLP puts an ordinary linear 2D/3D head after a large Euclidean body. This proposal inserts a supervised 32D geometry before that head and uses it for a fixed prototype router and off-origin tangent charts. A 16D Euclidean factor can preserve variation that is not tree-like; a 16D hyperbolic factor can separate angular branches if the training relations actually benefit from that bias. The source population is not assumed hierarchical. Its source metric is still the existing embedding-space truth, and no external semantic graph is introduced.

There are three distinct mechanisms:

1. **Hidden supervision:** a product-metric loss changes which source relations the shared encoder learns. This can affect the global Euclidean root through shared weights.
2. **Routing:** distances to fixed prototypes define named windows. This can change exclusion, even with all displayed coordinates held fixed.
3. **Local coordinates:** each chart consumes an off-origin log map, where a bounded curved neighborhood is approximately Euclidean, before projecting to 3D.

A same-origin `Exp → Log → MLP` would cancel. A Poincaré disk also does not turn intrinsic distance into screen distance. Both failures are derived in [math.md](math.md); they are design constraints rather than optional caveats. All final ranks use Euclidean distance in the actual root or named chart.

## 2. Fit to the existing evidence

| Measured observation | What this design changes | What remains unresolved |
|---|---|---|
| Wider MONET model had 307 distinct inputs collapse through an all-zero final up-ReLU | All new arms replace that one final ReLU with LeakyReLU(.01), identically, and census exact collisions | Curvature cannot recover information already lost by a frozen body; any gain from activation must be credited to the common control |
| Native MONET 3D improves clean1M B15 by 3.237 pp at full matched work | Start with genuine 3D output, not a 2D projection of hidden 32D ranks | A 3D display still has substantial dense-population loss; the current OpenAlex 3D result is not complete in the read snapshot |
| First-batch medium MONET B250 falls 62.819%→6.725% at clean69.7M | Local windows may reduce competing populations under a reusable contract | Loading fewer records can exclude truth; the proposed model must report C and C−R separately |
| New small-body 3D density report reaches clean69,722,800: B250 5.833%→9.681% | Supplies a relevant native display baseline and a reason to retain a density ladder | These small-body figures cannot be mixed with the earlier medium-body baseline; no 100M-quality forecast follows |
| Fitted OpenAlex t-SNE windows gain strongly at 32D, while the tested UMAP barely uses dimensions | Hidden geometry and final display objective must have separate diagnostics | This is bounded transductive CPU evidence, not an unseen neural result or proof of a 2D limit |
| Teacher coordinate regression approaches incompatible-target floors but source neighborhoods remain poor | Train directly on source relations in a named chart; do not average independent teacher coordinates | Direct relation training can still fit the wrong surrogate, and a local chart can remain intrinsically high-dimensional |
| Overview routing beats the tested source tree's coverage substantially | Include the retained overview tree as a routing baseline; curvature must beat a strong partition, not just the weak source tree | This may explain away the entire proposed routing benefit |
| Existing frozen atlas needs source-anchor lookup and 192 MiB full support at 65,536 points | Insert with a pointwise network, K fixed prototypes and decoder state; no source-anchor search | This is an architectural cost forecast until complete placement timings are measured |

The latest report statuses and read paths are recorded in [sources.md](sources.md). All new “unseen” claims remain basemap-training-disjoint; upstream encoder exposure and MONET's historical PCA fit remain inherited.

## 3. Minimal architecture: E16 × H16, 16 named charts

Input is canonical normalized x∈R^768: OpenAlex DenseOn768 or MONET's existing DINO PCA768. Preprocessing is frozen. The source encoder is outside this map's inference scope; if an application starts from raw data, its encoder cost is additional.

For a batch of B independent points:

| Tensor/module | Shape | Function |
|---|---|---|
| Residual body | B×768 → B×1024 → B×768, two 768 residual blocks, back to B×1024 | Same width/depth as the current small body; final activation LeakyReLU(.01) in every new arm |
| Latent head | B×1024 → B×32 | Split into e∈R^16 and v_H∈R^16 |
| Bounded hyperbolic map | v_H → h∈H_c^16, ambient B×17 | Orthonormal tangent convention; c∈[.01,1], dimensionless radius √c||v_H||≤4 |
| Hidden code | z=(e,h), intrinsic 32 | Product distance and chart geometry |
| Root decoder | 32→128→3, SiLU hidden | y0(x)∈R³ from the raw bounded tangent code [e,v_H] |
| Frozen prototypes | 16×32 intrinsic coordinates | Chosen from common training anchor IDs and encoded after stage 1 |
| Chart feature | τ_j(z)∈R^32 | Euclidean displacement plus off-origin hyperbolic log transported to an orthonormal frame |
| Shared chart decoder | concat(τ_j, t_j)∈R^40 →128→3 | Learned chart token t_j∈R^8; one shared decoder |
| Frozen frame | rotation 3×3, translation 3, scale 1 per chart | Training-only alignment to root; no evaluation alignment |

The minimum model uses no graph message passing at inference, no batch normalization, no dropout at inference, no population statistics computed on arrival, and no lookup of corpus vectors. Geometry primitives run outside low-precision autocast. Exact source truth is used for evaluation, not placement.

**Prototypes and membership.** Choose 16 common prototype training IDs by deterministic source-space farthest-first on a fixed 32,768-row subset of training support. The same IDs are used by every new arm; encode them through that arm. This is deliberately a simple, shared construction. Report its occupancy skew rather than claiming that 16 windows imply equal payload. Primary membership is the nearest prototype; a separately frozen overlap condition assigns a record to its two nearest prototypes. Distance ties use stable prototype ID. Overlap doubles per-record chart membership, not necessarily per-query payload.

For chart j, W_j is the set of records whose fixed membership contains j. A query chooses its primary chart by the same frozen rule; an explicit user-selected chart ID is also allowed. Every eligible reference is displayed using the **same** function y_j. We never rank coordinates from unrelated frames against one another. Window membership can be computed when a record is inserted and retained as IDs; it does not change when another record arrives.

A chart's root marker is the root coordinate of its prototype, with a training-only radius/outline descriptor. That does not guarantee that its root-view footprint is contiguous. Measure root-view dispersion and overlap, and show multiple membership rather than quietly equating a hidden Voronoi cell with a rectangular screen window. A named window is selected from the overview; its internal geometry is a separate view.

**Inference API.**

```python
state = load_frozen_map(version)  # includes preprocessing, weights, c,
                                 # prototypes, tokens, frame transforms, policy
overview(x) -> float32[3]
route(x, overlap=1_or_2) -> chart_ids, distance_margin, radius_flags
project(x, chart_id) -> float32[3]  # same x + same named chart => same coordinate
place(x) -> {root, primary_chart_id, primary_chart_coordinate, version}
```

`project` does not fetch neighbors or optimize. Query batches and arrival order have no mathematical effect on coordinates. Actual batched kernels can change floating-point reductions, so qualification must compare singleton, permuted, mixed-content, reloaded and canonical padded-batch exports. Use the established exact canonical-batch policy if it is needed for byte-identical published coordinates. A global coordinate is contract F; a chart coordinate is contract A. No T path is hidden inside this API.

Minimal forward pseudocode (all norms/reductions are within a row):

```python
def encode(x):
    raw = latent_head(body(frozen_preprocess(x)))  # [..., 32]
    e, a = split(raw, [16, 16])
    r = norm(a)
    v = (4 * tanh(r / 4) / r) * a                # analytic limit at r=0
    c = .01 + .99 * sigmoid(curvature_logit)     # initialize c=.25
    h = exp_origin_orthonormal(v, c)             # [..., 17], geometry precision
    return e, v, h, c

def place_one(x, requested_chart=None):
    e, v, h, c = encode(x)
    root = root_mlp(concat(e, v))
    distances = product_distances((e,h), prototypes, c)  # [16]
    ids = stable_top_k_smallest(distances, overlap_policy)
    j = ids[0] if requested_chart is None else requested_chart
    local_h = log_at(prototypes[j].h, h, c)
    local_h = transport_to_origin(local_h, prototypes[j].h, c)[1:]
    tangent = concat(e - prototypes[j].e, local_h)        # [32]
    chart_raw = chart_mlp(concat(tangent, chart_token[j]))
    chart = scale[j] * rotation[j] @ chart_raw + translation[j]
    return root, ids, chart
```

The same tangent radial cap is applied to the second 16D block in **all three** minimal arms; c=0 in E32 changes the metric, not this cap. There is no row/batch renormalization. Freeze the post-training latent moments used by the scale penalty; they are diagnostics/state, not arrival-dependent normalization.

**Training phases.**

1. Train the body, latent head and root jointly on the existing source pair stream: `L_root + λ_M L_metric + λ_norm L_scale`. All arms use the same relation targets, positive events, negative events, successful-update schedule and loss guards. λ_M is fixed from training-only gradient calibration. Metric supervision reuses pair events; it adds no new semantic labels or unique records.
2. Freeze encoder/root/curvature. Construct the prototypes and memberships using training support only. Do not refresh routing during chart fitting. This avoids moving chart targets and a hard-router gradient problem in the first test.
3. Fit the shared chart decoder and tokens directly on source relations inside the frozen windows. Replay common-window pairs across geometry arms. Weight overlapping positive edges by inverse multiplicity. Save the actual unique recipients and per-chart exposure. No independent local coordinate teachers are averaged.
4. Fit one similarity frame transform per chart on a declared training-only alignment subset; freeze it. Similarity transforms do not change within-chart ranks. They do not guarantee smooth or low-distortion seams.

The root→chart transition is initially discrete. A fixed linear interpolation can be shown as a diagnostic at t∈{0,.25,.5,.75,1}, but is not claimed useful without scoring every intermediate view. Small movement alone is insufficient.

## 4. More ambitious architecture

The full design uses M=E32×H16×S16, 64 prototypes and 32-dimensional frozen-prototype attention values. Its input body remains the same. A 1024→65 head emits 32 Euclidean coordinates, 16 hyperbolic tangent coordinates and 17 ambient spherical coordinates. Normalize the sphere block with an audited minimum norm; c_H and c_S are positive bounded learned scalars. Sphere normalization and its zero-vector guard are part of validity, not invisible implementation details.

Let a_j(z)=softmax_j(−d_M(z,p_j)²/T), with fixed T and learned prototype values V∈R^(64×32). Then a(z)V∈R^32 is a pointwise context vector. Root input is [e32,v_H16,s_unit17,aV32], width 97, followed by 256→3. A local chart uses 64 orthonormal tangent coordinates, its 8D token and aV32, width 104, followed by 256→3. This is attention to **frozen learned state**, never to other query or corpus records. Its cost is O(KD+K·32), not O(B²).

Prototype locations can be learned during global training through their attention path, then frozen before assigning named charts. The shared decoder and frame rules are as above. Local spherical logs require angular radius below π/2−.05; points failing that rule use the fixed root fallback, and all excluded chart truth is counted. The condition prevents an antipodal ambiguity but can erase the proposed spherical advantage. It is a concrete failure mode to measure.

This variant changes signature, width and attention relative to the minimal model; comparing the two does not identify curvature. Its required matched control has the same attention/tokens/decoder capacity and Euclidean features, with an equal-ambient-width Euclidean65 control favored by one extra intrinsic degree of freedom. A separate E64 result can provide intrinsic-dimension context. Do not describe E64 and the 65-output head as an exact parameter match. Adding a sphere is justified only by a new matched result; a cycle in a source graph is insufficient.

A fully spatially varying curvature field would need a valid metric and geodesic solver, not an independent c(x) plugged into a symmetric distance formula. That substantially different proposal is deferred.

## 5. State, arithmetic and serving costs

[cpu_sketch.py](cpu_sketch.py) calculates counts without importing a numerical/GPU library. At d=3:

| Quantity | Minimal | Full |
|---|---:|---:|
| Shared body parameters | 3,543,296 | 3,543,296 |
| Total scalar parameters + frozen prototype/frame state | 3,587,191 | 3,671,049 |
| FP32 payload for that state | 14,348,764 bytes / 13.684 MiB | 14,684,196 bytes / 14.004 MiB |
| Dense multiply/add FLOPs for one root + one chart | 7,163,392 | 7,316,992 |
| Prototype distance evaluations per inserted point | 16 | 64 |
| Chart decoder state independent of population? | Yes | Yes |

Totals include frozen frame/prototype scalars, not just trainable parameters. Curvature and tokens are learned; minimal prototypes are selected/encoded, not optimized. Small route metadata, radius thresholds, preprocessing scalars, artifact headers and IDs add bytes not in the scalar subtotal. Store another 13 floats per root-marker outline if the UI needs it; this is under 1 KiB minimal/4 KiB full. Canonical MONET PCA1536×768 plus its mean adds about 4.506 MiB, before encoder state. There is no source-support index at serving.

FLOPs omit transcendental functions, normalization, routing comparisons, memory traffic and activation costs; no claim that an acosh costs one cheap FLOP. Minimal code storage is 32 floats per retained diagnostic record, but codes need not be retained in deployment. A root plus two chart coordinates uses 36 bytes/record in FP32, with up to two chart IDs and a stable record ID additionally required. At 100M records this is already 3.6 GB before IDs, tiles, indexes and rendering. Render/cache state is not constant just because network state is.

Training additionally holds gradients and Adam moments: roughly 16 bytes per trainable scalar for parameters, gradients and two FP32 moments, before any master weights, activations, pair batches, source data or graphs. Qualify peak memory at the actual 16,384-pair batch; do not infer it from the small weight file. Decoder-only chart fitting can cache training latent codes (128 MB, about 122.1 MiB, for 1,000,000×32 FP32), then release the cache. The 32,768×768 prototype-selection panel is 96 MiB FP32. These are proposed future allocations, not files created in this research session.

Construction uses O(nD) code projection plus O(n_anchor K·768) common prototype selection and O(nK D) membership assignment. Root+one-chart serving is O(P+KD+D·128) minimal; adding the second chart requires another log map/decoder pass, not a second body pass. Complete timing includes preprocessing/PCA, model load, routing, logs, chart projection, transfers and serialization. Compare cold worker and warm batches {1,32,256,1024}; renderer/network costs are separately labeled. No source search is in the proposed path.

## 6. Mathematical case for and against

The full derivations, gradients, implementation limits and counterexamples are in [math.md](math.md). The useful quantitative design relation is

    ||log_p x − log_p y|| ≤ d_H(x,y)
        ≤ sinh(√cρ)/(√cρ) · ||log_p x − log_p y||,

when x,y are inside a hyperbolic ball of radius ρ. At √cρ=.5 this bound is about 1.042; at 2 it is 1.813; at 4 it is 6.822. Chart-local curvature can therefore be mild even if globally the code uses it. But a 32→3 decoder must still preserve relevant directions. No 32D curvature theorem grants a 3D neighborhood guarantee.

Learned c is also not automatically identifiable. Coordinate scale and decoder temperature can compensate for c, and local collinear pairs supply little curvature signal. Fixing temperatures, normalizing latent scale and comparing a radial-warp control address this alternative without claiming to infer the true curvature of a corpus.

Negative curvature amplifies angular separation and angular error together. Large radii threaten FP32 Lorentz cancellation or Poincaré boundary resolution. Tangent parameterization helps certain optimization failures, but geometry still needs robust pair-distance formulas, a coincidence series, explicit caps and FP64 qualification. Sphere factors add a cut locus and raw-normalization sensitivity. These costs can outweigh any representation gain.

The strongest self-adversarial argument is simple: **a Euclidean code with the same dimension, auxiliary loss, nonlinear radial features and named-chart decoder may achieve everything useful here.** Worse, the existing 3D root's overview partition may already be a better router. If either matched control explains the gains, remove curved geometry and keep only the useful Euclidean component.

## 7. Tiny CPU evidence from this session

The supplied pure-Python script ran at nice 19 with CUDA hidden, all listed BLAS/OpenMP thread variables set to one, a 512 MiB virtual-memory limit and a 10-second CPU limit. It performs no fitting. [Results](cpu-sketch-results.json) show:

- 1,000 synthetic polar pairs satisfy the tested hyperbolic tangent bound; this is a numerical check of the calculation, not a proof over a corpus.
- Analytic angular derivatives agree with finite differences to relative errors below 1.2×10^-10 for three ordinary points. The small-curvature derivative agrees with the area-squared expansion.
- Scalar simulated FP32 Lorentz norm subtraction loses the expected unit residual at large radii; at intrinsic radius 12 it returns zero. Poincaré radius 20 rounds to the boundary. These are scalar arithmetic examples, not GPU-kernel or trained-model measurements.
- The q=.9, a=.99, b=.8 disk example reverses screen and intrinsic nearest-neighbor order.
- Parameter/state and dense-arithmetic counts are reproducible from the same script.

The paper reading notes and this arithmetic are the only new research artifacts; downloaded paper copies were removed after reading, retaining a source hash manifest. No basemap checkpoint, numerical reserve or corpus array was loaded. No package was installed.

## 8. Initial future experiment: 2.5 GPU-stage-hour ceiling

**Identity:** `M1-curved-atlas-screen-v1`, proposed, not admitted. Start on MONET because its matched native 3D context is already measured, while retaining OpenAlex as the first transfer test. Use the existing A1M support of 1,000,000 eligible training rows and its exact registered source graph, common 1M clean unseen references, and the frozen development/family roles. This avoids silently using a 4M graph for a smaller declared support or rebuilding a new graph. It is a mechanism pilot below the old benchmark's 2M promotion support and cannot promote a replacement.

**Three fresh arms, all d=3 and with the same 32D code capacity:**

| Arm | Hidden metric and chart | Purpose |
|---|---|---|
| E32 | Ordinary Euclidean, same auxiliary/source losses | Matched dimension, supervision, activation, decoder and chart baseline |
| E32-radial | Apply a learned bounded radial warp to the second 16D block, then Euclidean distance/log; same one scalar and cap as the curved arm | Tests whether a radial nonlinearity/scale accounts for the benefit |
| E16×H16 | Learned c∈[.01,1], product distance, off-origin log | Curvature candidate |

For E32-radial use w(v)=sinh(√c||v||)/(√c||v||)·v with the analytic zero limit; ordinary Euclidean distances between w(v) are the metric. Root inputs remain the raw bounded tangent vector in all arms. Also retain the untouched native small 3D model and its overview tree as descriptive context; its 4M support and inherited work prevent a pure architecture contrast. A source-PCA32 router may be computed on the same bounded training role as a cheap unlearned baseline, with its extra preprocessing exposure/cost explicit.

**Exposure and work.** Use the current registered full batch of 16,384 pairs, nominally 1,638 positive and 14,746 negative pairs, with the exact manifest-bound kernel/sampler. Register a new common 323,102-update schedule and compare checkpoints at 80,776 and 161,551 successful updates for the initial screen. At the latter point the nominal counts are 264,620,538 positive events and 2,646,851,584 total pair events per arm. These are repeated events, not unique supervision. Audit unique input families and positive/negative endpoints, zero-exposure records, per-chart coverage and dose. The source relation stream must cover at least 95% of the declared support as positive endpoints before an adequately-exposed negative is considered. If not, fix the common sampler under a new identity rather than relabel repeated events as coverage.

Model-dependent rank negatives would otherwise differ across arms. For the primary curvature test use common **uniform nonself training negatives**, generated by a counter-based RNG keyed by update and pair slot. If that negative draw happens to be a known positive edge, keep its sampled negative role, identically in all arms, and audit its incidence on a fixed training-only probe. Do not materialize billions of pair IDs. Retain the existing source graph positive sampling/weights and kernel, and record the negative distribution change. This is a new matched recipe, not a claimed exact continuation of the incumbent. An adaptive rank-window production contrast is separate. Body initialization, latent-head initial tensors, successful updates and λ values are shared where shapes allow. Set λ_M from the E32 training-only gradient calibration and apply it unchanged to the other arms. Record paired-event and fixed-wall-budget views; transcendental overhead means equal updates are not equal compute.

**Three readouts separate the causes.**

1. *Routing only:* hold root E32 coordinates fixed and substitute each router's memberships. Report source15 C, excluded mass, payload mean/p95/p99 and root-coordinate recall. Include the retained overview tree with comparable predeclared window counts. No local geometry is credited here.
2. *Local geometry only:* use the E32 router's frozen W_j for every arm, identical source pair stream and training frame alignment role. Train local decoders and measure final Euclidean distances. This removes changes in candidate eligibility from the chart contrast.
3. *Complete A pipeline:* fit the curved decoder on its native curved windows as a small additional decoder-only stage. Compare actual named-window placement, frame transitions, coverage and total cost. This measures the complete contract but no longer isolates one cause.

The geometry-only diagnostic decoder is not a second hidden serving requirement; the deployed artifact would retain only its selected native-window decoder. Count both during experiment fitting.

**Mechanism and utility gates, to freeze before outcomes.** Primary mechanism is at least a 10% relative reduction in excluded source15 mass versus both Euclidean routers at comparable mean and p95 payload. “Comparable” means both payload statistics within ±10%; if not, report the full predeclared overlap/count curve and keep the primary comparison inconclusive. Do not postselect a window count from development outcomes to manufacture a match. The independent local-geometry contrast seeks ≥0.5 pp unconditional B15 gain with the same eligible references and no >1 pp B250 or >2 pp B2000 harm. Report all budgets/tails even if these planning margins fail. A curved hidden metric gain with no routing or actual display gain is surrogate mismatch, not success.

The payload condition may make the cheap screen inconclusive; the next discriminating test would use training-calibrated balanced offsets or another prospectively specified payload-matching rule, not silently normalize a favorable coverage result. Those offsets would change the router and require their own stability derivation.

**Forecast, not a measurement.** Current small-body native fits take about 67 minutes for 650,874 updates. Linear extrapolation gives ~16.6 minutes per 161,551-update prefix; a 1.5× allowance gives ~25 minutes. Three such stages reserve 1.25 hours. Allocate 0.30 hours to geometric qualification/prototype setup, 0.30 to decoder fitting, 0.25 to projections/scoring held on GPU, and 0.40 to failures/cost uncertainty: **2.50 GPU-stage hours**. Use a short training-only throughput pilot; if the full matched roster does not fit, reduce the **common** successful-update endpoint prospectively and label underexposure, or do not admit it. Do not prune just the slow control after seeing quality.

Suggested companion bounds: 20 CPU-core hours, 0.8 GiB retained new artifacts, peak scratch separately forecast. Existing source truth may be reused only with identical reference IDs, metric, precision and tie manifests. Otherwise charge its construction; no uncounted graph/target preparation. These future CPU bounds are distinct from this session's one-worker/512 MiB rule.

## 9. Deeper future experiment: 5 GPU-stage hours, conditional

The default deeper investment tests **the same minimal mechanism** on OpenAlex and at longer work, not a large signature sweep. Continue the strongest Euclidean control and curved MONET arms from 161,551 to the registered 323,102 endpoint; train that pair on OpenAlex at 1M support to 323,102 with matched intermediate checkpoints. Add one fixed-c MONET diagnostic only if learned curvature is interior and the observed difference could be scale/optimization rather than curvature. Keep its horizon and cost predeclared; it does not replace the primary pair.

Provisional breakdown: 2.6 hours for matched continuation/transfer fits, 0.7 for one bounded diagnostic, 0.6 for chart work/projection, 0.4 for qualification/evaluation, 0.7 reserve = **5 hours**. These rely on the initial measured throughput. If the measured bound is larger, narrow the roster before outcomes and preserve the omitted uncertainty.

Use common clean1M references, then clean4M only after projection/truth cost admission. Keep the original1M source targets fixed in a parallel candidate-growth profile and recompute current-source truth separately. This is the first meaningful competition test for the new geometry. Full 69.7M/92.7M projection is not promised in five hours. CPU scoring/role/preparation bound: 35 core hours; retained artifact bound: 1.2 GiB, with scratch and inherited source graphs separately accounted.

If the minimal mechanism is convincingly positive and the fixed-c alternative already resolved, the coordinator may substitute a **new registered** full-architecture matched pair (curved product versus equal-capacity Euclidean prototype attention) for the 0.7-hour diagnostic plus part of the continuation. That would be a feasibility screen only. The full model's spherical factor, learned prototype motion and larger code are not validated by the minimal model's result.

This track requests 2.5 hours initially and at most 5 conditional hours: 7.5/48 hours if fully selected. Eight tracks cannot each assume their full follow-up. A plausible portfolio admits bounded screens first, then funds only the comparisons with the most remaining discriminating value. This track should lose its follow-up if E32-radial or the overview tree already explains the useful result.

## 10. Evaluation contract and falsifiers

For every final root and named chart retain B15/B250/B2000 and 0.01%/0.1%/1% full-population budgets, actual clipped integers, complete fractional source/map ties, C/R/(1−C)/(C−R), zero and inverse-recovery tails, source-distance excess, source-density/support-distance regions and boundary cohorts. Freeze cohorts from source/training/control geometry before candidate outcomes. Report common-query results and equal-region results without replacing natural-population means.

Keep fitted-query/fitted-reference, unseen-query/fitted-reference and unseen-query/unseen-reference outcomes distinct. A fitted chart evaluated on its training points is not a reusable unseen result. The same query/reference identity panels are needed for paired contrasts. Small-panel RNX/trustworthiness/continuity retain their panel size. Root metrics have all references eligible; named-chart scores include cross-boundary source truth in their denominator.

Required seam evidence: root-to-child and sibling displacement in the frozen displayed frames, overlap neighborhood turnover, interior/boundary recall and payload; p50/p95/p99; chart occupancy and zero-coverage frequencies; chart radius relative to the flattening bound. Report simultaneous same-point coordinates when a record belongs to two charts. A frame fit using a query or reference under evaluation is a validity failure. Coordinate blending is not an accepted repair by default.

Validity also includes finite forward/backward geometry, coincidence/small-c checks, full-radius clamp activity, exact collisions from distinct canonical inputs, batch/order/reload parity and full resident state. Track geometric-branch and encoder gradients separately. If the hidden code collapses or the decoder ignores it, a learned c value is not mechanism evidence.

The initial primary contrast family is curved versus each of the two fresh Euclidean controls for routing exclusion and common-window B15 at the final checkpoint: four contrasts. Use paired identity-family resampling and prespecified multiplicity handling (for example, 98.75% individual intervals for a Bonferroni 95% family guarantee). Earlier checkpoints and all other metrics are descriptive mechanism/utility evidence; do not select the favorable checkpoint as the primary result. Retain the declared harm margins and uncertainty for broad-budget and tail outcomes.

Query-family intervals condition on fixed fits, graph, partition, support draw and reference populations. A seed=42 pair does not establish fit robustness. A second seed is valuable only if funded explicitly; it is not replaced by another bootstrap. Existing protected reserve remains closed. Promotion is **not assessed** in either card.

| Observation | Disposition / next comparison |
|---|---|
| Hidden metric improves; routing and final display do not | Surrogate mismatch; stop claiming a basemap gain, inspect target versus final projection |
| Curved router improves C only by loading more records | Payload confound; one prospectively matched-load comparison, not a win |
| E32-radial matches or beats curvature | Curvature explanation unsupported; retain the simpler Euclidean model if useful |
| Existing overview tree dominates coverage and root coherence | Curved routing unnecessary at this resolution; chart geometry may still be tested on common windows |
| Common-window curved chart improves fitted but not unseen recall | Generalization/decoder support limitation; no inference from fitted success alone |
| Curved chart gains B15 but harms broad budgets or seams | A measured tradeoff, not universal improvement; task-specific follow-up only |
| Curvature tends to its flat bound or factor contributes negligible distances | No useful curved factor in tested recipe; do not label the population nonhierarchical universally |
| Negative at both adequate-exposure checkpoints, with intervals excluding the margin | Reject this bounded recipe; wider signatures/other objectives remain untested |
| Curves still improve or payloads cannot be matched inside the cap | Inconclusive/resource limited; no family-level rejection |

The central falsifier is that curvature supplies no useful final-display or routing improvement over the matched Euclidean radial warp at comparable cost. The narrow positive would be a reproducible, source-truth gain in one of those paths with the other costs visible. Neither outcome settles whether arbitrary populations admit a faithful global 2D/3D map.

## 11. Primary literature and review request

[sources.md](sources.md) contains seven inspected primary papers, exact sections/equations, official implementation notes and the local evidence ledger. The most important literature distinction is between a low-distortion embedding of a **known fitted tree**, a learned metric on arbitrary embedding records, and a frozen Euclidean display function. These are different claims.

The adversarial reviewer should challenge especially: the matched-negative-stream assumption and cost; whether radial normalization leaves curvature identifiable; whether common-window chart training can fairly compare different codes; the route payload margin; numerical behavior near coincidence/caps; root-to-window spatial coherence; and the extrapolated 2.5/5-hour budgets. A useful review should identify which smallest experiment could eliminate the curvature explanation before the expensive density ladder.
