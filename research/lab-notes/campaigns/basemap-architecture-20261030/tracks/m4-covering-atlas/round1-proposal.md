# M4: a persistent overview with a finite lifted atlas

Independent round1 submission, 2026-10-30. Track: creative moonshot / covering and chart transitions. No other track drafts were read. No corpus model was fitted or evaluated. Supporting files: [mathematics](math.md), [primary sources](sources.md), [tiny checks](tiny-checks.json), [standard-library sketch](tiny_checks.py).

## Decision and falsifiable claim

Keep the existing persistent overview, but stop requiring every useful local representation to be another contribution to one averaged coordinate. Give a record a **discrete named chart plus a 2D/3D local coordinate**, and learn explicit transports where those charts overlap. The address is a tuple; charts are never blended into a barycenter. A frozen 32D internal representation supplies information that may be lost in the overview. Source distances remain training/evaluation information, not a replacement serving metric.

The minimal experiment asks whether **joint overlap training improves the geometric compatibility of separately useful charts beyond what post-hoc alignment can explain**, at equal window membership and matched training information. Better B15 is a separate utility claim, requiring the full budget/tail panel. If independent local charts with post-hoc rigid/flow alignment do just as well, the proposed extra joint objective has no demonstrated value. If alignment improves but neighborhoods do not, the result is a navigation improvement only.

This changes the combined serving contract from one global map F to a named atlas A, as permitted by the October 29 window amendment. The overview itself retains F. It does not claim that an atlas is a globally improved Euclidean map, that the source is a manifold, or that adding a discrete index removes local crowding. In particular, the minimal version is an implementable finite system of windows and transforms, **not a certified covering space**.

## What the current measurements require us to explain

The following is the batch2 snapshot at **2026-10-30T02:40:24.265451+00:00**, read with the required logs and reports. All percentages below retain their own populations and query panels; rows are not interchangeable benchmarks.

| Observation | Consequence for M4 |
|---|---|
| Original medium, 4M-trained MONET 2D B250: 62.819% at clean1M, 6.725% at 69,722,800 clean references; original fixed1M-target retention at full clean density 2.454%. | Density is a first-order problem. Splitting a reference population can improve ranking while excluding true neighbors; both effects must be shown. |
| Small-body, 4M-trained native 3D at the primary clean1M panel: B15 +3.237 pp [2.871, 3.615], B250 +4.888 pp, B2000 +0.973 pp; zero-B15 rate −10.840 pp. Latest CPU density panel: clean1M B250 59.062→63.307, clean4M 34.473→40.098, clean16M 15.189→21.159, full clean 5.833→9.681. At full clean, fixed1M-target gain is +1.146 pp [0.736, 1.549] and zero-B15 falls 94.336→86.719%. | Native 3D is already a credible competing intervention. The 3D atlas must beat the same-window native/independent controls; new architecture is not justified by comparing it only to old 2D. OpenAlex paired native3D had no completed scientific result in this snapshot; native3D local detail was registered but pending. |
| H1, 65,536-support, 16 source windows: OpenAlex local geometry versus restricted-root B15 +0.864 pp [0.648, 1.076], with 52.96% source-neighbor coverage. MONET local-geometry +1.382 pp [1.022, 1.751], coverage 49.96%; whole-system local versus root-window +0.190 pp [−0.233, 0.604]. | Existing local gains are modest and can coexist with roughly half of source neighbors being excluded. M4 must hold membership fixed for its mechanism test. Learned routing is deferred to a separately matched experiment. |
| H1 seams: median root→child motion 0.406 root RMS on OpenAlex and 0.636 on MONET; sibling motion 0.446/0.200. Parent fallback changes the view. | A root fallback or camera switch is not a learned compatible transition. We measure native and transported motion, including the final jump to the canonical destination. |
| Completed H1 insertion profile: warm singleton OpenAlex 105.79 ms, MONET 170.67 ms; startup 2.286/13.432 s, 192 MiB source support; reorder, mixed-batch, singleton and reload coordinates byte-identical. | Existing frozen anchor insertion is a viable A baseline with measured state and costs. M4 removes exhaustive support lookup from coordinate placement but pays for a second network and duplicate chart records. Its latency is unmeasured. |
| H1 overview routing at 65K improves coverage 52.96→57.60% on OpenAlex and 49.96→68.95% on MONET; overlap increases payload. H0 256 overview windows: OpenAlex coverage 56.11% / mean 3,963 rows, versus 67.71% / 7,880 with overlap; MONET 79.61% / 3,981 versus 87.38% / 8,094. | More overlap can explain gains without better geometry. Membership count, rows scanned, bytes and union rules must accompany every coverage claim. Coverage is not ranking accuracy. |
| Round2 students approach coordinate-error floors within about 1.04–1.30% yet retain poor source neighborhoods. The short P4 expert recipe is negative, not all chart models. Depth review identified 33,766 unique supervised rows despite many pair events. | M4 uses direct source relation loss and explicit transports, not regression to an average of local teacher coordinates. Unique support and graph exposure are preregistered. |
| A 47.21M-parameter ReLU checkpoint collapses 307 distinct inputs through an all-zero final activation. CPU fitted-window t-SNE benefits greatly from 32D, while tested UMAP scarcely does. | Use a common smooth activation control and collision checks; do not call an activation failure a dimension theorem. Hidden dimension alone has no established benefit. The fitted-window diagnostic is transductive evidence about objective/dimension, not neural generalization. |

Sources: [batch2 report](../../../basemap-universality-capacity/batch2/report.md), [atlas](../../../basemap-universality-capacity/batch2/hierarchy-atlas-report.md), [windows](../../../basemap-universality-capacity/batch2/hierarchy-window-report.md), [seams](../../../basemap-universality-capacity/batch2/seam-report.md), [insertion](../../../basemap-universality-capacity/batch2/insertion-performance.md), [round2](../../../basemap-design-space/round2/report.md), [depth review](../../../basemap-design-space/depth-review.md). The [source ledger](sources.md) records the other required reads.

## Minimal architecture: fixed windows, local coordinates, reciprocal transports

### Inputs and fixed state

Use one existing encoder space per fit: OpenAlex DenseOn-768, or MONET DINO-1536 through the existing frozen PCA-768 and normalization. Fingerprint the encoder, PCA, input normalization and role manifests. The inherited pretrained encoder and historically broader PCA exposure remain declared. “Unseen” means excluded from basemap fitting roles, not unseen by the whole upstream pipeline.

Retain the existing small-body, 4M-training-row overview `g0: [B,768] → [B,2]`. Do not confuse 4M training examples with parameter count: this body has 3,545,346 parameters. Freezing it preserves the owner's persistent overview and avoids spending the pilot on relearning a global frame.

Construct **K=16** deterministic named windows from a balanced axis-aligned tree on training `g0(x)` coordinates. Each point always belongs to its leaf owner; expanded training-calibrated leaf boxes can add at most two more memberships. Resolve equal distances/cuts by fixed chart IDs. Choose expansion from training data only to target mean multiplicity ≤1.25 and hard maximum **L=3**. Save the tree, bounds, tie rules and version. The observed test multiplicity may exceed the training mean, so actual payload must be reported. Finite hard cuts and capped overlap do not establish an open/good cover.

The minimal router uses the overview rather than a learned high-dimensional gate. That deliberately isolates transition learning. Its coverage limitations are expected; all candidate chart arms use exactly the same memberships. Comparing a different learned router to this system would be a separate experiment.

### New learned components

The high-dimensional body `h: [B,768] → [B,32]` uses the native small residual shape:

```text
768 → 1024 → 768 → (768 → 768 + residual) × 2 → 1024 → 32
```

Use SiLU instead of the final-up ReLU, identically in all new-body controls; retain the other native nonlinearities. No batch normalization, dropout or batch-dependent attention is used. This removes the specific dead-final-ReLU construction but does not guarantee collision-free output. The source-neighborhood training objective is the registered pair objective extended to 32 output dimensions, with every sampler and kernel detail logged. Freeze `h` before the initial head comparison.

Each chart head is `f_c: 32 → 128 → d`, with SiLU and a linear output, `d=2` initially. The hidden code actually affects display: `y_c=f_c(h(x))`, not `f_c(g0(x))`. It can distinguish points that share an overview location. A 32D bottleneck could still discard necessary information; the pilot does not assume the high-dimensional loss succeeds.

For each empirically supported overlap pair `(a,b)`, learn one **invertible** `T_ba: R^d→R^d`, with its inverse defining `T_ab`. In 2D use two 1→16→1 tanh additive shears plus rotation, diagonal scale and translation: 103 continuous parameters. The 3D form uses three 2→16→1 cyclic shears and nine affine parameters: 204. Limit each shear's Lipschitz constant and affine scale; report actual Jacobian singular values. An optional fixed reflection bit is selected on training data. A single flow cannot represent disconnected overlap components that require different orientation signs. Record that failure rather than averaging incompatible transforms.

Fit heads with direct source-neighbor attraction/repulsion, plus same-point overlap error and supported triple-consistency error. [math.md](math.md) gives the weighted pair objective, gradients, flow inverse, regularization and calibration rule. Each source pair's total weight is divided across its co-eligible charts, so duplication does not silently multiply supervision. Source-positive pairs sharing no chart are counted as excluded training graph mass. The same valid positive/negative events and weights are used by every chart arm.

### Pointwise serving API

```python
def place(raw_embedding, atlas, requested_chart=None):
    x = atlas.preprocess(raw_embedding)       # frozen; may include PCA
    root = atlas.g0(x)
    charts = atlas.memberships(root)          # fixed tree, maximum 3
    if requested_chart is not None:
        if requested_chart not in charts:
            return OutOfDomain(root, charts, atlas.version)
        charts = [requested_chart]
    z = atlas.h(x)
    return {
        "overview": root,
        "places": [(c, atlas.head[c](z)) for c in charts],
        "atlas_version": atlas.version,
    }

def change_chart(record, a, b, atlas):
    # Membership comes from the record's stored deterministic address.
    assert a in record.memberships and b in record.memberships
    canonical = record.coordinates[b]        # or recompute f_b(h(x))
    transported = atlas.T[b, a](record.coordinates[a])
    return canonical, transported, canonical - transported
```

The selected view ranks references using **only Euclidean distance in that named chart**. Primary evaluation chooses the query's frozen owner, not its oracle-best chart. Other memberships support named window navigation and overlap diagnostics. If a union-of-charts mode is later offered, it must be a separately named result with unique candidates, deduplication, payload and ranking policy; there is no valid unqualified Euclidean distance between arbitrary chart coordinates.

A chart change always ends at the canonical destination coordinate. Repeated composition of transitions is not placement. A transport can move common points or the camera during navigation, but a nonlinear transform does not guarantee that intermediate animation frames have useful neighborhoods. Non-common points need an explicit appearance/disappearance policy. Show and measure the residual jump to the destination. An arbitrary coordinate supplied without source identity/membership has no certified domain oracle and is not accepted by this API.

Adding records changes reference membership lists, but does not change any old record's overview, memberships or named-chart locations. Viewer history selects a named map; it does not choose a hidden sheet that redefines stored geometry. Freeze all model weights, router bounds, transforms, chart names, scales and manifests at release. Measure actual singleton, mixed-batch, reorder, reload and precision parity; mathematical pointwise structure is not a substitute for checking numerical kernels. If batch-shaped GEMMs break the required parity, use a fixed per-point numerical execution path and include its throughput cost; do not claim byte-identical coordinates from mathematical independence alone. Router cut/tie decisions use that canonical overview path.

### Parameters, bytes and compute

Let E be the number of supported undirected overlap components. Counts include biases and use FP32; optimizer and activations are separate training costs.

| Component | 2D | 3D |
|---|---:|---:|
| Frozen 2D overview | 3,545,346 parameters | same |
| New 32D body | 3,576,096 | same |
| One local head | 4,482 | 4,611 |
| One reciprocal transition | 103 | 204 |
| New total, K=16, E=32 illustration | 3,651,104 | 3,656,400 |
| Complete parameters including overview | 7,196,450 | 7,201,746 |
| Complete FP32 model bytes | 28,785,800 (27.45 MiB) | 28,806,984 (27.47 MiB) |
| Dense FLOPs per inserted point, overview+h+3 heads | 14,251,520 | 14,252,288 |

The actual E is reported; 32 is a cost example, not a fabricated overlap observation. Without split components E≤120 for K=16. Transitions are absent from canonical insertion cost and tiny for occasional chart changes. FLOPs count two operations per multiply-add and omit activations, tree routing, allocation and I/O. A single requested chart needs one head. The algorithmic insertion cost is `O(P_g0 + P_h + L·32·128 + K)` with the simple box test, independent of corpus population. There is no source-anchor lookup. Chart ranking still costs `O(|V_c|d)` for a brute-force scan, or index-specific work and bytes if indexed; neither is included in the placement FLOP figure.

For R records, a compact cache with one uint64 ID, one 2D overview and per-membership uint32 chart ID plus d FP32 coordinates uses `16R+(4+4d)·m̄R` bytes before offsets, indices, alignment and version metadata. At m̄=1.25 this is 31 bytes/record in 2D, 36 in 3D; at L=3 it is 52/64. These are lower-level payload counts, not full application RAM. Hidden vectors need not be stored for serving. A 262,144×32 training feature cache is 32 MiB. FP32 MONET PCA adds 4,718,592 bytes for its 1536×768 matrix, plus mean/normalization, and about 2.36 million dense FLOPs for a raw DINO vector. Encoder inference, network transfer, display and candidate search remain separately measured costs.

Model state is small relative to H1's 192 MiB anchor support, but no latency advantage is claimed without measuring complete placement. Training graph/support storage is not included in deployable model bytes and must be reported separately.

## Ambitious version: learned sheet addresses with decoder-mediated transitions

Use `h64: 768→…→64`, K=64 overview windows, and two named local sheets per window, for 128 chart/sheet addresses. A `64→128` linear router supplies frozen discrete scores, masked to a frozen overview neighborhood. Each sheet has encoder `E_cs:64→128→d` and decoder `D_cs:d→128→64`. Source-neighbor loss, reconstruction in hidden space, balance penalties and same-point overlap losses jointly train the system. Freeze the router and return a deterministic top address plus thresholded alternatives, with total membership still capped and all threshold/tie rules stored. Train/calibrate the routing thresholds without development labels. Never average the 2D/3D codes, even if weights are returned.

Transitions `T_ba=E_b∘D_a` are inexpensive decoder/encoder compositions. They are **not automatically invertible**. Exact reconstruction on valid domains would give a cocycle; approximate reconstruction on sampled training points is insufficient. Use held-out value/derivative checks, reject nearly singular Jacobians, and declare overlap components. The paper-derived formulation does not license topological guarantees. A 2D decoder cannot faithfully reconstruct a genuinely high-dimensional 64D region: reconstruction can distort the hidden source geometry, gate collapse can reduce the model to one chart, and extra sheet names can merely partition a crowded map.

The mechanism differs from ordinary averaged experts: multiple addresses remain distinct; a boundary point has explicit coordinate correspondences; cross-chart compatibility is a learned, testable object. It still shares parameters with a conditional-head model, so the strongest baseline is the same 128 heads/router without transition/reconstruction coupling. A learned router's benefit must be compared at equal membership count, payload and source coverage, with an oracle routing diagnostic labeled as unattainable context.

For d=2: h64 has 3,608,896 parameters; each encoder 8,578, each decoder 8,640; router 8,320. New total is 5,821,120, complete total 9,366,466 including g0, or 37,465,864 FP32 bytes (35.73 MiB), before manifests. Each decoder is retained if transitions use it. At L=3, canonical insertion uses approximately `2·(3,540,992+3,604,480+8,192+3·8,448)=14,358,016` dense FLOPs. Evaluating all 128 encoders instead costs approximately 16.47 million FLOPs, and is explicitly charged if latent-evidence routing requires it. Each decoder-mediated 2D transition adds about `2·(256+8,192+8,192+256)=33,792` FLOPs. Cached-record bytes use the same formula with joint window/sheet IDs.

This is an alternative conditional deeper experiment, not an extra promised run. We do not add a full gauge-equivariant message-passing network to the pilot: it would introduce neighborhood dependencies and make the transition claim harder to isolate. Training-only graph messages or fixed learned tokens could be investigated later, but their information and serving contracts would need separate accounting.

## Mathematical reasons to try it, and reasons not to believe too much

An ordinary coordinate-regression ensemble pays for incompatible labels. If equally good chart coordinates are y and −y, their unaligned mean collapses to zero. Keeping chart identity and a transport `T(y)=−y` preserves both geometries. This is the precise failure that M4 changes. It is not evidence that the actual teacher discrepancy is merely a rotation or reflection; source-loss controls must decide that.

The overlap gradient can change local geometry, whereas a transform fitted after freezing chart heads cannot alter their rankings. This gives a clean causal comparison. The reversible shears restrict the transform's capacity to disguise arbitrary point correspondences; held-out error and Jacobian distortion test the remaining flexibility.

However, all constant charts with identity transforms satisfy every transition loss. A chart that merges `(t,s)` and `(−t,s)` as `(t²,s)` cannot be transported deterministically into a chart that retains t; the irreducible MSE is positive. A finite cover does not reduce intrinsic dimension. Sparse overlaps leave transports unidentified; mere connectivity of a chart graph is not sufficient. These are explicit failure constructions in [math.md](math.md).

Three different consistencies matter. Coordinate transitions for the **same point** obey inverse and triple cocycle identities on actual common domains. Tangent parallel transport around **different points** can have curvature holonomy. Lifting a loop in a base space can permute covering sheets through monodromy. We enforce only the first and do not use unexplained cycle error as evidence for either of the latter. A genuine cover requires locally constant sheet multiplicity; these windows usually lack it. The label “finite lifted atlas” is therefore descriptive, not a topological conclusion.

The literature supports explicit chart state and careful overlap modeling: [CAE](https://arxiv.org/pdf/1912.10094), [generative atlases](https://arxiv.org/html/2102.00264v2), [recent atlas selection](https://arxiv.org/html/2610.33577v1), and [finite atlas representations](https://arxiv.org/html/2510.17772v1). Gauge and connection work supply useful transformation laws, with different geometric hypotheses. The [source ledger](sources.md) distinguishes exact results, adaptations and countervailing evidence in nine primary works. None establishes the intended corpus result.

## Future experiment card: initial test, maximum 3 GPU-stage hours

**Question:** do joint overlap transports improve held-out compatibility and local neighborhoods over independent charts plus equally expressive post-hoc transports? Initial space is OpenAlex; there is no claim of cross-domain generality from that choice. No GPU execution is authorized in the present research session.

**Data and information:** use an existing valid 262,144-row training-only support and its source graph, nested in the registered eligible training role, with frozen family and exact-vector exclusions. Reuse an existing graph only if support IDs, metric, normalization and role hashes match. If no such graph exists, explicitly forecast/charge its construction before admitting the test; do not silently use a graph whose endpoints add undeclared training rows. No new corpus or external graph dataset is needed. g0 retains its historical 4M-row training exposure, so this is **not a 262K-total-information experiment**. h and all new heads use only the declared support. PCA/encoder exposure is separately inherited. Log unique graph vertices/endpoints, directed positive edges and effective weights.

Use the existing development query/family roles where compatible, 4,096 fixed unseen queries, and nested 65,536 and 262,144 clean reference panels. Compute/reuse exact source top-15 truth over each **whole declared reference panel**, never over the window. A source “full panel” here is not MONET's full 69.7M-clean population. The bounded fitted-versus-unseen diagnostic uses matched reference density and the same target convention; a fitted teacher score cannot stand in for insertion quality. Do not open any protected reserve.

**Work:** shared h32 pretraining targets 32,768 successful updates with 512 source-positive and 1,536 negative events per update over the complete declared support graph, before chart eligibility filtering. Each main chart arm targets 32,768 updates with identical 512 positive and 1,536 eligible negative events per update (16,777,216 positive events per arm), and checkpoints at 8,192/32,768. Iterate a shuffled eligible edge stream so every support row with an eligible positive receives supervision and every eligible directed edge is visited when the target budget permits. A 15-neighbor directed graph has at most 3,932,160 edges before membership exclusion; publish actual eligible unique edges, positive-hit histograms, unreachable rows and repeated events. Do not replace this with a raw pair-event count. Shared calibration, transition fitting and every failed/skipped step are charged. If runtime prevents the planned dose, label the cell resource-limited; an 8,192-update result alone does not reject this family.

| Arm | Purpose and matching |
|---|---|
| F0: frozen overview, all references; F0-filter: identical overview coordinates restricted to exactly the M4 owner window | Separate global reference context from pure filtering. No new fit. Native3D is included where a completed same-role artifact exists; otherwise mark not tested. |
| I: independent local heads over the common frozen h | Main local-geometry baseline. Same shapes, initialization, eligible events, memberships and head updates as A. |
| P-rigid and P-flow: freeze I; fit transforms only on its training overlaps | Explains seam improvements obtainable without changing any endpoint geometry. P-flow has exactly A's transition family, regularization and overlap exposure. P-rigid is the simplest alignment baseline. Geometry metrics must equal I's numerically. |
| C: local heads with identity overlap agreement | Tests the pressure to force all charts into one frame. Initialize identically to I/A; do not handicap C by imposing random incompatible gauges. |
| A: local heads plus reciprocal flows and supported triple loss | Proposed mechanism. Same positive/negative events as I/C, extra overlap cost measured. A versus P-flow is the transition-learning comparison; A versus I is the utility comparison. |

For P-flow, reuse A's logged overlap index schedule while keeping I's endpoints fixed; allow the same number of transform updates. For a compute comparison, additionally continue I within the charged contingency until its measured training FLOPs match A, or report the unequal-compute frontier if the cap prevents continuation. Equal updates and equal FLOPs are different controls. Model-size differences due to a few thousand flow parameters are published, not hidden. A post-training random rigid change of chart gauge is only an invariance canary; it is not the main quality intervention.

**Overlap adequacy:** preregister at least three independently populated pair overlaps with ≥512 training and ≥64 held-out common points, and one actual triple with ≥128 training and ≥32 held-out common points for a triple-consistency conclusion. Check covariance rank and support distribution, not just counts. If no triple qualifies, evaluate pair transports and mark the cocycle mechanism untested. Do not count graph triangles lacking common records. Training-defined boundary/core cohorts are frozen before evaluation; report failures on unsupported components.

**Quality and navigation:** for each query choose its deterministic owner c and define `C_k=|N_k(source)∩V_c|/k`, `R_k(B)=|N_k(source)∩topB_yc(V_c)|/k`. Then `R_k(B)≤C_k`; conditional within-window retention and the fraction of missing source neighbors are separate outcomes. Score B=15,250,2000 and 0.01%,0.1%,1% of the full reference-panel R (with the registered rounding/capping rules). Do not redefine percentage budgets using the smaller window. Report actual candidate count when a window has fewer than B rows.

Report paired family-bootstrap intervals, recall distribution and zero-retention rate; inverse candidate budgets to reach registered target recoveries including unreachable mass; worst/tail cohorts and source-distance excess; source/map ties, exact and near collisions, occupancy and density. Use the registered strict and tie-aware scoring conventions, not arbitrary ID-selected neighbors as the only truth. On the small panel include RNX and boundary/core stratification. Show per-chart and pooled record-weighted scores, not only the best local chart. Projection on a fixed-target/reference-density ladder tests whether any gain survives crowding rather than moving the population definition.

For transitions report native coordinate change, Procrustes-aligned change, P-flow transported error, A transported error and the canonical endpoint residual; normalize by frozen training radii, show p50/p95/p99 and absolute scale. Report singular-value distributions, inverse numerical error, real triple defect, unsupported overlap mass and animation endpoint jumps. Zero seam error with collapsed chart variance is invalid. Equal endpoint error can still conceal different within-chart neighborhoods, so seam and geometry panels remain separate.

**Declared interpretation:** mechanism support requires a ≥10% relative reduction in held-out normalized overlap MSE against P-flow, with a paired interval excluding no improvement, no worse p95 error and no increased fraction outside the preregistered Jacobian distortion range. Utility support additionally requires ≥0.5 pp unseen B15 gain over I, lower interval above zero, B250/B2000 losses no worse than −0.5 pp, zero-B15 increase no more than +1 pp, and a displayed inverse-budget/tail tradeoff. These exploratory margins are frozen before seeing scores; they are not an adequate-map or promotion threshold. Navigation-only improvement is a narrower useful tradeoff, not increased source fidelity. Confirmation, seed/draw robustness and deployment remain unestablished.

**Forecast, not measurement:** on the coordinator's future designated accelerator, cap the entire initial stage at 3.00 hours: qualification/graph-role preparation 0.25; shared h fit/cache 0.55; I/C/A head fits 1.05 total; post-hoc fits 0.15; projections/truth/scoring 0.65; calibration, I compute continuation and contingency 0.35. Qualification includes a 200-update throughput/memory forecast before full work; if it predicts the complete matched comparison cannot fit, reduce scope explicitly or reject admission as resource-limited. Do not shorten only a losing arm. Forecast CPU work ≤6 core-hours and incremental retained artifacts ≤2 GiB excluding reused registered inputs, with one bounded worker and chunked source reads; actual resource admission belongs to the coordinator. A fresh expensive source-graph/truth build can invalidate this forecast and must be charged.

## Conditional deeper card: maximum 4.5 GPU-stage hours

Advance only if the initial result distinguishes joint transport from post-hoc alignment, or reveals a specific correctable bottleneck. Use 1M eligible support per selected space and the same frozen role logic; compare I and A in OpenAlex and MONET. Target 131,072 head updates, at least 67,108,864 positive events per arm at 512 positives/update, with unique-edge/row exposure and continuation curves. The graph/support change means this is a new information-budget condition, not an extension claiming only more optimizer work. Freeze each common h before the arm comparison. Evaluate clean1M references, plus nested lower-density panels with fixed source targets. Include a preregistered OpenAlex 3D I/A pair to separate dimension from transport; native 3D/global and unchanged-coordinate filtering remain essential context. No promise of a new full-corpus 100M projection fits this stage.

Forecast 4.5 hours: preparation/qualification 0.2; two common h fits 1.3; four 2D head fits 1.4; two 3D head fits 0.5; evaluation 0.7; contingency 0.4. This is conditional on measured initial throughput and reusable compatible graphs/truth. If these fit-time assumptions fail, choose one space or the dimension pair before launching and publish the narrower scope. A single seed in each space does not answer seed/draw variation. A separate new query panel, if authorized for this campaign, can address query selection conditional on those fits only.

The learned 64D/two-sheet model is an **alternative use** of this 4.5-hour slot if fixed routing is the dominant bottleneck. In that case compare its coupled and uncoupled models with the exact same router, returned-address budget and payload; separately evaluate the router against the frozen routing baseline. Do not simultaneously change routing, head depth, decoder loss and training support and attribute the result to topology. Decoder Jacobian/rank failures or extra coverage costs can invalidate the ambitious representation without rejecting the minimal atlas.

At portfolio scale, eight 3-hour screens consume 24 of the total 48 GPU-stage hours; four selected 4.5-hour followups consume 18, leaving six hours for shared qualifications/confirmation/contingency. This is an illustrative **global allocation**, not an entitlement for M4 to run every cell. If M4 receives both slots it consumes at most 7.5 hours, including its stated evaluation stages. The coordinator must remove duplicate baseline costs, select finalists and enforce the total; CPU work and artifacts remain separately budgeted.

## The strongest case against M4 and the next decisive comparison

The most likely explanation is simpler: local windows work because they contain fewer competitors, and independently trained local maps already suffice. A rigid alignment or small post-hoc flow can hide coordinate disagreement at negligible cost. Joint transition loss may then add only a harmful compromise between different useful local distortions. Source data may have high local dimension; “topology” may be irrelevant to the observed neighbor failure. Worse, 32D source training may already lose the information the heads need, and transitions can never restore it.

The minimal next comparison is therefore **I plus post-hoc P-flow versus A with the same h, same windows, same pair stream and equal transform exposure**, retaining the unchanged-coordinate filter and coverage ceiling. If A does not beat P-flow on held-out transition error, or sacrifices source geometry to do so, the claimed coupling mechanism fails at that tested depth. If P-rigid suffices, prefer it. If both I and A improve but match each other, the result supports local conditional maps, not M4's transition idea. If no overlap has enough held-out support, or the planned unique-supervision dose/complete comparison does not fit, the study is inconclusive rather than a universal rejection.

The only current computation is a 121-point synthetic fixture: opposite chart coordinates average to one point; correct transports retain 121; perfect inverse transforms can still violate a triple; constant charts pass consistency while being useless; and a small reconstruction error need not prevent a fold. It proves these cautions and validates algebraic counts. It supplies **no corpus-level evidence in favor of the architecture**.
