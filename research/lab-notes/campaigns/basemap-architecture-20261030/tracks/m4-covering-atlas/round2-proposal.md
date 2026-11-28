# M4 round 2: three persistent views, one learned choice

**Prospective recommendation:** test complementary 3D coordinate views inside fixed neural-overview windows, with an input-only learned selector choosing one complete view. The decisive result is improvement by the actual selector at unchanged membership and payload. A source-informed oracle or a union of candidates can diagnose headroom but cannot establish this claim. This proposal competes with round 1 for the same M4 allocation; it does not add another allocation.

Round 1 coupled charts through overlap transports. Round 2 deliberately permits different neighborhood arrangements and asks whether their useful differences can be predicted from a new record. There are no learned transitions, coordinate averages, query-time optimization or source-neighbor searches. Persistent named views remain useful even if automatic selection fails, but that would be a different, weaker outcome requiring explicit user choice.

## Why this mechanism merits a bounded test

[Multiple-maps t-SNE](https://www.cs.toronto.edu/~hinton/absps/multimaps.pdf) models a pair's similarity by summing map contributions. That permits different pairs to be well represented in different maps; it does not show that a single map preserves a query's full neighborhood. [Stochastic multiple-choice learning](https://arxiv.org/html/1606.07839v2) supplies a related way to train complementary hypotheses, but evaluates an oracle choice. The proposed adaptation uses whole query-neighborhood training bundles, then trains a separately evaluated selector on actual one-view recall. [Confident multiple-choice learning](https://proceedings.mlr.press/v70/lee17b/lee17b.pdf) reinforces the distinction between specialist oracle success and a usable ordinary prediction; a coordinate map has no automatically calibrated confidence.

The [current evidence](../../evidence/context-update-0406.md) favors a serious 3D control: the exposed native local 3D-minus-2D B15 gains at clean262K are +1.948 pp on OpenAlex and +3.024 pp on MONET. These are contextual results from other settings, not measurements of this proposal. Neural A4M window coverage is also stronger than native H1 coverage in the [earlier exposed comparison](../../evidence/context-update-0336.md). The pilot therefore keeps the neural overview and compares **three 3D views against one equally sized 3D map**. It cannot attribute any gain to merely adding a third coordinate. See the [claim-level source ledger](round2-sources.md).

## Explicit F/A computation and frozen state

Canonical input `x:[B,768]` uses the registered encoder, normalization and, for a later MONET replication, the existing PCA/input contract. Raw and already canonical vectors have distinct API types. This initial screen is OpenAlex only.

1. **F overview:** retain the frozen small A4M 2D neural overview `p=g0(x)`. Its weights, numerical context and earlier training support remain inherited information.
2. **Window:** build one depth-four axis-aligned binary tree on g0 coordinates of the declared geometry-training records. At each node split the axis with largest training IQR at its median, with x-axis tie priority and `coordinate≤threshold` going left. Freeze all thresholds. The 16 leaves partition the whole plane, including extended exterior cells. Degenerate/tied splits are reported; a tree with an empty leaf or fewer than 2,048 training members in a leaf fails pilot qualification. No alternative tree is selected using development quality. All arms use this exact owner function `c(x)`.
3. **Source features:** train one new `h:768→1024→768→(768→768 residual)×2→1024→64` on declared source pairs, then freeze. Define it explicitly: ReLU after the first two dense layers; each residual block maps `b←b+ReLU(Wb+bias)`; SiLU after the final-up 768→1024 layer; final 1024→64 output linear. No batch normalization or dropout. This new shared h is not the inherited g0 penultimate state.
4. **Coordinates:** for each c, store M=3 heads `f_cm:64→128→3`, SiLU hidden activation and linear output. Every member of c belongs to **all three** views `(c,0),(c,1),(c,2)`, even if one view places it poorly. Coordinates are `y_cm=f_cm(h(x))`. Names are stable release IDs, not claimed semantic labels. Do not reorder them using evaluation results.
5. **Selection:** use `[h(x);onehot(c)]` of width 80 in an `80→64→3` SiLU/sigmoid network. It predicts each view's utility. A frozen margin rule chooses one ID before any view payload is loaded. A required linear `80→3` sigmoid selector tests whether the hidden layer adds useful selection capacity.

The bank and selector freeze together in a versioned release. No query changes weights, thresholds, coordinates, frames or another record's choice. The selector uses no source neighbors, query batch, visible-record density, reference lookup or coordinate bank scan. It can evaluate just the selected head; complete reference materialization evaluates all three.

Selection chooses the **entire displayed scene**: every reference in that scene uses the same `(c,m)` coordinate function. Never place each reference in its independently preferred map and overlay those incompatible coordinates. The query-dependent default choice need not define one symmetric global distance, whereas distances inside every named view are ordinary symmetric Euclidean distances.

Freeze a boundary audit before head fitting: along each record's owner-tree path, take the minimum absolute split distance divided by that node's positive training-axis IQR. The aggregate boundary cohort is below the training G tenth percentile of this margin; use the same threshold on evaluation. Preserve the individual owner cohorts and counts. A zero-IQR split is already a qualification failure, not an epsilon-normalized boundary.

The common 64D h is a limitation as well as a control: distinctions lost there cannot be restored by any view or selector. The test concerns complementary readouts of this shared representation, not all possible multiple-map systems.

## Objective and selection labels

Let `l_im` be the sampled source BCE for **one anchor's complete eligible source-neighbor bundle** in map m. Define

`L_D(i)=.8[-.1 log((1/3)sum_m exp(−l_im/.1))]+.2 mean_m l_im`.

The independent bank I instead minimizes `mean_m l_im`. The gradient weight on every D head is at least 1/15, while stronger weights follow the lower bundle losses. Both banks first receive 8,192 mean-loss updates; D uses the displayed objective for the remaining 24,576. I remains mean-loss throughout. They start with identical paired initialization per head; the three heads within a bank have distinct seeds. The smooth minimum targets a whole neighborhood, rather than choosing a different map per edge. It still supplies no rank-recall or generalization theorem.

After freezing geometry, use a separate training-only selector query set S and reference set R_s. Compute exact source-top-15 truth against **all** R_s, then map recall for every view against its fixed owner subset. Define

`U_im=.5 R_im(B15)+.3 R_im(B250)+.2 R_im(B2000)`.

Fit utility regressors with mean squared error. The same chosen view is used at all six reported budgets; there are no budget-specific deployed selectors. For each owner, a simpler fixed rule `m0(c)` uses the highest mean U on selector-training queries. Let a be the predicted-best view. Choose a only when its predicted advantage over m0 exceeds .01 utility units; otherwise choose m0. Ties choose the smallest view ID. A window without selector-training queries falls back to m=0 and is flagged. The .01 margin is fixed now, not calibrated on development utility.

If per-view utility prediction error is uniformly at most eta on a query, regret to the best single view is at most `2 eta+.01`. This conditional bound explains the necessary measurement; it does not assert such an error bound. Oracle utility can be high even when h contains no information about which map wins. The [math note](round2-math.md) proves this and gives a finite example where a three-candidate union attains recall 1 while every individual map, including its oracle, has recall 1/3.

## Strong controls and exactly what they identify

| Arm or policy | Geometry fit | Information and purpose |
|---|---|---|
| F0-all / F0-filter | Existing g0 coordinates, respectively all references or the fixed owner subset | No-fit overview and filtering controls; do not conflate filtering with coordinate learning. |
| W0 | One width-384 3D head per owner | Same frozen h, geometry records, source-event tape and 32,768 successful updates as banks. Its parameters and all-head MACs almost exactly match three width-128 heads. |
| W+ and released W | Refine W0 on the additional source truth used to supervise selectors; then choose W0 or W+ once per owner on selector-calibration queries | Prevents silently crediting extra teacher information to multiple views. Only the chosen single head per owner is served; selection is fixed, not per query. Both checkpoints' fitting/scoring cost is charged. |
| I | Three independently trained heads under mean bundle loss | Same multiple-view storage and selector supervision as D. This is the main clean control for the diversification objective. |
| D | Three heads under the stated bundle objective after warmup | The only I→D geometry intervention is bundle reweighting; no router, support, initialization, dose or selector architecture changes. |
| Fixed, linear, MLP policies on I and D | Geometry stays frozen | Separates merely having several maps from learning a useful record-dependent choice; all policies use the same selector training labels. MLP is the registered default, not whichever policy wins evaluation. |

Per owner, three width-128 heads have 26,121 parameters and 25,728 dense MACs; one width-384 head has 26,115 and 25,728. The entire 16-owner discrepancy is 96 parameters. The MLP selector adds 5,379 parameters. W refinement deliberately gives the simpler map an additional opportunity to use the same teacher information. It is therefore an adverse, stronger control rather than an equal-update claim after the first geometry phase. Report both W0 and released W, all exposure, and elapsed-time frontiers. A D-versus-W win is a **whole trained-view-selection package** result; the matched D-versus-I contrast isolates the diversification objective.

**Diagnostics kept separate from served results:** (1) a utility oracle using actual heldout U to choose one whole view; (2) per-budget oracles, which may choose different views and are not one common policy; (3) an equal-total-candidate union, allocating `floor(B/3)` slots per view plus remainder to ascending view IDs, deduplicating without refill. The union uses at most B candidates but scans/loads all three views, can waste duplicate slots, and is not a coordinate view. We do not use the easier 3B candidate union as a primary comparison. Report unique count, repeated slots and all payload/work. Report source-edge recovery intersections to distinguish useful complementarity from simple rotations of identical rankings.

## Navigation and persistence

The supported product capability is **point-selected named 3D views under a persistent 2D overview**, with deterministic region entry and discrete switching.

```text
root(x, release) -> g0(x)
memberships(x, release) -> [(c,0),(c,1),(c,2)], owner margins, flags
select_view(x, release) -> one (c,m), policy ID, predicted utilities, fallback flag
place(x, (c,m), release) -> f_cm(h(x)) if owner(x)==c; otherwise ineligible
window_registry(release) -> tree, extended leaf rectangles, stable view IDs
select_region(rectangle, release) -> up to four intersected owners' fixed m0 views
switch(record, from_view, to_view, release) -> canonical endpoint or ineligible,
    correspondence status, discrete-switch visibility policy
```

For region entry, rank intersected owners by intersection area with the finite rectangle, tie by owner ID; return at most four with a truncation flag and the omitted-area fraction. Use m0, not a fictitious point selector for empty space. A point rectangle uses its tree owner. Region entry can expose a less useful view than a record-specific choice; audit that gap separately. This registry-only policy is population independent. Empty/overloaded windows are measured; emptiness does not rewrite the registry.

Within one owner, all three views share every record ID. Switching keeps the same selected record highlighted and presents destination coordinates; no frame transport or smooth camera motion is promised. Across owners a record is ineligible at the sibling destination; root is always available and is handled before detail-membership rejection. A version mismatch is an error requiring an explicit release change. Root/detail and unrelated-frame displacement are N/A. Measure source-neighbor turnover, visible membership changes and same-owner overlap availability; do not subtract unrelated coordinate arrays as a seam metric. The missing transition has no effect on membership or canonical placement.

The overview footprint of each named view is exactly its owner's rectangle, so disconnected high-dimensional router footprints are avoided. This accessibility also inherits the overview's source exclusions. Test arbitrary finite overview rectangles for returned-view count, omitted area, actual payload and source/overview boundary crossings. No fitted map is created for a requested rectangle, and changing selected record does not silently reselect the map while the user pans inside one named view.

## State, insertion and loading cost

| Quantity | Three-view bank, default MLP | Single-wide released W |
|---|---:|---:|
| Complete parameters including g0 and h64 | 7,577,557 | 7,572,082 |
| FP32 model weights | 30,310,228 bytes | 30,288,328 bytes |
| Parameters touched for one selected point, including both bodies | 7,168,328 | 7,180,357 |
| Dense forward FLOPs for selection and selected coordinate | 14,318,720 | 14,342,400 |
| Dense FLOPs to materialize complete reference coordinates, no selector needed | 14,342,400 | 14,342,400 |
| Stored canonical coordinate/ID/owner lower bound | 56R bytes | 32R bytes |
| One complete window payload, shared ID+one 3D coordinate | 20 times actual owner population | same |
| Memberships per record | 3, all in one owner | 1 |

Counts exclude nonlinear operations, preprocessing, storage framing, search indexes, root and owner registry metadata and loader overhead. The full three-view cache at R=69,722,800 is 3,904,476,800 bytes versus 2,231,129,600 bytes for W, before those additions. It need not store h64 per reference; a geometry-training h64 cache for 262,144 rows is 64 MiB. Multiple arm/checkpoint caches used in research are additive and must be deleted only under the experiment's retention policy, not omitted from peak-state accounting.

One selected window costs 20|V_c| bytes including IDs and one 3D coordinate; loading all three costs 44|V_c| with shared IDs, or 60|V_c| as three independent complete payloads. The equal-B candidate union still pays all three scans and loads. At balanced 1M population, average one-view payload is about 1.25 MB; at 100M with K=16 it is 125 MB. Thus K=16 is a mechanism screen, not a proven end-state window granularity. Report mean, p90, p99 and max actual payload. The earlier H1 insertion timings and anchor-state bytes do not describe this neural path. Later MONET would additionally carry its PCA state/arithmetic; no encoder or PCA cost is hidden inside these counts.

## Executable initial recipe and information ledger

This is future work only. No corpus, checkpoint, source graph, CUDA process, queue or controller was accessed to prepare the proposal.

**Roles.** Use one OpenAlex geometry support G of 262,144 declared training records, one disjoint training-only selector-query panel S of 16,384 and a disjoint training-only selector-reference panel R_s of 65,536. Split S deterministically by family hash into 12,288 fit and 4,096 calibration queries. Distinct new input union is 344,064 only if those exact disjointness checks succeed. Source labels for S are extra supervision, not free evaluation. The frozen 4M parent's known support, PCA/upstream encoder provenance and unknown overlaps remain disclosed; 344,064 is not total lifetime information. Evaluation uses 4,096 independent clean query families and nested clean65K/clean262K references, disjoint from the new training union. Existing compatible panels/graphs/truth may be reused only after role/hash verification. Missing compatible assets require an explicit priced build in the future preparation slot; none is built now.

**Common h.** On the declared G-only graph, replay 512 original positive edges and 1,536 negatives per update for 32,768 successful updates. Uniform positive-edge sampling uses fuzzy weights as targets, not sampling weights. Negatives sample declared eligible G records excluding self, known positive neighbors and prohibited duplicate families. Use `q=1/(1+r²)`, clipped BCE at 1e−7, uniform original-event mean. g0 remains frozen. Cache frozen h64 after this stage. No source endpoint outside G enters h fitting.

**Head tape.** For 32,768 successful updates, cycle shuffled nonempty eligible anchors in G without replacement, 32 anchors per update. For each anchor use all of its source-graph top-15 positives that share its owner. Sample three same-owner negatives per eligible positive, excluding self, known positive neighbors and duplicate families. Rejection sampling uses a counter-based seed; fail qualification if a leaf cannot supply eligible negatives. A graph positive whose endpoint leaves the window is excluded, not replaced by an invented closer positive. Anchors with zero eligible positives receive no bundle update; report their fraction and owner distribution. Normalize each anchor's loss by its own `4|P_i|`, then average 32 anchors. Report the realized positive count, at most 15,728,640, and exactly three times as many negatives per arm, together with distinct graph vertices/edges, anchor cycles, owner hits, and each D head's effective gradient-weighted exposure. Every I/D head is evaluated on each original bundle; counts are per **arm**, not 15.7M per individual chart. W0, I and D replay the same tape, use the same fixed h, owner mask and kernel. I/D share each head's initial weights. W0 has its separately registered width-384 initialization.

**Teacher and selectors.** After banks/W0 freeze, generate exact S→R_s source-top-15 labels and all view utilities once, streaming distances. Each I/D selector uses 4,096 successful updates of batch 128 uniformly shuffled selector-fit queries, MSE mean across queries and three targets. Linear and MLP policies receive the same labels and update count. No labels or losses from evaluation queries enter fitting. Fit m0 on selector-fit queries. Calibration S is not used to tune the MLP/margin; it reports the oracle-to-policy gap and supplies W's stronger fixed checkpoint choice.

**Information-matched W refinement.** Starting from W0, perform 4,096 more successful head updates with 32 anchors from the same 12,288 selector-fit queries. Positive targets are their exact source-top-15 identities in R_s, filtered to the anchor's owner, target 1; sample three eligible R_s negatives per positive with the same exclusions and event normalization. No h/router gradient. If an anchor has no eligible positive, record and skip it; maintain the same 32 nonempty-anchor batch rule. This uses all available source identities, which is at least as much raw teacher information as scalar view-utility labels. Choose W0 or W+ **once per owner** by higher mean U on the 4,096 selector-calibration queries; ties and empty calibration owners choose W0. Only that chosen head is released. This changes optimization/dose and is charged; report W0, W+ and final W separately so selection cannot hide refinement harm. D/I remain the precisely matched objective contrast.

**Optimizer/numerics.** All new fits use AdamW `(beta1,beta2)=(.9,.999), eps=1e−8, weight_decay=0`; h peak LR=1e−4, geometry heads/refinement=1e−3, utility regressors=1e−3. Warm up for min(512, total_updates/8) successful updates, then cosine decay to .1 peak. Global gradient norm cap 10, with clip fraction reported. Use FP32 forward/backward/loss, no AMP in the first qualification. A failed nonfinite attempt counts against wall time and does not advance the event tape; a reproducible nonfinite repeat stops that cell. Random seed base 2026103042, with recorded counter namespaces for support splits, head initialization, positive/negative tape and selector order. Checkpoint at 8,192/32,768 for heads and 1,024/4,096 for refinement/selectors; outcome-dependent early stopping is not allowed.

**Qualification.** Before full fitting, run 200 update equivalents to measure complete preparation, h, each head arm, selector-label generation, W refinement, projections and scoring throughput. Check scalar/tensor loss and gradient parity, zero-distance and clipping cases, identical I/D mean-warmup behavior, selector decisions without reference access, singleton/batch invariance, finite outputs and integer/tie budget rules. Include failures and initialization in the forecast. A 3h-infeasible full comparison is resource-limited; do not silently remove W, I or selection-label costs.

## Initial 3.00 GPU-stage-hour cap and one conditional follow-up

GPU-stage time includes preparation that occupies the stage, all fits, failed attempts, teacher/source-distance work, projection, scoring and retained controls. The following is a forecast to qualify, not a measured runtime:

| Initial stage | Hours |
|---|---:|
| Role/graph compatibility, 200-update numerical/throughput qualification, tree freeze | .20 |
| Common h64 fit and frozen feature generation | .55 |
| W0, I and D head fits, all mandatory | .80 |
| Exact selector source labels and frozen-bank utility labels | .50 |
| Linear/MLP selectors, W refinement and fixed W choice | .20 |
| Both reference densities, all six budgets, fixed/served/oracle/union and tails | .65 |
| Contingency for admitted bounded diagnosis | .10 |
| **Total ceiling** | **3.00** |

Forecast peak incremental GPU working state ≤2 GiB with streamed source and coordinate distances; reused input storage and research checkpoint/cache retention are separately counted. Never materialize a 16,384×65,536 full matrix (4 GiB) or 4,096×262,144 full matrix (4 GiB). Forecast CPU preparation/scoring ≤6 core-hours using a bounded worker; IO and CPU time remain separate measured resources. The first checkpoint may use one diagnostic within the portfolio's 15% ceiling and this 3h total; the .10h contingency alone is not permission to exceed either. Reduce optional plotting, union breadth or source-edge-overlap plots first. Do not replace a mandatory matched fit with a misleading partial winner.

**Single conditional follow-up, cap 4.50 additional hours:** only if D's actual policy has promising utility or its oracle-to-policy gap grows from clean65K to clean262K, test **selection under reference-density change with geometry held fixed**. Keep g0, tree, h and both I/D banks/W0 fixed. Expand R_s to a training-only 262,144-reference panel containing its original 65,536 records and remaining disjoint by family from G, S and evaluation. The new distinct input union is then 540,672 when the role checks succeed, plus inherited information. Use the same S queries, refit the same selectors and the corresponding W refinement/checkpoint choice from W0, then evaluate against a new clean1M reference panel and the same fixed original clean65K target-neighbor cohort as well as fresh full-panel truth. Score the old and new frozen policies on identical 1M coordinates to isolate calibration; do not retrain geometry or change K. This answers whether the low-density policy chooses the wrong view at higher density. It does not test whether more source-support geometry helps. No useful oracle headroom and no served benefit ends this branch.

Follow-up allowance: .40h compatibility/qualification, 1.40h exact training/evaluation truth and streaming labels, .40h selectors/W refinement, .80h complete reference projection/cache construction, 1.10h scoring and tails, .40h contingency =4.50h. All new truth/reference exposure and cache growth are charged; compatible inherited assets are logged. No automatic 3D/2D grid, second domain, K sweep or new end-to-end bank is appended. Total M4 maximum is 7.50h if selected within the campaign's 48h portfolio. An unused remainder returns to the coordinator.

## Success, failure and what remains unknown

Use registered full-reference B15/B250/B2000 and 0.01%/0.1%/1% budgets, actual integer clipping and source/map tie mass; fractional budgets never shrink with window size. Report full recall, C, excluded mass, R/C where defined, zero-B15, lower-tail recall, inverse-budget target curves at `{1/15,3/15,5/15,10/15,1}` and unreachable mass. Bootstrap paired query families, with 2,000 replicates and seed 2026103043, keeping all maps/densities of a family together. Confidence describes this trained seed/support; it does not measure training-seed uncertainty. For simultaneous bounds, orient the three utility differences, B15 difference and negative zero-B15 difference so larger is better. From the five-vector bootstrap draws compute each bootstrap standard error s_j; the common one-sided multiplier is the 95th percentile of `max_j((observed_j−bootstrap_j)/s_j)` over positive-SE coordinates. Lower bounds are `observed_j−multiplier*s_j`. Zero-SE terms receive their observed degenerate interval and are checked directly against their margin; if all are zero, all bounds are degenerate. This is a prospective bootstrap procedure, not an exact finite-sample coverage theorem.

The preregistered primary outcome at clean262K is the mean U of the **D-MLP served rule**. Require lower 95% simultaneous bounds above +.005 utility against each of (i) D-fixed, (ii) I-MLP and (iii) released W. Also require D-MLP minus released-W B15 lower bound ≥−.005 recall and upper bound on zero-B15 increase ≤.01. Report all six budget differences; a large-budget-only win with B15 harm is a tradeoff, not the declared success. Clean65K is a density replication, not an opportunity to pick a preferred result. Boundary and worst-owner effects remain explicit; inadequate cohorts are unresolved. For inverse-budget ratios use the p90 of paired ratios on the jointly attainable population, report its size and both unreachable fractions, and never turn unattainable queries into finite caps.

Additional interpretation rules:

* D oracle improves but D-MLP does not: complementary geometry with unresolved or missing selection information, not a deployed win.
* D-MLP improves over D-fixed but not I-MLP: input-conditioned choice helps; the proposed diversification adds no demonstrated value.
* I/D oracle or served policy loses to W: a single wider 3D map may use the capacity better; this is a useful negative result for this frozen-body setup.
* Candidate union wins alone: multi-index retrieval result at measured three-view cost, not a displayed-map result.
* Coordinate diversity or balanced selector use without source-recall gains: no evidence of useful complementarity.
* Missing mandatory comparator, underexposed local components, active learning curve at cap or infeasible full forecast: respectively attribution-limited, underexposed, optimization-limited or resource-limited, not a family rejection.

The strongest surviving idea is that discrete, named coordinate alternatives can preserve different relations without corrupting them by averaging, and one input-only decision may recover some of that headroom. The strongest objection is that the winning map depends on information the query representation or frozen population-independent policy does not contain. The first screen is designed to expose that gap immediately.

The [tiny CPU receipt](round2-checks.json) validates only dense-operation arithmetic, soft-min and clipped-kernel scalar gradients, the strict density flip, similarity-invariant ranks, the equal-budget union counterexample and a 3,375-case selector-regret grid. It provides no corpus-quality evidence, tensor-gradient qualification or production timing. [Execution notes](round2-checks-notes.md) preserve the first receipt and explain the revised fixture and process-memory counters.

**Choice between rounds:** prefer this round 2 screen if the immediate allocation asks for better displayed neighbor fidelity. Prefer the repaired round 1 screen if compatible switches are the primary question. Do not combine their objectives or run both automatically. Native 3D and the wide-head control may make either extra mechanism unnecessary; the portfolio should retain that possibility.
