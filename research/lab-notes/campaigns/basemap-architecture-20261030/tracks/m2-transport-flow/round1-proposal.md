# M2 — A graph-constrained transport atlas

**Independent round-one submission, 2026-10-30. Status: proposed, not admitted or trained.** Supporting files: [mathematics and counterexamples](math.md), [primary-source bibliography/evidence ledger](sources.md), [tiny arithmetic results](tiny-results.json). No other research track's draft was read. No GPU or corpus computation was performed.

The proposed contribution is a frozen atlas whose router learns which high-dimensional neighborhoods can share a window, and whose local map retains high-dimensional information until its final 2D/3D projection. Offline graph-regularized transport supplies router targets. A chart-conditioned invertible correction supplies one constrained family of local maps. Source relations, rather than density matching, decide whether either component is useful.

My confidence is higher in the **routing question** than in a special benefit from flows. A same-input residual head may explain all useful local-placement gains. The initial experiment is designed to expose that outcome. Continuous flows are the more ambitious variant; they earn further work only through measured geometry, transition quality or parameter/cost advantages.

## The mechanism and the exact serving contract

The minimal model reuses the existing small-body 4M-trained 2D overview `f0` and 16D map `g16`. These are two networks, with their full inherited exposure and costs. For canonical input `x:[B,768]`, compute `y0:[B,2]` and `h:[B,16]`. A small router predicts 16 chart probabilities from `h`. The chart network receives the 32D state `(standardized y0, standardized h, zeros)` and the selected chart's 16D embedding. Six affine coupling layers transform that state, then its first two coordinates become the local display. A 3D variant changes the overview output and final selector, not the ambient 32D state.

The higher-dimensional code affects both candidate eligibility and local placement. It can distinguish points that the overview puts in the same place, choose a source-coherent chart for them, and alter their display coordinates through cross-coordinate coupling before the extra coordinates are discarded. A 2D postwarp cannot distinguish exact overview collisions. This is an information-retention argument, not evidence that invertibility is better than a residual MLP.

| API | Input/output | Frozen state and dependence |
|---|---|---|
| `overview(x)` | Canonical 768D embedding → `y0∈R^d` | Existing `f0`, preprocessing, frame. F contract. All references eligible. |
| `route(x)` | Embedding → owner ID, optional second membership, probability/margin diagnostics | `g16`, router, tie rule and overlap threshold. No source neighbor lookup or arrival balancing. |
| `project(x, chart_id)` | Embedding plus a named chart → `y_chart∈R^d` | Same chart-conditioned function for every point in that chart. Membership limits which points are displayed, not whether the function can be evaluated. A contract. |
| `transition(x, chart_id, t)` | Optional ambitious output at a frozen path time | Same chart and initial state, fixed path/solver. Time is an animation parameter until intermediate semantic quality is measured. |

Changing an arbitrary query batch, insertion order or corpus contents does not mathematically change a point's coordinates. Numerical singleton/batch/reload parity must still pass. No batch normalization, test-time stochasticity, adaptive batchwise ODE solver, per-arrival Sinkhorn solve, support lookup or new coordinate optimization is allowed in the F/A API. A failed kernel-parity check requires a canonical rowwise implementation and its measured cost, not a relaxed persistence claim.

Primary local eligibility is `V_c={r:c∈M(r)}` for the query's owner chart `c`. Each point receives one owner and at most one overlap membership under a frozen logit-gap rule. Query and references are projected **under that same chart ID**. Two windows have separate coordinates and budgets; do not fuse their ranks or concatenate unrelated chart frames into a global metric. Inserting a record only appends its fixed memberships/coordinates to the viewer's caches. A viewer index can retrieve already placed records, but it does not define their placement.

The retained overview is unchanged in the minimal study. Therefore this is primarily an A-contract improvement attempt, not a claim of a better global F map. T-contract arrival optimization is unnecessary and is not tested here.

## What is learned offline

**Router targets.** On a registered one-million-row subset of existing training support, cache only `h`, `y0`, stable IDs and reused training source edges. Fit 16 prototypes in the 16D code. Solve the `n×16` entropic transport problem with graph-Laplacian regularization in [math.md §3](math.md), using fixed prototype costs and training-only target masses. Its graph term penalizes neighbors receiving different soft chart assignments; its marginal term controls an explicit capacity/occupancy tradeoff. It has a unique soft solution for fixed codes/prototypes and positive entropy, but no theorem that hard assignments improve source-neighbor coverage.

Distill that soft assignment into a `16→64→16` pointwise router on **all** target rows. Do not serve the training assignment table or call its graph-dependent optimizer for new points. Freeze the student before fitting charts. The teacher's hard edge retention, student's fitted retention, unseen coverage and hard payload are separate measurements. This avoids attributing a teacher gain to an out-of-sample map that has not reproduced it.

Default target masses are a fixed 75/25 mixture of natural prototype masses and uniform masses. Uniform occupancy is not the geometry target. A `λ_graph=0` transport control uses the same prototypes, target masses and distillation capacity. Nearest-prototype and overview-spatial routers are additional cheap controls. The overview router is particularly important because the current learned overview already beats the tested source tree's coverage.

**Local geometry.** Freeze the router, overview and 16D encoder. Initialize each conditional coupling correction at identity, so every named chart initially returns overview coordinates. Fit source-edge BCE on eligible pairs in the named chart, using the pinned kernel and a reproducible pair stream common to the geometry controls. Negative pools, losses and source-edge multiplicity change with chart eligibility and must be counted. Duplicate overlap edges receive weights whose total is conserved. The primary comparison uses a fixed training-derived movement penalty and no seam agreement penalty. A separate small intervention can add overlap agreement later; agreement is not presumed useful by itself.

No independently fitted local coordinate teachers are averaged. The local output is explicitly conditioned on a chart and trained on source relationships. The design therefore changes the target/serving assumption behind the failed globally stitched teacher recipes. It also supervises roughly one million distinct chart rows rather than silently replacing that support with repeated events from about 34K rows.

**Freezing.** Export preprocessing hashes, both encoders, router, chart embeddings/couplings, normalization statistics, overlap rule and chart/frame version. Training source graph, transport matrix, prototypes and optimizer are audit/training artifacts, not placement dependencies. Full displayed chart-coordinate caches and memberships remain real viewer state, quantified below.

## Minimal and ambitious implementations

The small version is intentionally a cheap head experiment over already learned coarse geometry. The ambitious version learns one shared source-aware trunk and a continuous local transport.

| Component | Minimal | Ambitious |
|---|---|---|
| Canonical input | `[B,768]` | `[B,768]` |
| Encoder | Existing `f0` output `d`; existing `g16` output 16, both frozen | One width-1024 residual-bottleneck body, neck 768, two residual neck blocks; output `d+32` |
| Coarse objective | Inherited, fully disclosed 4M support/650,874 updates | Joint source-relation losses on `h32` and root `y0`, then freeze both before routing/local fitting |
| Router | `16→64→16`, SiLU | `32→64→16`, SiLU |
| Local state | `[y0,h16,zeros]`, width 32 | `[y0,h32,zeros]`, width 40 |
| Correction | Six 16/16 affine couplings, each conditioner `32→64→32` including chart embedding | Velocity `(40+16+8 time features)→128→128→40`; fixed eight RK4 steps |
| Output | Select first `d`; restore fixed overview units | Select first `d`; retain root as separate output |
| Geometry supervision | Pinned source-edge BCE; matched movement control | Same endpoint objective, plus a separately varied kinetic penalty |
| Teacher/FM option | None required | Optional distillation of a geometry-trained coupling teacher's analytically invertible path; no unconstrained endpoint OT re-pairing |

For the new ambitious encoder, use SiLU consistently across its matched new controls rather than silently crediting an activation change to transport. The inherited ReLU incumbents remain explicit references. A flow cannot recover information already collapsed by both encoders. Its invertible latent stage also cannot prevent a final projection collision.

The optional flow-matching construction is concrete: each trained coupling layer has the invertible path `u_B(τ)=z_B exp(τs)+τt`, with known velocity. Regress that path's vector field, preserving which input record follows which teacher trajectory. A continuous ODE can then be fine-tuned with the same endpoint geometry loss. This avoids assigning records to arbitrary density endpoints. It adds teacher and solver costs, and the original cheap coupling path is a required comparator. It is not needed for the first screen.

**Parameter and cost arithmetic.** [tiny_checks.py](tiny_checks.py) counts these shapes without loading models. One multiply-add counts as two FLOPs; nonlinearities, gathers, routing decisions, normalization and data transfers are additional.

| Quantity, 2D output | Minimal | Ambitious |
|---|---:|---:|
| Overview parameters | 3,545,346 | Included in shared encoder |
| Coarse/shared encoder parameters | 3,559,696 additional | 3,578,146 total |
| Router parameters | 2,128 | 3,152 |
| Local correction parameters | 25,152 | 29,992 |
| Chart embedding parameters | 256 | 256 |
| Total resident model parameters | **7,132,578** | **3,611,546** |
| FP32 model weight bytes | **28,530,312**, about 27.21 MiB | **14,446,184**, about 13.78 MiB |
| Linear forward FLOPs, one chart | **14,245,888** | **9,054,208**, including 32 velocity evaluations |

A 3D root adds 1,025 encoder parameters; masks/ambient state stay fixed. If a distinct retained 2D overview is kept alongside a 3D root, its entire network and forward pass are additional—there is no free extra overview. The ambitious count excludes a coupling teacher retained only for training; if served too, add it. Normalization, 16 chart radii and optional fixed frame matrices add well below 2 KiB. MONET's canonical PCA preprocessing additionally needs approximately 4.5 MiB of FP32 matrix weights plus means and its actual execution cost. Upstream encoder cost remains inherited; the stated API starts at the canonical embedding.

Serving work is `O(P_encoder + P_router + J P_flow)` per point, with `J=1` for the six-layer composition and `J=32` for the listed ODE. A second chart reuses both encoder outputs but adds a chart correction. For the discrete version this marginal correction is roughly 49K linear FLOPs; the two encoders dominate. ODE training differentiates all fixed steps and stores/checkpoints their activations; the FM regression stage alone is simulation-free. Actual latency cannot be inferred from these FLOP counts.

At `n=1M,K=16`, router targets occupy 64 MB FP32, cached 16D codes 64 MB, overview coordinates 8 MB, and a 15-edge-per-row graph with int32 IDs/FP32 weights about 120 MB before reverse-edge/deduplication bookkeeping. Mirror-descent optimizer scratch and normalization increase that total; forecast under 1 GiB of additional small-array working state before source reads and existing model/training infrastructure. The proposed GPU pilot must measure this. No dense `n×n` matrix is created. A forecast with 50 outer iterations and 20 balancing iterations is on the order of 28 billion elementary graph/scaling operations; it is not a runtime measurement or a convergence guarantee.

Viewer caches grow with population: an overview plus mean 1.1 local memberships costs about `4dR(1+1.1)` coordinate bytes, or **16.8R bytes at d=2**, before stable IDs, membership indexes, metadata, tile/index overhead and optional duplicate records. At 100M rows that is about 1.68 GB of coordinates alone. Alternatively compute local coordinates on tile construction/load; then charge the compute and source/code access. Model state is independent of population; complete map-serving state is not.

## Pseudocode sufficient for an implementation

```python
# All rows and graph endpoints are from frozen training roles.
root_xy = frozen_root(x_train)             # [n,d]
coarse = frozen_16d(x_train)               # [n,16]
stats = fit_normalization(root_xy, coarse)
centers, natural_mass = fit_fixed_prototypes(coarse, K=16)
pi = 0.75 * natural_mass + 0.25 / 16
cost = squared_distance(coarse, centers)   # [n,16], streamed if necessary
Q = graph_regularized_transport(cost, source_edges, pi, epsilon, graph_weight)
assert_transport_residuals(Q)              # does not assert good hard coverage
router = fit_ce_router(coarse, Q, all_rows=True)
freeze(router, stats, overlap_threshold_from_payload_calibration)

memberships = frozen_membership(router(coarse))
event_stream = source_pairs_for_named_charts(source_edges, memberships)
# Resample negatives using a common frozen source/root-defined policy.
# Conserve overlap-edge weights; save actual unique endpoint exposure.
for head in [affine, monotone, residual, post_2d_flow, retained_32d_flow]:
    initialize_at_overview_where_possible(head)
    for step, (ids_i, ids_j, chart, target, weight) in enumerate(event_stream):
        z_i = concat(normalized(root_xy[ids_i]), normalized(coarse[ids_i]), zeros)
        z_j = concat(normalized(root_xy[ids_j]), normalized(coarse[ids_j]), zeros)
        y_i, y_j = head(z_i, chart), head(z_j, chart)
        optimize(pinned_source_bce(y_i, y_j, target, weight) + move_penalty(...))
        save_registered_prefixes_and_unique_exposure(step)

def project_one(x, chart_id=None):
    xy, h = frozen_root(x), frozen_16d(x)
    route = frozen_membership(router(normalize_h(h)))
    if chart_id is None:
        return xy, route
    z = concat(normalize_root(xy), normalize_h(h), zeros)
    local = unnormalize_root(coupling_flow(z, embedding[chart_id])[:d])
    return local, route
```

The transport solver and distillation are separate qualifications. Report its finite-iteration primal/stationarity errors, student-to-teacher loss and hard-membership disagreement. The primary source scorer always recomputes membership from the serialized student API, never from training `Q`. End-to-end source preparation, encoder projection, routing, loading and coordinate computation are timed separately and together.

## What the literature establishes, and what it does not

The [primary-source ledger](sources.md) records ten focused sources and sections. Affine coupling provides a tractable invertible **latent** transformation [S3]. Flow matching provides a vector-field regression framework with conditional-to-marginal equivalence [S4,S5]. OT-Flow motivates kinetic regularization and explicit fixed-step solver costs [S6]. None supplies an automatic source-neighbor-preserving dimension reducer.

The negative results are central. ODE topology constraints and conditioning can make a smooth bijection an inconvenient function class [S7,S8]. A likelihood or marginal transport optimum need not preserve record identities. The [Gaussian construction](math.md) is already enough to defeat the claim that optimal density correction preserves nearest neighbors: a convex-gradient OT map reverses the chosen query's nearest reference. The [arrival construction](tiny-results.json) shows why batchwise Sinkhorn is incompatible with persistent chart assignment. The exact inherited 768D→16D encoder and final 32D→2D projection are explicitly singular reductions; normalizing-flow invertibility is not claimed across them.

The densMAP literature [S9] concerns preservation of density information, which is distinct from spreading occupancy uniformly. We retain source/embedded local-radius and occupancy measurements, but no density score selects a geometry winner. A global affine transform, separable monotone spline [S10], or residual correction may capture every useful effect with less machinery.

## Comparison with the measured basemap failures

Evidence boundary: local reports were read through the October 30 digest updated at **02:53:04 UTC**; later results need explicit revision.

| Existing observation | What this changes | What remains unresolved / falsifier |
|---|---|---|
| The width-4096 MONET prefix has a 307-record distinct-input collision group from its all-zero final up ReLU. | The local correction can use distinct retained codes even when overview coordinates coincide. New-trunk controls use the same nonzero-slope-capable activation family. | If `g16` also collapses those inputs, the minimal method cannot separate them. Flow bijectivity cannot protect earlier encoder stages or the final projection. An ordinary raw-input/residual bypass may suffice. |
| Medium MONET 2D B250 falls 62.819%→6.725% from clean1M to 69,722,800 clean references. | Source-aware windows may reduce irrelevant competition while retaining more source-neighbor mass; within-window source loss changes geometry. | It cannot manufacture missing coverage or remove low-dimensional crowding. Fixed-target density ladders and the C/R decomposition can falsify apparent gains. Uniform expansion cannot improve ranks. |
| Native small-body MONET 3D improves clean1M B15 by 3.237 pp; largest completed clean population has B250 5.833%→9.681%, B15 1.107%, zero B15 86.719%. Latest digest adds OpenAlex clean1M B15 +2.075 pp. | The deeper comparison should include a genuine 3D local output and retained matched native 3D, not spend everything repairing 2D. | Relative 3D gains remain far from high tight recovery at density. These are fixed-fit development results, with primary and CPU-density arithmetic kept separate. The 3D local-chart report had no paired outcome at read time. |
| Bounded fitted OpenAlex windows: d−1-kernel t-SNE 32D greatly beats 2D, while the tested UMAP barely benefits from 8–32D. | Keep high-D information until the output, and measure whether it affects actual display ranks. | A high-D hidden code alone is insufficient. These are transductive panels, not evidence that the proposed encoder/chart projector generalizes, or a theorem that 2D is saturated. Objective alternatives can explain gains and need an eventual matched control. |
| Local teachers disagree; students approach coordinate MSE floors yet retain poor source neighborhoods. | Named charts allow genuinely different outputs for the same record; local geometry uses source relations, with no teacher-coordinate averaging. | Chart conditioning can still yield bad geometry or bad seams. Forcing strong agreement can recreate the earlier averaging compromise. |
| Overview routing at 262,144 unseen refs yields coverage 61.55% vs 55.86% for OpenAlex and 73.89% vs 54.32% for MONET, with increased payload. | Test a graph-aware high-D router against the already strong overview router, not only against a weak source-axis tree. | The obvious competing explanation is simply a better partition. High-D transport may lose to an affine or ordinary prototype classifier at equal payload. |
| Frozen native atlas insertion costs include exhaustive anchors and 192 MiB support vectors. | The neural atlas needs neither source support search nor per-arrival layout optimization. | Minimal version runs two encoders and stores chart caches. Complete timings may be dominated by source/PCA, data access or rendering. A head-forward timer cannot establish a serving speedup. |

The first test inherits encoder/PCA exposure. Both frozen networks saw 4M training rows; the new chart target population is 1M. It is therefore a **4M-exposed system with 1M new chart supervision**, not a 1M-trained map. The MONET historical PCA fit and pretrained encoder exposure remain declared. Clean-reference and family/exact-vector exclusions follow the existing immutable roles. No protected fresh/confirmation arrays are opened.

## Initial experiment card: 2.5 GPU-stage hours requested within the future portfolio

**Question.** At the same high-D code, supervision, router payload and source relation work, does retained-state transport improve unseen chart geometry beyond an ordinary residual head? Separately, does graph-regularized transport improve actual student-router coverage beyond unregularized transport and overview routing?

**Scope.** Start with OpenAlex, using one million registered training rows from the existing support, clean1M references and all existing 4,096 development queries. MONET receives the same frozen endpoint/control comparison if the measured stage forecast fits; otherwise it is explicitly untested in the initial card. The dataset priority is frozen before candidate scores, not selected from whichever improves. The two retained encoders supply the inherited 4M information budget.

**Routing arms, before chart outcomes.** (R0) overview spatial hierarchy; (R1) nearest prototypes in `h16`; (R2) entropic transport with `λ_graph=0`, distilled into the small router; (R3) graph-regularized transport with the same capacities and student, also frozen. Evaluate teacher versus student edge retention, hard entropy/occupancy, unseen C and payload tails. Match the transport-only/graph treatment's intended capacity, but report actual sizes because soft balance is not hard balance. Do not claim coverage superiority at a hidden payload increase.

**Geometry arms.** At each of R2 and R3, fit a residual MLP and the six-layer retained-state flow using identical event streams for that router. That is the compulsory 2×2 contrast. The residual has input `(z32,e16)` and widths `48→135→135→d`, identity-initialized through a residual output. For d=2 it has 25,503 parameters including embeddings, within 0.4% of the flow's 25,408; linear head FLOPs are within about 2%. This is the strongest simplicity control. Include unchanged overview coordinates filtered through each router, per-chart affine `(y0,h16)` correction, and a monotone display-axis control. A single same-budget 2D-only flow distinguishes access to retained information from generic display postwarping. Frozen empirical marginal-CDF spreading is a no-GPU density-only diagnostic; all ties remain intact.

There is no source reranking or high-D retrieval in these outputs. Geometry is scored by actual d-dimensional distances. Restricting candidates is explicitly separated from changing coordinates. For geometry comparisons within each router, references and eligibility are identical. The chart support/graph differs from the 4M incumbent's original recipe; gains over a degraded new training control are not automatically improvements over the unchanged incumbent.

**Work.** Common prefix targets are 16,384 and 65,536 successful updates with 1,024 positive events per update, approximately 16.8M and 67.1M repeated positive events per head before overlap/validity adjustments. Cycle eligible anchors before resampling so actual unique supervision is auditable. Require exposure reporting for positive endpoints, negative endpoints, router targets and each source/window cohort. A target of at least 90% of the one-million eligible rows receiving positive chart supervision is an adequacy diagnostic; if boundary exclusion prevents it, retain the actual count and narrow the result. Repeated pair events are not independent examples. Report learning curves and skipped updates; a negative prefix does not reject the architecture family.

**Prospective mechanism/utility margins.** Use the portfolio's default 10% relative reduction in eligible-but-missed source mass as the flow mechanism target at fixed C, and 0.5 pp unconditional B15 as a useful tight-detail screen. For routing, use 10% relative reduction in excluded mass at no more than 10% increase in mean payload and 20% in p95 payload. These are proposed thresholds to freeze at registration, not existing promotion gates or general adequacy requirements. Retain B250/B2000 and all fractional budgets even if B15 improves. A tradeoff failing these margins can still be informative; it cannot be called a pass by switching the primary metric afterward.

**Evaluation.** Use exact full-source truth and full fractional source/map cutoff ties. Report six candidate budgets, actual clipped integer B and B/|V|, C, R, 1−C, C−R, zero-C/zero-B15, inverse-recovery tails, source-distance excess, collisions, density/occupancy, natural and source-cohort outcomes. Save fitted-query/fitted-reference, unseen-query/fitted-reference and unseen-query/unseen-reference separately where the existing roles permit; different populations do not form a causal generalization gap. Use the fixed small broad-geometry panel with its actual size. Local RNX is chart-specific, never an RNX of stitched chart coordinates.

Measure root-to-chart and same-point sibling motion in native root units, with p50/p95/p99, neighbor turnover and boundary/interior breakdowns. The primary minimal run uses no post hoc per-chart alignment to hide motion. Any training-fitted similarity alignment is an additional descriptive measurement with its scale/reflection reported. Evaluate persistence on singleton, reordered and mixed batches of 1/32/256/1,024; serialize/reload and verify old cache coordinates.

Paired family bootstrap intervals condition on the fixed fits and exposed query roster. Register the complete contrast family; no seed robustness or independent confirmation claim follows. The initial card assesses validity, mechanism and scoped utility, with **promotion not assessed**.

**Cost forecast, not measured:** 0.35 h prepare/selective projection; 0.25 h assignment/student fitting; 0.80 h head prefixes/controls; 0.70 h projection and exact map evaluation; 0.40 h qualification/failure reserve = **2.50 GPU-stage h**. Add at most 12 CPU-core h and 1.5 GiB new retained artifacts, with bounded scratch and the existing free-space rules. Reuse valid existing source truth and graphs after identity checks; do not silently recompute full-source neighbors inside an uncharged preparation step. A 10-minute cost-only pilot can reduce the roster prospectively if this forecast fails, preserving the compulsory contrast or marking it resource-limited. It cannot pick a shorter favorable checkpoint.

## Deeper card: a conditional 5.5 GPU-stage hours

Only nominate this after a valid initial mechanism or informative unresolved tradeoff. The deeper question is whether a fresh shared 32D coarse trunk plus 3D chart output changes the result, and whether continuous transport earns its cost over a same-input residual/coupling control.

One full shared small-body fit uses the existing 4M training graph, matched 650,874-update schedule and source-relation losses on root3D and h32. It is a new multi-output recipe; the retained native3D is context and a pinned same-trunk endpoint control is needed for causal geometry comparisons. Freeze the trunk before the route/head comparisons. Compare coupling, residual and fixed-step ODE corrections at meaningful common event horizons. Add the simple analytic coupling homotopy and linear endpoint interpolation if continuous transitions are claimed. Optional FM trajectory distillation is a bounded mechanism follow-up, not a required new family of generative runs.

Use clean1M and 4M density tiers with current source truth **and fixed original1M targets**, holding coordinates fixed. At 16M or the largest eligible corpus, admit projection/scoring only if a selective-row-union cost pilot fits. The earlier unadmitted MONET 16D density path cannot be assumed free or complete. The 69.7M MONET outcome remains untested by this card if its forecast exceeds the allocation. Recompute source truth only where no qualified retained truth exists, and count the work.

Forecast: shared-trunk fit 1.75 h; route/preparation 0.35 h; local/continuous controls 1.00 h; density projection/evaluation 1.20 h; transfer of the selected mechanism/control to the other existing space 0.65 h; failures/diagnostic reserve 0.55 h = **5.50 GPU-stage h**, plus at most 24 CPU-core h and 2 GiB additional retained artifacts. These are admission forecasts requiring throughput measurements. They do not promise two full new long-horizon trunks, 100M-reference scoring, fit-seed replication and confirmation in the same allowance.

The initial request uses 5.2% of the portfolio's 48 GPU-stage hours. Initial plus deeper uses 8 h, or 16.7%, and should be funded only if M2 is selected for depth; eight tracks cannot each receive that maximum. Prefer the routing/residual comparison over the continuous-flow branch if resources force a choice.

## Strongest adversarial case and the next discriminator

The entire architecture may be ordinary chart routing plus residual regression with an unnecessarily restricted head. Its likely useful ingredient is the retained source-aware code and explicit named-chart contract; neither requires OT, normalizing flows, or differential equations. Graph-regularized transport can produce smooth but uninformative soft assignments, and distillation may destroy its training coverage. Capacity balancing can cut real neighborhoods. Invertible heads can make approximation harder, while projection still discards information. Continuous solvers add numerical and deployment work, and an analytic coupling path already supplies smooth animation.

The next useful result is therefore the **fixed-router, same-input, parameter/work-matched residual-versus-flow comparison**, accompanied by the **routing-only graph-versus-no-graph transport comparison**. If a per-chart affine correction or monotone axis map explains the gain, stop the more complex head at this tested depth. If only C improves, credit the router; if only C−R improves, credit local geometry; if only occupancy or likelihood improves, record surrogate mismatch. If a teacher gains but the frozen student fails, investigate amortization before more charts. If every new recipe degrades the incumbent and continues improving at the final prefix, retain optimization and target mismatch as unresolved rather than announcing an impossibility result.

Even a positive 48-hour portfolio can remain inconclusive about unseen populations beyond the tested density, rare regions, fit/draw sensitivity, high-dimensional intrinsic geometry, and full serving utility. This proposal aims to identify a causal architecture component worth carrying forward, not to certify a universal basemap from a small favorable score.
