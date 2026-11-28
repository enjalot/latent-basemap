# M4 revised: named local maps with tested overlap regularization

2026-10-30, revision following the independent [round1 review](../../reviews/m4-covering-atlas/round1-review.md). This document supersedes the experimental decisions in [round1-proposal.md](round1-proposal.md); the original proposal, math, bibliography and receipts remain frozen. The [response](round1-response.md) maps changes to R1–R6. No corpus experiment or GPU work has occurred.

The retained idea is a persistent overview plus separately named 2D/3D local coordinates, with a frozen pointwise hidden code and explicit same-record correspondences. The revised claim is **useful overlap regularization**, not recovered covering topology. Canonical placement does not require transports: deleting them after fitting would leave endpoint coordinates and within-chart rankings unchanged. The experiment must therefore show that joint training improves correspondence while retaining the source geometry of independent charts, beyond inexpensive post-hoc alignment.

The indispensable comparison remains **I / P-flow / A**, with identical hidden codes, routing, source events and transform exposure. The optional shared-frame arm C is removed. Its budget funds a small variable-volume post-hoc control P-var. The initial A is **pair-only**: triangle residual is diagnostic, and no distinct benefit from triangle training is claimed.

## Updated evidence and unchanged architectural contract

The [03:36 context update](../../evidence/context-update-0336.md) distinguishes baselines that the first submission should have separated more prominently. On clean1M references, the retained A4M small **neural** 2D overview's 16-window source15 coverage is OpenAlex 79.60% [78.86,80.27] with mean 62,515 loaded rows, and MONET 91.16% [90.56,91.74] with mean 62,540. H1's **native anchor atlas** overview, fitted on 65,536 support and evaluated at clean262K, has coverage 61.55%/73.89% and mean payload 18,082/17,174. Those are contextual systems with different maps, support and populations; their numbers are not a paired comparison. H1's 192 MiB support and measured singleton latency belong to its anchor-insertion pipeline, not a neural forward pass.

Sixteen windows are adequate for this mechanism screen, not an established resolution at 100M. Neural clean1M coverage falls at 64 windows to 68.90% OpenAlex and 86.65% MONET, with payload about 15.7K; the registered overlap raises these to 77.68%/91.58% at about 29K payload. Any learned router must beat the **neural parent** at matched payload and overlap, not claim credit against the weaker contextual source tree. The resolution/coverage question remains unresolved by a fixed K=16 test.

Global neural native3D now has primary clean1M B15 gains in both spaces: MONET +3.237 pp and OpenAlex +2.075 pp. The exposed MONET native local-detail dimension comparison at clean262K gives B15 +3.024 pp [2.736,3.298], B250 +5.356 and B2000 +2.069, with zero-B15 down 12.207 pp. The global native-root dimension control gains B15 +4.110 pp there; this does not show local3D beating global3D. These are context, not matched M4 controls. The original submission's 02:40 snapshot is preserved as historical. This revision uses the exposed 03:36 update rather than claiming later pending outcomes were completed.

Minimal tensors and state remain:

* `x:[B,768]`, with fixed encoder/normalization and MONET PCA if applicable; inherited encoder/PCA exposure is disclosed.
* Frozen small A4M overview `g0(x):[B,2]`; a frozen balanced tree supplies one owner plus at most two extras, K=16, L=3. Owner leaves cover the entire plane; expanded extra-membership boxes are bounded. Cut ties use a fixed ID rule. Target training multiplicity ≤1.25 is not a test-population guarantee.
* Separate `h:768→1024→768→(768→768 residual)×2→1024→32`, trained on declared source pairs and then frozen. Only the final-up ReLU changes to SiLU, identically for all new-body arms.
* Per-chart `f_c:32→128→d`, SiLU and linear output. The pilot uses d=2; 3D is a conditional later contrast. Hidden coordinates influence display heads, not the minimal router or displayed ranking.
* One reciprocal two-shear flow per supported unordered overlap pair, with a fixed reflection bit and affine tail. P-flow and A have the same 103-parameter family. Membership and transport support are separate frozen objects.

For K=16 and illustrative E=32, complete FP32 weights including the overview remain 7,196,450 parameters / 28,785,800 bytes (27.45 MiB); the 3D form remains 7,201,746 / 28,806,984. E is measured, not assumed. Canonical insertion evaluates overview+h+at most three heads, approximately 14.25 million dense FLOPs before activations, dispatch, I/O and optional PCA. No source-anchor search, batch layout optimization or hidden-distance ranking occurs. Complete service cost includes cached chart records and selected-window search: at 69,722,800 records the 2D lower-bound cache is 2.161 GB at mean multiplicity 1.25 or 3.626 GB at 3, before postings, offsets, indices and application state. Report largest-chart and p99 payload, not just a mean. Arbitrary insertions do not redefine existing coordinates.

## R1 — similarity-invariant seams and a geometry retention gate

### Release frames and score

Before any head fit, select a fixed calibration set Q_c of up to 512 **training** records per chart by a seeded ID hash. Use all available records if fewer; record the exact IDs. These are already inside the declared support, not new information. After each completed fit m, compute in float64

```text
mu_c^m = mean_(i in Q_c) y_c^m(x_i)
rho_c^m = sqrt(mean_(i in Q_c) ||y_c^m(x_i)-mu_c^m||²)
u_c^m(x) = (y_c^m(x)-mu_c^m) / rho_c^m
U_ba^m(u) = [T_ba^m(mu_a^m + rho_a^m u)-mu_b^m] / rho_b^m.
```

Zero or nonfinite rho invalidates the fit; **there is no epsilon floor in the primary seam score**. Tiny radii, raw radius ratios and numerical sensitivity are diagnostics. The final mu/rho are immutable release state, never estimated from evaluation queries or the inserted population. The canonical detail API returns u, so every named chart has a frozen display frame. This is a per-chart similarity: every endpoint Euclidean ranking equals the raw y ranking. The overview frame stays unchanged. Float64 mu/rho require only `8K(d+1)` additional payload bytes (384 in 2D), plus manifests; the runtime numeric implementation must pass parity qualification.

For each held-out common record i and each predeclared supported directed edge a→b, use `z_i,ba=||U_ba(u_a(x_i))-u_b(x_i)||²`. Average directed edges **within record**, then records: `S=mean_i mean_(ba in edges(i)) z_i,ba`. The per-record residual is the square root of that inner mean; report p50/p95/p99, edge-wise summaries and unsupported mass. Bootstrap whole query families with all their chart incidences together. No repeated chart incidence is treated as another independent query.

Under independent similarities `G_c(y)=s_c Q_c y+t_c`, with `s_c>0` and orthogonal Q_c, carry `T'_ba=G_b T_ba G_a^-1`. Then `rho'_b=s_b rho_b` and the residual numerator is multiplied by `s_b²`; **S is unchanged**. The released Jacobian transforms by orthogonal conjugation: its singular values also remain unchanged. Use `J_U=(rho_a/rho_b)J_T` for the primary distortion diagnostic, rather than only raw J_T. The small flow family need not be closed under those coordinate changes; the canary uses explicit frozen pre/post wrappers, not a failed refit interpreted as broken covariance.

Retain raw fixed-initial-radius errors, raw coordinate movements, final/initial radii, native/aligned motion and raw Jacobians as diagnostics. Training still uses the fixed-initial-radius overlap loss below, so the review's shrinkage pressure remains a known optimization risk. The revision removes its reward from the **success decision** and from released scale, rather than claiming the training objective has become similarity invariant. If this pressure makes the test fail, a normalized training objective is a later intervention, not an unregistered rescue.

### Gates and uncertainty

Mechanism support requires A's S to fall by at least 10% against **each** of P-flow and P-var, with a paired interval excluding no improvement; p95 residual ratio must have upper one-sided bound ≤1.05. If a comparator's S is zero, there is no relative-improvement headroom. The released-Jacobian violation rate outside singular values [0.5,2] must have upper bound for A-minus-comparator ≤0.5 pp. The band is a distortion diagnostic, not a neighbor-preservation theorem.

Both a navigation-only claim and a positive-utility claim require **geometry noninferiority against I**, whose endpoints also define both post-hoc arms. For all six registered budgets (15,250,2000 and 0.01%,0.1%,1% of whole R), require the lower bound of A-minus-I recall ≥−0.5 pp overall. Require the same bound ≥−1.0 pp in the frozen aggregate boundary cohort and each chart-boundary cohort with at least 64 evaluation query families; smaller cohorts remain unresolved and are shown, not pooled away. Require the upper bound on zero-B15 increase ≤1 pp overall and ≤2 pp in those boundary cohorts. For registered inverse-budget targets, report complete curves and require unreachable-mass increase ≤1 pp and p90 attainable-budget ratio ≤1.10 where both quantities are estimable. An unestimable or underpowered gate means **retention unestablished**, not success.

Use paired family resampling and joint max-t one-sided 95% bounds over the gated geometry/cohort contrasts; record bootstrap seed, replication count (5,000), zero-standard-error handling and endpoint estimands. Fixed-model uncertainty does not cover new seeds, training draws, h or routing. A positive-utility claim additionally needs B15 gain ≥0.5 pp with its paired lower bound above zero. No result here meets a deployment/promotion threshold by itself. A seam gain that fails retention is an explicit seam/geometry tradeoff, not the declared successful mechanism.

The synthetic canary applies unequal scales, rotations and translations to the two charts: S changes only by floating-point error. A shrink factor sqrt(0.89) reduces raw MSE 11% while leaving S unchanged, so it cannot pass the revised 10% gate. This is an algebraic check, not corpus evidence.

## R2 — constant determinant and the bounded P-var discriminator

For additive shear derivatives a,b,

```text
J_shear = [[1+ab, b], [a, 1]], det J_shear = 1
det J_T(y) = det(Q) exp(alpha_1+alpha_2), independent of y.
```

The 3D additive construction has the same spatially constant volume-ratio restriction. Frame normalization multiplies that determinant by a constant; it does not remove the restriction. This is a deliberate narrow **compatibility prior**, not a generic family of chart changes. The smooth map `F(u,v)=(u+0.25 tanh(u),v)` has determinant `1+0.25 sech²(u)` and lies outside it on an open interval, despite singular values in [1,1.25]. This does not prove a finite-sample MSE floor. Joint training could make endpoints conform to the restrictive family while frozen independent endpoints cannot; P-flow alone cannot rule out that explanation.

Keep A's small family unchanged and give I a bounded post-hoc control:

```text
D_gamma(v)_j = v_j + gamma_j tanh(v_j), gamma_j in [-0.25,0.25]
U_var = D_gamma composed with U_0
T_var_raw(y) = mu_b + rho_b D_gamma((T_0(y)-mu_b)/rho_b).
```

Here U_0 is the release-frame wrapper of the same 103-parameter flow; I's mu/rho are fixed. P-var adds only two parameters per 2D edge (105 total), initialized gamma=0. This modest family permits spatially varying volume; with identity U_0 and gamma=(0.25,0), it represents the review's F exactly. Its diagonal derivative lies in [0.75,1.25]. It remains a restricted diagnostic, not a universal transport approximation.

Invert each scalar warp by eight fixed Newton steps starting at its target v. The scalar derivative is ≥0.75, the second derivative magnitude ≤0.5, and the initial error ≤0.25, giving the real-arithmetic bound `|e_next|≤|e|²/3`; the fixed iterations are differentiable and support Jacobian backpropagation. Future implementation qualification must check FP32 forward/inverse/first-and-second derivatives before use. P-var shares P-flow's initial flow, sign, training overlap IDs, updates, optimizer, raw loss normalization and Jacobian schedule; it is fitted from that same initialization, **not warm-started from a fully trained P-flow with extra hidden exposure**. Its additional compute is charged.

If A beats P-flow but P-var explains the improvement without moving I's endpoints, interpret the former win as restricted transport capacity. If A beats both while retaining geometry, useful joint regularization remains plausible. Failure of this two-parameter extension does not prove that all post-hoc families would fail.

The additive determinant restriction and its inverse are explicit in [NICE, Eqs. 3–4, §§3.2–3.3](https://arxiv.org/pdf/1410.8516); spatially varying conditional scale with an explicit inverse is established in [Real NVP, §§3.2–3.3, Eqs. 4–8](https://arxiv.org/pdf/1605.08803). I read those sections for this revision. P-var's diagonal warp is our smaller diagnostic, not a claim to implement either density model or inherit basemap guarantees.

## R3 — membership, transport support and versioned switches

Freeze a manifest containing preprocessing/model hashes, atlas version, g0 version, owner tree/cut rules, memberships, chart frames, chart viewports, transport edge status, orientation bits and domain predicates. Membership alone never grants a transport.

Before head training, an overlap pair is a candidate only with the preregistered ≥512 training common-record count **after domain filtering**. Its operation domain is membership in both charts plus a frozen root-coordinate box bounded by the training overlap's 1st/99th percentiles in each axis; publish resulting accepted/excluded counts. This inexpensive predicate is support triage, not a source-manifold certificate. The minimal implementation has one declared component per edge. If disconnected source structure or opposite orientation requires components that cannot be identified with a frozen available predicate, mark the **whole pair unsupported**; do not invent a serving nearest-source component lookup. Failure of a trained supported edge invalidates that candidate result; do not selectively drop bad evaluation edges.

Return canonical locations, eligible chart IDs and applicable transport tokens separately. A transport token contains `(atlas_version, a, b, component_id, transport_id)`. The switch operation checks:

1. Record and manifest versions match, including release frames. Mismatch returns `VersionMismatch`; it never mixes old/new coordinates. Explicit recomputation under a chosen release is a different operation.
2. Destination membership exists. Otherwise return `not_in_destination`, so that record disappears from that view. It is not extrapolated into a chart.
3. For root↔detail, return `canonical_only_root`. The viewer switches to the fixed destination frame/viewport; no learned root transport or continuous seam guarantee is claimed. This also handles 2D-root→3D-detail.
4. If a detail record is newly appearing, or source membership, supported edge, component or domain predicate is missing, return `canonical_only_noncommon/unsupported` with its destination coordinate and a reason. The viewer may fade records but does not animate a fabricated correspondence.
5. Only a supported common-record edge can return both `transported` and `canonical_destination`, with their release-frame residual. Canonical destination always wins; composition never determines placement.

A nonlinear point transport is not a single rigid camera transform. Arbitrary camera coordinates without a record identity/domain token are unsupported. The pilot promises discrete, versioned switches and measured endpoint discrepancies, not useful neighborhoods at every intermediate animation frame. Old record coordinates remain fixed as new records arrive. Qualification includes empty support, missing edge, non-common records, root/detail, version mismatch, outside-training owner regions, exact cuts, reorder, singleton, mixed batches and reload. Use a fixed per-point numerical path if batch-shaped kernels fail parity and charge the resulting latency.

## R4–R5 — exact training recipe and attribution

### Fixed objective and sampling

The initial A uses **pair overlap only**: `lambda_triangle=0`. Actual-triple defects are evaluated where the same record has all three memberships and all three supported edges. Pair-error bounds already explain much of that defect; no separate cocycle-training mechanism is inferred. A later pair-versus-pair+triple ablation must replace another fit if selected.

The following settings replace “registered pair objective.” They apply identically to h pretraining and relevant head controls; this is an explicit tested objective, not a silent use of trainer defaults.

| Setting | Frozen value/meaning |
|---|---|
| Kernel | `low_dim_kernel="umap"`, a=1, b=1, alpha=1; no kernel annealing, no pair-scale term. Thus q=1/(1+sum(delta²)). The trainer's `legacy_lp` default is not used. |
| Probability loss | FP32 q clipped to [1e−7,1−1e−7], then BCE. At a clipped endpoint the clip derivative is zero. All-zero distances receive finite loss/zero derivative; exact collisions remain an independent validity check, not something this guard repairs. |
| Source graph | Reuse only matching training support/metric/role hashes. Directed positive-edge table contains precomputed fuzzy targets p_ij in (0,1], with graph-construction version and normalization fingerprint. If the available artifact contains distances instead, conversion must be explicitly admitted/fingerprinted first. |
| Graph weights | p_ij is **only BCE target t**. Uniform shuffled edge sampling; external weight w=1. No second importance factor or sampling proportional to p_ij. Publish both edge-count and sum-p omitted mass. |
| Original events | 512 positive + 1,536 negative per successful update. For heads, an original pair contributes the mean BCE over all co-eligible charts, followed by division by **2,048 original events**, not the expanded chart-incidence count. |
| Positive stream | Seeded shuffle without replacement of eligible edges, repeat cycles; heads omit edges sharing no chart and report omission. h uses the whole declared support graph, before chart filtering. |
| Negatives for heads | For each positive (i,j), make three draws: choose c uniformly from M(i)∩M(j), then k uniformly from the training members of c excluding i, its family/exact duplicates and its graph-positive neighbors. Score (i,k) in every shared chart with target 0 and the original-event normalization. This explicitly defines a chart-conditioned mixture, not uniform sampling over all possible negative pairs. |
| Negatives for h | Same three-per-positive rule, but draw uniformly from the complete training role with those exclusions. Empty eligible sets invalidate the fixed-count recipe; audit before admission rather than silently redraw positives or change the denominator. |
| RNG | Head initialization seed 31415; common head/negative tape seed 2718; h initialization 42 and event tape 101; overlap tape 1618; calibration frame IDs by seed 577. Serialize generator states and replay exact event indices for I/A/P. Seed values do not imply seed robustness. |

Freeze a 32,768-update target for h and I/A/P-flow/P-var; main checkpoints 8,192 and 32,768, no development early stopping. Each head receives 16,777,216 positive and 50,331,648 negative original events if completed, but unique vertices/edges and hit histograms determine supervision coverage. Source graph endpoints outside the declared 262,144 support are forbidden. g0's earlier 4M training and broader encoder/PCA exposure remain inherited, so this is not a 262K-total-information experiment.

For A, each successful update also samples **128 overlap records** from the frozen supported training-record pool, using a shuffled cycle. For each record, average over all supported unordered membership pairs and both directions, then average over 128 records. This gives at most six directed incidences per record at L=3. P-flow and P-var replay **the identical overlap tape** with I's endpoints frozen. All flow fits receive 4,194,304 overlap-record events; report their distinct record/edge counts. No triple-training events are generated.

Use the original raw overlap loss `mean ||T_ba(y_a)-y_b||²/r0_b²`, with `r0_b=max(1e−3, initial training-calibration RMS)` frozen from common head initialization. Fix lambda_overlap=0.03 without the old two-value calibration sweep. Every 16th update, use the first 16 randomly ordered records from that update's overlap tape; sample one supported directed edge uniformly per record and compute the exact 2×2 Jacobian. The regularizer is the original squared log-singular-value hinge outside [0.5,2]. Apply coefficient `16×0.001` on those updates, zero otherwise: the intended mean coefficient is 0.001, with disclosed sparse-update variance. Each flow fit gets 32,768 Jacobian events. Use raw Jacobians for this **training** regularizer and release-frame Jacobians for the **success** gate; log both. Gradient clipping can change the effective mean and is reported.

Use AdamW with betas=(0.9,0.999), epsilon=1e−8, weight_decay=0; h peak LR=1e−4, head/flow peak LR=1e−3. Linearly warm up over 512 successful updates, then cosine decay to 0.1×peak at 32,768. Global gradient norm cap 10, reported clip frequency. FP32 forward/loss/backward throughout the initial qualification; no AMP skipped-step ambiguity. Nonfinite updates are failed attempts; they count in time but never advance the successful-update/event tape. A reproducible nonfinite repeat stops that cell for diagnosis rather than quietly skipping its records.

After each flow optimizer step, project each shear's two weight matrices to spectral norm ≤sqrt(0.5), affine log-scales into [−log2,log2], and P-var gamma into [−0.25,0.25]. Analytic inverse and loose raw Lipschitz bounds are as in the original math. Initialize shear outputs to zero and choose the reflection sign by training-overlap Procrustes immediately before each flow fit: A uses the shared initial head state; the two post-hoc controls use I's final frozen state and the same initial flow/sign. This endpoint-dependent initialization is logged; no evaluation outcome selects a sign.

Endpoint reuse is explicit: within each update, collect unique support IDs across source and overlap events, evaluate h once per ID during h training, and cache h after it freezes. For head training evaluate each unique `(record,chart)` once and gather its repeated event incidences. This preserves the written normalizer and changes only compute. No h/head gradient can use other requested serving records. Record forward endpoint counts before/after reuse; the qualification forecast binds this implementation.

```python
# Pseudocode: each loss preserves its ORIGINAL-event averaging unit.
for step in range(32768):
    pairs = replay_source_tape(step)             # 512 targets p, 1536 targets 0
    overlaps = replay_overlap_tape(step)         # 128 record IDs, A/P only
    y = forward_unique_record_chart_keys(pairs, overlaps)
    relation = sum(mean(bce(q(y[i,c]-y[j,c]), t)
                        for c in shared_charts(i,j))
                   for i,j,t in pairs) / 2048
    overlap = mean(mean(bidirectional_error(y,i,a,b)
                        for a,b in supported_pairs(i)) for i in overlaps)
    jac = jacobian_hinge(first_16_and_sampled_edges(overlaps)) if (step+1)%16==0 else 0
    loss_A = relation + .03*overlap + .016*jac
    # I uses relation only. P-flow/P-var use .03*overlap+.016*jac,
    # with I endpoints frozen; no unused source gradient is computed for P.
    backward_step_project_and_log(loss)
```

The illustrative code omits empty-arm branches but never averages a flattened duplicate list. At unclipped q and r²>0, the specified a=b=1 BCE has gradient `dL/d(delta)=2(t−q) delta/r²`; at a clipped probability the derivative is zero. The scalar qualification checks those values/gradients, zero distance, duplicate-event weighting, raw↔release wrappers and flow/warp inverse/Jacobians. The actual future tensor implementation must reproduce those checks, including second derivatives through P-var's fixed Newton iterations, before the 200-update throughput forecast. The present standard-library fixture checks scalar first derivatives only; it is not a claim that future autograd code is validated.

## R6 — shared frozen routing in the ambitious alternative

The ambitious 64D/64-window/two-sheet branch remains an **alternative** 4.5-hour continuation, never an automatic addition. Its revised construction is sequential:

1. Fix the existing neural overview's 64-window tree and neighborhood mask; pretrain and freeze h64 on the declared training support, using the explicit source objective above.
2. Within each training window, fit two h64 centroids with deterministic seeded two-means, ten iterations, and a recorded empty-cluster rule that invalidates a two-sheet claim for that window. This is source-trained clustering, not inferred covering topology.
3. Construct the linear sheet scores analytically as `2 mu_s dot h - ||mu_s||²` (64→128 weights/biases). Freeze them, thresholds, owner/alternative cap and full membership event stream **before** any compared head fit. Thresholds target the same training multiplicity budget; actual coverage/payload remains measured. No head or overlap gradient reaches h or the router.
4. Train I and A from identical encoder/decoder initializations with the same source/reconstruction events and the same frozen router. Both have `E:64→128→d`, `D:d→128→64` and the same reconstruction loss; only the specified overlap intervention differs. Their decoder-mediated transitions are approximate and require rank/domain checks. Different jointly trained routers would constitute another intervention and receive no isolated coupling claim.

This retains the prior 9,366,466-parameter complete d2 count (35.73 MiB FP32) including all decoders and the 8,320-parameter linear router. It does not reproduce the all-encoders latent-evidence router from the recent VAAE paper. Compare routing with the neural parent at matched actual payload; keep coverage fixed in the I/A coupling contrast. Higher routing accuracy alone cannot be called better local geometry.

## Revised experiment and cost envelope

Keep one OpenAlex screen: 262,144 declared training records, 4,096 unseen queries, nested clean65K/clean262K references, compatible source truth over each whole reference panel and the six candidate budgets. F0-all and F0-filter are no-fit controls using the same neural overview; native3D context becomes a numerical comparator only with matched roles and conditions. Fit I and A; fit P-rigid/P-flow/P-var on I. **Do not add C, a triangle-training arm, another domain or a new dimension to this initial stage.**

Report weighted-tie source coverage C and recall R with `1−R=(1−C)+(C−R)`. Conditional within-window retention is undefined at C=0. Equal routing coverage across I/P/A is a checked invariant; candidate exclusion and source distortion remain separate. Use unchanged denominators, fixed owners and fixed-target density comparisons. Retain source-distance excess, exact/near collisions, map/source ties, occupancy, p99 payload, all per-chart/boundary tails and the fitted-versus-unseen diagnostic at matched density/target convention. No best-chart oracle, hidden retrieval or chart union is part of the primary score.

Pair adequacy remains ≥3 overlap edges with ≥512 training and ≥64 held-out common records, with full-rank/spread diagnostics; availability/domain filtering counts are explicit. Triple diagnostics require an actual shared-domain cohort with ≥128 training and ≥32 held-out common records and all required edges. These are feasibility floors, not identification guarantees. Missing triple support does not block a pair-only conclusion; missing supported pair evidence does. Do not use support-count checks to erase difficult evaluated edges after viewing outcomes.

Revised **3.00 GPU-stage-hour forecast**: 0.25 qualification/preparation; 0.55 common h/cache; 0.80 I/A heads; 0.40 all post-hoc controls; 0.65 projection/truth/scoring; 0.35 contingency and I's FLOP-matched continuation. These are forecast ceilings before a 200-update exact-recipe qualification and scoring pilot, not measured performance. P-var replaces C; fixed lambda replaces the old calibration sweep. Any extra diagnostic replaces admitted breadth. If I's continuation cannot match A's measured training FLOPs within the cap, publish the unequal-compute frontier; do not label equal updates equal compute. Include all graph preparation, failed attempts, events, Jacobians, projections and scoring in stage accounting.

A dense 4,096×262,144 FP32 distance matrix would be 4 GiB. Stream query/reference blocks and retain only top-budget summaries, tie counts and necessary artifacts; do not materialize that matrix under the ≤2 GiB incremental-retention forecast. Reused input storage is disclosed separately. Forecast CPU ≤6 core-hours with a bounded worker and chunked reads. A missing compatible graph/truth invalidates the preparation forecast until rebuilding is explicitly costed; no source graph is rebuilt during this research session.

The ordinary deeper route remains at most 4.5 hours, conditionally selecting support/work, another space or a 3D pair based on measured feasibility; it must not promise all alternatives if qualification fails. If the ambitious branch is chosen instead, use one space and allocate 0.20 qualification, 0.55 h64, 0.25 shared routing, 0.40 eligibility/graph preparation, 1.50 I/A heads, 0.45 post-hoc controls, 0.80 evaluation and 0.35 contingency =4.50 hours. Its reconstruction coefficient and event dose require a separate concrete registration before admission; this revision does not pretend the optional decoder objective is already executable. It cannot displace the repaired initial I/P/A comparison silently.

At most 7.5 hours for M4 remains a conditional share of the **global 48 GPU-stage hours**, not an entitlement. The example portfolio 8×3 + 4×4.5 + 6 reserve =48 still requires the coordinator to choose four followups and deduplicate shared work. No experiment is authorized here.

## Remaining risks and actual revision checks

The strongest alternative explanation remains independent local heads plus post-hoc correspondence. Shrinkage no longer wins the declared metric, but can still waste optimization; the constant-determinant prior can still force compromises. P-var is intentionally small and cannot rule out every richer post-hoc model. Sparse overlap, a poor common h, high intrinsic dimension, fixed-window crowding and underpowered noninferiority gates can leave the study inconclusive. None is a theorem against atlases.

[round1-revision-checks.py](round1-revision-checks.py) and its [receipt](round1-revision-checks.json) check only synthetic algebra and API fixtures: independent-similarity score ratio 1.0000000000000002; shrink raw ratio 0.89 but normalized ratio 1.0000000000000002; clipped-kernel finite-difference gradient error ≤3.18e−10; correct original-event mean 0.95 versus erroneous flattened mean 0.80; P-var represents the review's variable-volume example exactly and its inverse maximum error is 2.22e−16. Empty/missing transitions, out-of-domain transport, non-common records, root switches, version mismatch, exact cuts and unbounded owner regions pass their specified cases. No claim about a trained neural model follows.

The fixture ran twice, with a second run adding the explicit out-of-domain transport case; the [first receipt](round1-revision-checks-first-run.json) is retained. Both used nice 19, all five required no-GPU/single-thread environment settings, one standard-library process and an explicit 256 MiB address-space limit. Peak resident memory was 16,952 KiB on the first run and 16,856 KiB on the second. The primary literature reread, runtime code inspection and document edits are read-only outside this track. No corpus, checkpoint, protected reserve, queue or GPU was accessed.
