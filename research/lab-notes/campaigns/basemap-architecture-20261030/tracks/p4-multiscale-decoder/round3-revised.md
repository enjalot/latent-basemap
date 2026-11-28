# P4 round 3 revised: shared feature bases inside persistent windows

**Independent research proposal, 2026-10-30; no fit or execution admission.** This is one alternative use of P4's existing **2.50 GPU-stage-hour breadth envelope**, within the portfolio's 48 hours. It can replace the round-two field screen; it is not a third funded tranche. [Math](round3-math.md) develops the mechanism and counterexamples; [sources](round3-sources.md) records the primary reading.

This revision supersedes the operational and interpretation language in the [original proposal](round3-proposal.md) for R3-1 through R3-4 of the [frozen review](../../reviews/p4-multiscale-decoder/round3-review.md). Original artifacts and their 06:23:17 UTC freeze/evidence boundary are preserved. The separately dated context at the end is later evidence, not part of that original cutoff. The architecture, three fits, source, event stream, 80K endpoint and 2.50h envelope are unchanged.

The question is whether a small collection of shared multiresolution feature bases can retain useful local display geometry while fitting and storing fewer coefficients than independent chart tables. A strong dense local decoder receives the same complete source information. All arms use exactly the same persistent windows, local source events and evaluation populations. This identifies a sharing/compression package and a field-versus-dense allocation package, not improved routing or learned coarse geometry.

The important adverse result is already algebraic: basis mixing commutes with interpolation. Compiling every chart preserves the field, but produces the same number of resident table values as independent charts. Paged dense local heads can also be small. Any storage advantage must be named as such, and cannot become an unmeasured inference-memory or latency claim.

## What transfers from the literature

[ACORN](https://arxiv.org/html/2105.02788v1) generates a block's feature grid once and reuses it for many coordinate queries; its adaptive partition is part of training. [TensoRF](https://arxiv.org/html/2203.09517v1) provides a useful factorization/interpolation precedent. Here the factorized mode is a **named chart**, not a physical spatial axis. [KiloNeRF](https://arxiv.org/html/2103.13744v1) motivates a serious independent local-network comparator and shows why many small networks require adequate batching. Its teacher/distillation/occupancy producers are not borrowed for free. [Local Implicit Grids](https://arxiv.org/html/2003.08981v1) shares a decoder across local codes, but its common scalar field and per-scene latent optimization do not justify averaging independently framed basemap coordinates or optimizing new arrivals.

The existing literature index already includes K-Planes as note 0299; no duplicate canonical note is proposed. This round adds the above reading to the preserved R2 field analysis and the now-frozen [P1 fixed-membership specification](../p1-latent-atlas/round1-revised.md) and [closure](../../reviews/p1-latent-atlas/round1-closure.md). Those are design precedents, not successful trained producers.

## Fixed eligibility and a complete window contract

Use the retained MONET A4M small **native3D** parent at 650,874 successful updates, P(x), H(x), with canonical x and H each 768D. Bind the actual parent/preprocessing hashes before admission; any post-campaign baseline replacement prospectively rebinds the whole card. Parent weights and source preprocessing remain frozen. The historical 4M parent exposure, graph support and upstream encoder/PCA exposure remain attributed to every arm; upstream unknown overlap stays unknown. The new head support is the same registered A1M training population used throughout this card. This is not a 1M-total-information system.

Build a deterministic 16-leaf axis-aligned tree on **parent 3D coordinates** of 16,384 prospectively hash-selected A1M calibration IDs. Select/order rows by seeded ID hash, breaking hash ties by canonical ID, and freeze that order for moment computation; IDs do not enter the serving router. At each step choose the largest splittable leaf, breaking ties by its binary tree path; choose the axis with largest extent, breaking ties by axis index. Among distinct coordinate values except the maximum, choose the threshold minimizing the left/right count imbalance, breaking ties by the smaller value. Route `coordinate <= threshold` left and `> threshold` right. Identical coordinates never split by ID. Number final leaves 0…15 in lexicographic binary-path order. Stop at 16 leaves; inability to obtain 16, fewer than 64 calibration rows in any leaf, nonfinite values or zero global parent radius makes this particular card unqualified. The [R1 coordinate-only tie addendum](round1-addendum.md) supplies the same insertion principle.

Tree halfspaces partition all of R³, including new coordinates outside the calibration extent. Freeze thresholds and paths. On all A1M rows, compute hard memberships and require no empty chart and fractions in [0.25/16,4/16]; these are collapse alarms, not utility guarantees. Count retained graph degrees/mass and require positive retained mass in every chart before local training. Low clean-reference coverage is reported as a routing limit; it does not by itself invalidate a useful conditional geometry result.

This is contract A with top-one local membership plus the parent overview:

```
root(x, release) = P(x)
memberships(x, release) = [parent, leaf(P(x))]
place(x, c, release) = local_coordinate(x,c), if c == leaf(P(x))
                      ineligible + parent fallback, otherwise
select_region(frame="root", closed_box3d, release)
    = sorted leaf IDs whose exact halfspaces intersect closed_box3d
select_records(frame="root", closed_box3d, view, release, population_revision)
    = records satisfying the root-coordinate and membership predicate below,
      coordinates in the requested view, and the exact index/population revision
switch(record, parent, c, release) = canonical endpoint or ineligible
```

Only the tagged **root-coordinate** selector is supported. A box has three finite lower/upper values with `a_j <= b_j`, includes both faces, and tests `a_j <= P_j(i) <= b_j` for every axis. Reject a nonfinite, reversed or differently tagged box; do not reinterpret it as a local/camera box. For `view=parent`, select exactly the population records satisfying that root-box predicate and return P(i). For `view=c`, additionally require `leaf(P(i))=c` and return Y_c(i). The local displayed coordinate never participates in this root-box predicate. The record index must identify release, source/preprocessing and population revisions; a stale or absent required index is an explicit unavailable result, not permission to return approximate or mixed-release records. Return selected records in canonical ID order. IDs order results but do not affect eligibility. Appending records requires a new population/index revision. An excluded record is absent from a selection result; the parent fallback belongs to an explicit ineligible `place`/`switch` request and is not silently added to the selected chart.

For exact region selection, represent each leaf by per-axis constraints `L_j < P_j <= U_j`, where repeated path thresholds give the maximum strict lower bound and minimum closed upper bound; unbounded sides use infinities. A valid closed root box intersects that leaf iff **`a_j <= U_j` and `b_j > L_j` for every axis**. These are exact stored-coordinate comparisons, without epsilon expansion or closed-box approximations to strict faces. A degenerate point box on a split belongs only to the `<=` child. A region can geometrically intersect a leaf with no current records; the registry selector can return that view while the population selector returns no records. Future qualification requires exact indexed-versus-scalar parity for normal, empty, translated-local-coordinate and split-boundary cases. The accompanying tiny revision fixture checks this predicate without corpus data.

The registry-only selector returns at most 16 named views and no merged candidate set. A caller explicitly selects one. Its region is a 3D axis-aligned root box, not an unspecified screen rectangle; a screen-space camera selector is outside this card. Appending records changes population-aware index results, not the tree or coordinates. The parent is the default overview; detail selection is explicit. Top-one siblings have no legal shared-ID transition: sibling seams/cycles are N/A. There is no automatic union, smooth zoom or common Euclidean frame between charts. Parent/detail movement is reported only under a separately registered display convention; otherwise use membership/neighbor turnover and a discrete switch.

The P1 R1 2D-root atlas is **not** this producer. Its tree, numbers and preparation cannot silently be reused for a different native3D parent.

## Explicit field and dense architectures

Training-calibration population moments standardize concat(H,x) to t[B,1536], with scale floor .001. Freeze a seeded row-orthonormal Q[16,1536]. For each chart c, freeze mean and coordinatewise standard deviation of Qt on its calibration rows, also floor .001. Define

```
z_c = (t @ Q.T - mu_z[c]) / scale_z[c]       # [B,16]
u_c = (2/pi) * atan(z_c)                    # [B,16]
y0_c = (P(x) - mean_parent[c]) / radius[c]  # [B,3]
```

The parent mean/radius use that chart's calibration rows; radius is floored at 1e-6 times positive global parent RMS. These local frames do not change eligibility. Eight pairs of u address four levels n=(8,16,32,64), with two feature channels per vertex. One chart has G0=87,040 table values and emits g[B,64]. Address dimensionality is not a sole information path: t and the one-hot chart ID also reach every decoder.

**S: shared basis fields.** Train four basis banks B[r,p,l], each n×n×2, and E[16,4]. Set a[c,r]=tanh(E[c,r])/2, so each coefficient has magnitude at most .5 and ||a_c||₂≤1. The chart's effective table is

`T[c,p,l] = sum_(r=0..3) a[c,r] * B[r,p,l]`.

**I: independent fields.** Train one unrestricted T[c,p,l] per chart. S and I use the same shared decoder `[t1536,u16,normalized_g64,onehot_c16]→256 LeakyReLU(.1)→3 linear`. Output is `Y_c=y0_c+decoder(...)`. This local output is **not capped** and has no final ReLU. The change from R2's capped global endpoint is explicit: these are separately framed detail coordinates with a new local objective, so cross-round absolute scores do not isolate architecture.

At initialization draw B entries Uniform(−1,1), E entries Normal(0,.5²), and compile S's initial T into I byte for byte. Clone the same shared decoder. Freeze each chart/channel's initial feature mean/std, floor .001, identically for S/I. S trains through the compilation operation; its effective tables can be compiled once per active chart/update, preserving gradients into B and E. I then frees those table entries. Initial compiled-table/forward parity is a required backend check. Shared decoder hidden weights use leaky-Kaiming initialization; the final linear layer uses Xavier normal gain .01 and zero bias. No fitted warm start or teacher is used.

**D: dense local control.** Use fixed 64 Fourier features of the identical u: one 2D frequency per plane/band with Gaussian standard deviations (1,4,16,64), and sine/cosine of `2π bᵀu` in plane/band/sine-cosine order. There is no [0,1] remapping. Adapt the executable SHA-256/Box–Muller convention from [R2's repair](round2-revised.md), using prefix `p4-r3-fourier-v1`, seed 20261041, p=0…7, l=0…3 and k=0. Per-chart calibration normalization uses the same population-moment/floor policy.

Let v=[t1536,u16,normalized_Fourier64,onehot_c16], dimension 1632. A shared dense trunk produces h=LeakyReLU(Wv+b), dimension 256. Each chart has its own `[v,h]1888→46 LeakyReLU(.1)→3 linear` local head, giving `Y_c=y0_c+head_c([v,h])`. Thus **all raw source/neck information bypasses the shared trunk into each local head**. D has both learned shared features and independent local capacity, rather than being forced through a tiny common code. Its trunk copies S/I's initial first-layer bytes; its local heads follow the declared initialization policy, not a fictitious equal-function claim across different architectures/bases.

```
def local_coordinate(x, c, release):
    P, H = frozen_parent(x)
    require(c == frozen_tree(P))
    t = standardize(concat(H,x), frozen_global_stats)
    u = (2/pi)*atan(standardize(t @ Q.T, frozen_chart_stats[c]))
    base = (P - parent_mean[c]) / parent_radius[c]
    if arm in {S,I}:
        T = immutable_compiled_table(c)  # S: derived from frozen B,E; I: stored
        g = concat(bilinear(T[p,l], u[2*p:2*p+2]) for p,l in declared_order)
        v = concat(t,u,normalize_g(g,c),onehot(c,16))
        return base + linear_256_3(leaky(linear_1632_256(v),.1))
    v = concat(t,u,normalize_fourier(fourier(u),c),onehot(c,16))
    h = leaky(shared_linear_1632_256(v),.1)
    return base + local_head[c](concat(v,h))
```

Use declared streams: calibration IDs 20261039, Q 20261040, Fourier 20261041, bases 20261042, coefficients 20261043, shared head 20261044, dense local heads 20261045, events 20261046. Freeze array bytes, generator/QR sign convention, FP32 compiler/interpolation kernels, moment producer and hashes before outcomes. Q can be produced by thin QR of a Gaussian transpose with positive R diagonal; the actual result is serialized, never regenerated at serving. Population moments accumulate in binary64 and store FP32 statistics. Trainable state is exactly B/E/head for S, tables/head for I, trunk/local heads for D; all other quantities and memberships are frozen. No gradients flow into parent, Q, statistics, tree or source graph.

## Mechanism and its limits

At fixed coefficients, a basis coefficient affects only incident cells in **local projected coordinates**, but can affect many charts. The cross-chart table-gradient coupling contains `a_c·a_d`; this can transfer a reusable pattern or cause conflicting updates. A rare chart's locally normalized coordinate system is not automatically aligned semantically with another chart's. Learned coefficients and the shared head do not create missing source observations.

The flattened table matrix across charts is T=AB with rank≤4 before calibration normalization. This is a real restriction on field coefficients, not a rank theorem for the complete nonlinear decoder with t bypass. Five independent chart-feature patterns can require rank five; the math note gives an explicit residual lower bound. S therefore trades independent flexibility for a prior and fewer fitted coefficients. I can represent every S table state, but identical initialization does not imply identical optimization.

Linear interpolation obeys `Interp(sum a_r B_r,u)=sum a_r Interp(B_r,u)` in real arithmetic. For a frozen release, S can be compiled exactly into independent chart tables mathematically. This is a storage/training factorization, not indispensable dynamic inference. FP32 operation orders can differ, so the canonical served implementation uses the declared compiled tables; alternate factorized inference is not silently substituted.

Local standardization can allocate more address resolution to a chart's occupied projected ranges. Near u=0, one grid step corresponds approximately to π*scale_z[c]/(n−1) in Qt. It does not guarantee higher occupied-cell counts, semantic locality or joint support. Projection collisions survive centering/scaling, and every marginal plane vertex can be visited while a new combination remains unconstrained, as in the preserved R2 counterexample. No cell is deleted merely because training did not visit it. A newly arriving eligible record still gets the complete frozen field.

S/I compare sharing/factorization at lower resident trainable capacity; I/D compare basis/allocation/depth at nearly equal resident capacity. Neither isolates an abstract superiority of interpolation. Parent-in-window gains can arise from fresh local optimization; no chart-conditioning-only claim is made without a constant-chart local-objective control. That is outside this three-fit question.

## Capacity, serving compilation and paging

| Quantity | S shared bases | I independent tables | D dense local control |
|---|---:|---:|---:|
| Field/local coefficients | 348,160 basis values + 64 E | 1,392,640 table values | 1,392,560 local-head parameters |
| Shared head/trunk parameters | 418,819 | 418,819 | 418,048 |
| Total new trainable parameters | **767,043** | **1,811,459** | **1,810,608** |
| Direct factorized table reads/point | 1,024 scalars | 256 scalars | 0 |
| Canonical compiled table reads/point | 256 scalars | 256 scalars | 0 |
| Dense MAC/point, parent+Q included, compilation excluded | 3,985,152 | 3,985,152 | 4,071,434 |
| New FP32 weights+gradients+two moments | 12,272,688 bytes | 28,983,344 bytes | 28,969,728 bytes |

D differs from I by only 851 parameters (about .047%). Each D local head has 87,035 parameters versus 87,040 table values per I chart. D's pointwise active head/trunk state is 505,083 parameters; I's is at most 419,075 including looked-up values. Neither counts the common 3,546,371-parameter parent as free. Common Q occupies 98,304 bytes; chart/global statistics, tree, compiler state and source preprocessing are additional. All arms use dense AdamW, including unused local/chart values; sparse pointwise access does not remove full optimizer work.

S's new fitted/serialized parameter payload is about 57.7% smaller than I's. **That is not the deployed all-chart table size.** Compiling all 16 S charts creates 1,392,640 values, exactly I's table count. One complete forward compilation takes 16*87,040*4=5,570,560 multiply-adds; per-view compilation takes 348,160. Training compiles active charts with gradients, and its backward/materialization buffers are billed. Compiling all charts every one of 80K updates alone adds 445,644,800,000 forward MACs, before backward work.

Use a declared **one-current-chart cache** for the primary window-serving profile, with all compressed S bases resident; compare I with one paged table and D with one paged local head plus their respective shared blocks. The approximate new FP32 resident payloads are S 3,416,332 bytes (bases/E/head plus one compiled chart), I 2,023,436, and D 2,020,332, before metadata/parent. S is larger in this regime. With all charts compiled and bases discarded after loading, S and I have identical table/head payloads. With bases retained too, S is larger. Fully loaded compressed-factor execution is a separate latency/parity measurement, not the canonical mode claimed here.

Profile cold chart selection/compilation or paging, repeated queries in one chart, and mixed-chart batches with explicit grouping/cache misses; batch sizes 1,32,256 plus the evaluation batch. Charge canonical source/PCA preparation, parent/H, Q, normalization, interpolation/Fourier, shared/local heads, transfers and index/record loading when included. Small MAC differences do not imply a 20% latency win. All-chart export, bulk reference projection, index building and view loading are distinct work items.

Canonical preplaced storage is parent3D+one local3D+one-byte chart+uint64 ID = 33 packed bytes per record before indexes/alignment, or 13 incremental bytes if parent coordinates/IDs are attributed existing storage. Actual serialization may be larger. A 16D address alone cannot reproduce the decoder: optional full t caching still costs 6,144N bytes. At 100M records even balanced top-one windows contain 6.25M records; this card does not establish production window resolution.

## Same local source objective in every fitted arm

Use the existing directed weighted source graph after the declared self/family exclusions, without a new nearest-neighbor computation. Every graph endpoint used by this card must resolve into the registered A1M row universe; an outside endpoint fails producer qualification and requires an explicitly rebound information/cost ledger, not silent omission or resampling. Restrict existing edges to equal frozen chart IDs. Let S_c be chart members, d_i the retained outgoing weight of i, W_c the retained directed mass in c, W=sum W_c, and A the number of positive-retained-degree rows. Charts are top-one, so no overlap duplication arises.

Cycle those A positive anchors uniformly with a fixed seeded reshuffle, choose j proportional to its retained edge weight w_ij/d_i, and multiply the positive loss by A*d_i/W. Every positive anchor is visited before reuse. At least .999*A must be reached; report exact excluded/zero-retained-degree IDs rather than claiming all 1M rows are positively supervised. The expected positive event mass at fixed parameters is w_ij/W, as in P1's verified sampler.

For each positive item draw five **independent** negative events: chart c with probability W_c/W, anchor i uniformly from all S_c, then destination uniformly from S_c excluding self, entire family and original source-positive neighbors in either direction. Count rejection attempts. An empty allowed set contributes zero without redrawing chart/anchor. These negatives include zero-retained-degree anchors. Record exclusions and empty mass. No importance clipping or realized-weight renormalization is allowed.

For squared local display distance s, epsilon=1e−6, use `l_plus=log1p(s+epsilon)` and `l_minus=log1p(s+epsilon)-log(s+epsilon)`. Each item is `(A*d_i/W)*l_plus + sum_(five negatives) l_minus`; optimize the mean over 1,024 items. This gives a positive weighted average plus five times the declared independently uniform local-negative expectation. It differs from both R2's global BCE recipe and the parent's effective objective. No teacher-coordinate, auxiliary latent, smoothness, seam or occupancy loss is added.

Run **80,000 successful updates per arm, also the numeric minimum scientific endpoint for this version**: 81,920,000 positive and at most 409,600,000 nonempty negative pair events; attempted negative draws remain exactly 409,600,000. Total attempted pairs are 491,520,000 per arm, 1,474,560,000 for three fits. Up to 983,040,000 endpoint appearances per arm precede deduplication. That is up to 3,019,898,880,000 logical canonical-source bytes per arm at 768 FP32 values, not measured memory traffic. Hash identical positive/negative IDs, chart IDs, weights, empty cases, generator cursors and successful-update prefixes across S/I/D. Failed attempts and resumes have separate exposure/cost receipts.

Use FP32 forward/loss, LeakyReLU(.1), fresh dense AdamW lr .001, betas .9/.999, eps1e−8, decay .01 on all trainable parameters, no gradient clipping, cosine horizon 650,874. Observe at 40K and evaluate the final 80K checkpoint; this remains an active short-prefix screen, not convergence. Coefficient saturation, table/head scale, collisions and ineffective pair gradients are observed, not rescued by unregistered losses. Nonfinite values stop the recipe. Changing normalization, clipping or optimizer policy creates a new recipe.

The schedule is fixed: calibration diagnostics at initialization, 40K and 80K for each arm (nine passes); common support-count rebuilds at 40K and 80K (two); expensive reference scoring only at 80K. The 40K checkpoint is diagnostic, not a reduced scientific endpoint. No shorter-horizon ladder is authorized. The .999 positive-anchor coverage prerequisite remains separate from the 80K floor and neither proves convergence. If all three 80K fits, required producers, observers and final scores do not qualify, defer this whole card. Do not remove an arm, bypass, reference tier or decisive scorer to preserve a partial fit.

## Producers, observers and complete 2.50-hour accounting

Standalone work includes calibration/tree/frames/Q/statistics, one A1M parent/H/address pass, membership qualification, retained-edge/degrees/masses, conditional-negative sampling indexes, exact common event generation, three fits, diagnostics and all required projections/scoring. Existing parent fitting is inherited exposure, not a new fit in this budget; its actual serving cost remains included. Reuse of any P1/R2 artifacts requires identical parent/preprocessing, calibration/support IDs, tree, Q/statistics, graph/exclusions, event and metric hashes. Similar K or dimension is insufficient.

The preparation receipt records original graph E and retained E_R. A compact derived positive index alone can require `8*(N+1)+8*E_R` bytes for row pointers, uint32 destinations and FP32 weights, before sampling indexes; filtering is charged even though no new kNN graph is built. Original bidirectional-neighbor/family exclusions need their own exact memory/I/O bill. Unknown E is a future admission binding, not an assumed small constant.

Shared observation counts logical positive-weight vertex support, **not guaranteed nonzero learned-basis gradients**. For each of the 696,320 chart/plane/level vertices, maintain distinct-positive-anchor, distinct-all-row and repeated-endpoint counts using int64 row frequencies and checkpoint aggregation, not per-event vertex scatters. Pooled basis-address counts sum chart counts because top-one row sets are disjoint; they ignore the learned coefficient's magnitude and are labeled potential support. Model-specific gradient/saturation probes distinguish a zero coefficient from actual learning.

At N=1M, three chart-vertex banks take 16,711,680 bytes; three pooled banks 1,044,480; two row frequencies 16,000,000; two masks 250,000; FP32[N,16] addresses 64,000,000; chart IDs 1,000,000; canonical IDs 8,000,000; bounded label/probe metadata 106,496; scratch 8,388,608. A shared training-calibration cache of t and P costs 100,859,904 bytes, including its producer pass. Total incremental observer/calibration allowance is **216,361,168 bytes**, excluding graph, source arrays, model activations, compiled-table buffers and evaluator state. Charge any host/device duplicates or additional implementation scratch.

One shared full-prefix producer handles at most 1,064,960,000 logical row-frequency increments. Each of the two checkpoint rebuilds visits at most 128 million row/vertex incidences and performs up to 384 million chart-bank additions, plus bounded pooled reductions. Store checked int64 counts, attempted/committed cursors, hashes and snapshots; no full event dump is needed. Count only strictly positive registered interpolation weights, with canonical corner-support parity qualified. No occupancy computation is called free or cheap.

The bounded coupling probe selects two vertices from each chart/plane/level by a frozen hash (1,024 total), uses 16,384 calibration rows and 15 predeclared existing labels plus OTHER/MISSING, and stores int32[1024,17] counts. Also inspect 2,048 fixed existing-positive and 2,048 fixed uniform training pairs using their canonical source distances. Uniform pairs are not automatically distant. Label unavailability is reported. These samples expose some projection mixing, not complete joint support; no new graph is built.

At initialization/40K/80K, each arm probes the same cached calibration rows for observed t/u/feature/hidden/output ranges, floor amplification, collisions, radius drift, and local graph-loss terms. Scan S bases/coefficient values and compiled-table bounds, I bounds, and D/Fourier magnitudes; record adjacent-table slopes and bounded-tanh coefficient saturation. Every 1,000 updates log existing gradient norms by shared/local block without extra backward passes. All learned tables/features can grow despite bounded addresses; release bounds and finite checks follow R2's repaired policy. No global Lipschitz or conditioning guarantee is asserted.

Planning ceiling: **.25h** qualification and common producer (**.10h qualification + .15h producer**); **.55h S**, **.45h I**, **.45h D**; **.35h** final projections/scoring; **.25h** observers/diagnostics/export; **.20h** failure/closeout = **2.50h**. The companion CPU ceiling is **12 core hours**, with proposed peak host/device allocations each capped at **8 GiB** subject to actual free-space/sharing admission. The full pipeline cost pilot must include compilation/backward buffers, routing/grouping, source/graph reads, caches, observer kernels, nine calibration passes, checkpoint writes, and mandatory evaluation. The phase figures are caps, not measured nominal durations: require `1.25 * nominal_complete_work_forecast + .20h <= 2.50h`, so the nominal nonreserve forecast must be at most 1.84h. Optional 1M/window-range probes are not in the mandatory roster and are removed first if proposed; if the complete 80K minimum still cannot fit, defer. No development quality is used to shrink the control.

The [root admission contract](../../admission-and-budget.md) additionally binds the first cost-only probe to .10 GPU-stage hours, one CPU-core hour, 30 minutes elapsed, 8 GiB full process-host peak, this card's 8 GiB full-device cap, 1 GiB named-volume scratch and 64 MiB retained receipts, with at most two one-thread workers. A further named measurement tranche requires advance finite registration within the existing qualification allowance or a recorded portfolio transfer; neither is automatic. Scratch pilot updates are discarded unless the producer was prospectively declared/charged as production. Qualification covers parent/H recomputation, exact sampling/exclusions/empty sets, dense unused-parameter AdamW behavior, grouping, compilation/backward, cold/warm paging, simultaneous state lifetimes and the full scorer roster. Missing measurements leave qualification incomplete. All stricter aggregate, physical-disk and destination-floor limits apply.

If the exact entire common producer already exists under an admitted compatible card, incremental allocation is at most **2.35h**, with the .10h consumer qualification retained and actual loading/checking charged. This maximum .15h reuse credit is conditional, not an assumed saving. Exact existing truth may be reused with full attribution; otherwise source truth construction belongs in the forecast. Proposed retained artifacts are capped at **512 MiB** excluding attributed existing truth/models; reconstructible scratch has a **2 GiB** ceiling in addition to the registered source/graph input footprint. If graph/observer/evaluator scratch cannot fit those floors, defer before fitting.

## Endpoints, nulls and priorities

Use 4,096 fixed exposed development queries with clean65,536 and262,144 references, full-source top15/ties/exclusions, and the same source/reference identities for all arms. Score S/I/D, unchanged parent coordinates filtered into the exact same windows, and parent globally. C and payload must agree exactly for the local arms; any difference is an implementation error. Report C, 1−C, R_B, C−R_B and conditional R_B/C (undefined at C=0), B15/B250/B2000 and .01%/.1%/1% of **full** R, actual clipped budgets, zero recovery, inverse-budget unreachable tails, source-distance excess, and mean/p95/p99/max payload. Keep training/fitted-reference and unseen panels separate.

This means **ten mandatory final profiles**: five profiles per reference tier, with four distinct coordinate functions per tier because the two parent profiles can reuse identical coordinates but have different eligibility. Before earned parent/subset reuse, this requires 1,310,720 reference-row function evaluations, plus query projections, diagnostic passes and indexes. A loose full-scan upper accounting count is 6,710,886,400 geometric query/reference opportunities; this is not a measured runtime. Source truth, complete ties, inverse tails, severity gathers and simultaneous query-family intervals all remain on the complete cost roster. Before admission bind natural-query weights, supported cohorts, actual clipped budgets and the zero-control/no-eligible-candidate convention for relative p95 severity. No 40K reference score or optional 1M pass is silently added.

The primary population is **clean262,144** and the primary contrast is **S−I local R15**; clean65,536 is the mandatory secondary density check. Sharing is retained-fidelity evidence only if the prospectively frozen paired interval excludes harm worse than −.005. Require the same margin against D as the dense-utility guard, no broader recovery decrement worse than .005, zero-fraction increase worse than .01, or p95 source-distance-excess inflation above 10%. Register S−I and S−D as the primary noninferiority family and freeze the complete campaign query-family interval/multiplicity producer, other contrasts, tiers and cohort rules before outcomes; overlapping zero is not noninferiority. Conditional recall is secondary, not a substitute for full-source R. Report equal-chart and natural-query averages, boundary/low-C cohorts, rare marginal-support cohorts and coefficient/feature-range extremes regardless of sign.

A successful coefficient-compression result reports exact fitted parameters/artifact bytes and all compiled/paged deployment bills. The FP32 parameter-only denominators are fixed:

| Payload accounting | S bytes | I bytes | D bytes |
|---|---:|---:|---:|
| New fitted weights | 3,068,172 | 7,245,836 | 7,242,432 |
| Parent plus new fitted weights | 17,253,656 | 21,431,320 | 21,427,916 |
| New one-current-chart resident state | 3,416,332 | 2,023,436 | 2,020,332 |

For S versus I the parent-inclusive saving is exactly `4,177,664 / 21,431,320 = 19.4932649972%`. With equal additional common Q/statistics/tree/preprocessing payload K, it is `4,177,664 / (21,431,320+K)`, strictly smaller for K>0. Thus this accounting **necessarily fails the default 20% complete-byte criterion**, even though new fitted coefficients fall by about 57.7%. S also has larger one-chart resident state. A differently compressed serialization needs a new matched artifact bill; it is not an assumed route around this threshold. The quality route and an honestly measured complete-work advantage remain possible, not promised.

Interpret the comparisons at four separate levels:

| Evidence | Permitted inference | Still unidentified |
|---|---|---|
| S meets the registered noninferiority family versus I and D, with fewer new coefficients | Retained-utility package / coefficient-redundancy result | Whether the field contributes useful geometry; whether sharing transfers useful information |
| Existing diagnostics show nonzero field coefficients, gradients or functional dependence | The branch is populated, trained or affects outputs, according to the precise measurement | Useful pair geometry or recovery; these diagnostics are not interchangeable |
| A prospectively scored frozen field intervention changes recovery at fixed eligibility | Geometry/retrieval dependence of that fitted function on the branch | Benefit of learning fields rather than retraining the bypass; cross-chart transfer causality |
| S improves over I under matched events/initial effective tables | Evidence for the complete factorized optimization/regularization package | Unique semantic bases, isolated transfer mechanism or seed robustness |

The decisive null example is a decoder that sets all weights on g to zero and transmits raw x through its full-input bypass: `(LeakyReLU(x)-LeakyReLU(-x))/1.1=x`. Arbitrary tables then have no effect on geometry, so whole-package noninferiority proves no field benefit. Even nonzero field dependence is insufficient: a chart-constant branch can add the same translation to every point, changing coordinates and sensitivities while preserving all within-chart distances. Keep the full-input bypass; its fairness is more important than making the preferred branch indispensable. No new branch-sensitivity pass or fourth fit is mandatory.

If later selected as the single scoped diagnostic continuation, define the frozen intervention globally as `Y_c^0(x)=y0_c(x)+decoder([t,u,zeros64,onehot(c)])`, with every trained weight, parent, normalization and eligibility frozen. Zero means the **normalized** field input, equivalently its initial raw feature mean. Recompute both query and reference coordinates for this same function, never clamped queries against ordinary references. A primary-tier-only continuation requires 262,144 reference plus 4,096 query function evaluations, an additional coordinate index and complete metric/interval profile; coordinate arrays alone add 3,194,880 FP32 bytes before indexes, scoring tiles and source gathers. Projection includes the parent/full-input path unless exact qualified caches exist. There is no allocation for this optional profile in the minimum card; a later costed selection must fit the then-remaining allowance and cumulative `D<=.15*A`, with complete time/memory/scorer accounting. It is not a new fit, an automatic continuation or a requirement for a scoped package result. A translation-only effect would not establish retrieval dependence.

A package-quality route requires a useful +.005 R15 gain over D with the stated harm limits. A fully qualified neutral S/I/D result favors simpler/paged deployment and supports only the retained-utility package/coefficient-redundancy finding. I>D with S<I is compatible with insufficient rank, conflicting sharing, optimization or regularization under this recipe; it does not identify which. S>I, especially in sparse charts, supports the factorized package subject to those same alternatives. D winning is a useful dense-local result, not a failure of named windows.

Because eligibility is fixed, improved R at fixed C is local geometry evidence even when global parent B15 does not improve. C−R can shrink while 1−C remains the dominant limit; record both rather than rejecting the local result or claiming complete utility. Active curves, missing support, numerical failure or infeasible controls qualify negative conclusions. One fit per arm does not establish seed/support robustness or full-density success.

**Across three rounds:** allocate first to repaired R1 J/C/R_HX. It answers the direct display-gradient question with compact-code serving. R2 is next when projected local capacity versus a strong full-input dense package is the desired question. Keep R3 conditional by default: advance it after useful fixed-window geometry and a plausible field/allocation signal, or let it replace R2 if the portfolio prioritizes windows and the complete producer/control bill qualifies. A globally weak field with a clear crowding limit can still motivate this local test; global B15 is not a mandatory prerequisite. If ordinary dense local heads match the fields and page more cheaply, archive shared bases as a compression/training alternative. No extra follow-up fit is requested here; any diagnostic continuation must fit the common cumulative 15% rule and resolve a named uncertainty, while a new primary contrast needs explicit selection.

No GPU, source corpus, checkpoints/models, graph generation, protected outcomes, queue or child agents were used. Only original tiny scalar algebra/accounting checks accompany this research submission. All earlier round files and reviews remain preserved.

## Later context, separately dated 06:45 UTC

The [06:45 evidence update](../../evidence/context-update-0645.md), read for this revision, reports an unresolved additional tight-neighbor local-geometry effect for MONET and a negative broad-budget effect in a frozen **native2D, anchor-insertion** overview-window comparison. That is a different placement, parent and optimization contract from this native3D feed-forward card. It strengthens the reason to preserve filtered-parent and full-input dense controls; it neither changes this card's source after seeing outcomes nor supplies evidence for shared fields. The original 06:23:17 proposal freeze and earlier evidence boundary are not rewritten. R1 J/C/R_HX remains first; this R3 alternative remains conditional and unfunded until complete cost admission.
