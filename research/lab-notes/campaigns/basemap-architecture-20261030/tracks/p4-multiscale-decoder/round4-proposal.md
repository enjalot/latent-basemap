# P4 round 4: allocate a fixed field budget to occupied projected regions

**Independent research proposal, October 30, 2026. Proposed card `P4-R4-frozen-occupancy-v1`; not admitted.** My recommendation is to archive this as a conditional alternative, retain R1 as the first P4 allocation, and select R4 only if coefficient location becomes a consequential question after useful local geometry is established. This is one possible replacement for P4's existing **2.50 GPU-stage-hour** breadth slot inside the 48-hour portfolio, not another tranche.

The candidate chooses a fixed number of fine-grid vertices from training interpolation occupancy, then freezes that allocation before the first model update and before serving. A complete uniform field and a dense local decoder receive the same source inputs, window memberships, graph events **and allocation information**. All three are necessary. The comparison asks whether redistributing a fixed trainable coefficient budget buys useful local geometry; it does not promise smaller weights, faster lookup or a better router. [Math](round4-math.md) gives the conditional proxy theorem and failures; [sources](round4-sources.md) records primary reading.

## What changes from earlier P4 cards

R1 asks whether joint display-gradient learning of a small geometric code helps. R2 compares global projected fields with Fourier/dense controls. R3 restricts local fields by sharing four bases across fixed charts. R4 instead gives each chart independent values, changes **where and at what resolution** those values live, and pays for the training-occupancy producer. It uses neither FiLM nor a chart hypernetwork, learned routing, attention memory, a source-anchor insertion rule or per-arrival optimization.

The current [06:45 evidence](../../evidence/context-update-0645.md) separates native insertion gains from additional local geometry. Its MONET tight-budget local-geometry increment remains uncertain under a different native2D anchor contract. It does not validate sparse fields. The relevant response here is to retain a filtered-parent incumbent and a strong full-input dense control; this card does not switch source after that evidence or retrospectively change earlier evidence cutoffs.

## Literature choices and assumptions

[Instant-NGP](https://arxiv.org/html/2201.05989v2) makes a fixed array budget useful through multiresolution hashed feature lookup; collisions share gradients. I reject hashing here to keep the allocation contrast distinguishable from collision interference. [NGLOD](https://arxiv.org/html/2101.10994v1) supports sparse multilevel features when surface support is known. [Plenoxels](https://arxiv.org/html/2112.05131v1) shows why neighboring interpolation support matters during pruning. Neither geometric occupancy nor rendering relevance is available for semantic embeddings. The [source ledger](round4-sources.md) identifies the actual equations, supervision and tested domains; none of their speed numbers is a basemap cost forecast.

An octree in 16D or 768D would have an impractical branching/interpolation burden. This proposal retains eight 2D address planes inside a frozen 16D projection. That is a tractable marginal representation, not a claim that an embedding has physical spatial axes. Full H+x remains available to every learned output path. Higher plane resolution cannot resolve an actual projection collision or supervise a missing combination of planes.

A separable quantile warp is a simpler adaptive alternative: it can change one-dimensional address spacing with very little retained state, but cannot independently allocate slots to different two-dimensional joint-density regions that share axis marginals. R4 chooses explicit within-plane allocation to study that distinction. It is not a claim that the extra bitmap work will beat a quantile warp; that comparison is untested, and no fourth fit is added.

## Common source, windows and frozen producer

Use exactly R3's retained MONET A4M small native3D parent at 650,874 successful updates, with P∈R³ and H∈R⁷⁶⁸, and canonical x∈R⁷⁶⁸. Bind actual checkpoint, preprocessing, graph/roles and historical exposure before admission. Parent weights are frozen. New-head support is the same registered A1M population, N=1,000,000; this is not a 1M-total-information system. Unknown upstream overlap remains unknown.

Use the complete deterministic tree/address/frame specification in the now-frozen [R3 revision](round3-revised.md):16,384 training-calibration IDs selected/ordered by seed 20261039 hash then canonical ID;16 coordinate-only parent3D leaves; largest splittable leaf and longest axis with the declared path/axis tie rules; distinct split values, `<=` left and `>` right; never split identical coordinates by ID. Require16 leaves, at least64 calibration rows per leaf, finite values, positive global parent radius, no empty full-support chart, chart fractions in[.25/16,4/16], and positive retained graph mass per chart. Failure leaves this version unqualified, not silently repartitioned.

Standardize t=[H,x] to 1536 dimensions with training-calibration population moments and scale floor.001. Freeze Q[16,1536], seed 20261040 Gaussian thin-QR with positive R diagonal. Freeze chart moments of Qt, floor.001, and chart parent mean/radius, radius floor1e−6 times positive global parent RMS. Binary64 moment accumulation and FP32 stored arrays, exact row order, kernels and hashes are part of identity. Then

```
u_c = (2/pi)*atan((t @ Q.T - mu_z[c])/scale_z[c])   # [B,16]
y0_c = (P(x)-mean_parent[c])/radius[c]             # [B,3]
```

The common pre-fit producer streams all N registered rows in canonical-ID order, computes P/H/u and membership, and writes a paid FP32[N,16] address cache. It computes full-support positive-weight counts at every candidate vertex, and squared-interpolation scores on the fine levels. All rows contribute once; graph degree, labels, losses and future queries do not affect allocation. The fixed A mask, hashes and producer receipt are sealed before initializing the trainable heads. New arriving rows never alter them.

The existing graph is filtered to same-chart edges with exactly R3's family/self rules. Every used endpoint must resolve into the A1M universe; an outside endpoint blocks qualification rather than being omitted. Calibration, source/address production, original and retained edge counts, conditional-negative indexes and event generation all have owners and costs. There is no new neighbor graph.

## Concrete allocation and lookup

Each chart has eight address planes. Grid vertex counts are n=(8,16,32,64,128) on[-1,1]², with two trainable channels per allocated vertex. Levels8/16 are complete in both field arms. On each fine chart/plane/level group compute

`score[v]=sum_training_rows alpha_v(u)^2`,
`support[v]=sum_training_rows 1[alpha_v(u)>0]`.

Use the actual canonical FP32 interpolation weights; accumulate squares in binary64 in a fixed deterministic reduction order. No nondeterministic atomic sum may silently define a different top-K producer. Ties use SHA-256 of the ASCII tuple `p4-r4-slot-v1|20261058|c|p|n|v`, ordered as a 256-bit unsigned integer, then canonical vertex index. There are no padded decimal fields or trailing newline. Store the selected vertices in increasing vertex-index order for lookup. If fewer than K vertices have positive score, fill the quota using this same zero-score tie order and report the unused fraction; do not grow the table.

| Fine-level allocated vertices, per chart/plane | n=32 | n=64 | n=128 | Total |
|---|---:|---:|---:|---:|
| **A**, top-score sparse field |512|1,536|3,072|5,120|
| **U**, full uniform field |1,024|4,096|0|5,120|

Both have1,392,640 trainable field scalars including coarse levels. The quotas are fixed, not selected from quality or optimized by the producer. They preserve each chart's budget but can deprive a rare subregion within it. Because A also moves coefficients to the new128 level, A−U identifies this complete allocation package; it does not separate within-level occupancy selection from the resolution allocation. A fourth fit to separate those questions is not requested.

A stores each fine group's mask as a uint64 bit vector, uint16 exclusive population-count prefixes and a uint32 offset into packed FP32 values. A selected vertex gets its unique rank among set bits; an unselected vertex returns exactly[0,0]. There is **no hash collision** in value lookup. U stores complete 32/64 arrays and returns zero at 128. Frozen bitmaps require 432,388 bytes before serialization headers, or 27,028 bytes for one paged chart. Dense expansion of A with zeros is an exact mathematical equivalent, but would surrender its sparse representation; no runtime equivalence is assumed without kernel parity.

Serialize arrays little-endian with a versioned header: groups are ordered(chart,plane,fine-level 32/64/128); bit zero is the least-significant bit of its uint64 word; prefixes reset for each group; offsets count two-channel vertex rows, not scalar coefficients. Values use FP32. Feature order is plane then coarse 8 channels, coarse 16 channels, summed-fine channels; mask order is plane, fine level, then(1,x,y,xy). Hash all arrays and the header. Changing allocation creates a new release and requires its coordinate/index rebuild bill; no live release mutates in place.

Canonical interpolation uses `q=(u+1)*(n-1)/2`, `i=min(floor(q),n-2)` and fraction q−i in each axis. Corner order is(00,10,01,11), vertex index i+n*j, and the products of the two linear weights define α. Accept finite FP32 u∈[-1,1], including rounded endpoints. Reject invalid inputs/ranges rather than clipping secretly. At u=1 the last cell has fraction1; zero-weight gathered corners do not count as exposed. Freeze exact FP32 operation/FMA conventions and qualify lookup/corner support against the scalar reference before fitting.

Pre-fit qualification requires finite P/H/t/statistics, valid address ranges, exact selected-cardinality/rank-prefix checks, and initial A/U forward parity under the chosen backend. Qualify canonical point/batch/chunk/permutation, reload, chart-paging and appended-population placement invariance, with its exact arithmetic policy frozen before outcomes; the scalar fixture does not establish backend parity. Raw mask-moment bounds are checked with a registered numerical tolerance of 32 FP32 machine epsilons; this is a rounding check, not a learned-output bound. At each declared diagnostic compute per-channel zero-expanded table/sum bounds in binary64; reject a nonfinite bound or one above `float32_max/16`, while independently requiring finite observed hidden/output/loss/gradient values. Finite but large slopes or activations are reported without an unregistered clipping/normalization rescue. As in R2/R3, a finite coefficient bound alone does not establish safe arithmetic for arbitrary future t.

## Same allocation information, full inputs and a strong dense control

The allocation bitmap is itself information learned from training support. Therefore U and D receive it too. For every fine plane/level compute the four interpolated moments of its A mask: `sum alpha*b*[1,vertex_x,vertex_y,vertex_x*vertex_y]`. Concatenate these24 groups into m[B,96]. These fixed features describe allocation, contain no learned field values, and are continuous. They determine the weighted selected corners of a known cell in real arithmetic; the mathematical inverse can be ill-conditioned and is not assumed to be performed by D. Neither the full support-count array nor the squared-score array is a serving input to any arm.

For A/U, each plane emits `[g8[2],g16[2],g32[2]+g64[2]+g128[2]]`, six channels, for g[B,48]. Use raw field features, **without** R3's initial per-channel feature normalization. This deliberate new recipe permits equal A/U initial functions: clone common coarse Uniform[-1,1] values and set every fine coefficient to zero. Clone the shared decoder, y0 and m. Fine-table derivatives can still be nonzero through the randomly initialized head. This is equal initial computation, not equal future optimization or an extra warm fit.

**A/U decoder:** v=[t1536,u16,g48,m96,onehot_chart16] has dimension1712. Use `1712→256 LeakyReLU(.1)→3 linear`, and `Y_c=y0_c+decoder(v)`. It has 439,299 parameters. Local outputs are uncapped; no final ReLU, teacher or auxiliary loss is added.

**D dense local decoder:** replace g by 48 raw Fourier features, eight planes times three Gaussian frequency bands with standard deviations(1,8,64), one 2D frequency and sine/cosine per band. Use the [repaired R2 SHA-256/Box–Muller convention](round2-revised.md) with prefix `p4-r4-fourier-v1`, seed 20261054, p=0…7, l=0…2 and k=0. Evaluate `sin/cos(2*pi*b^T*u)` without remapping u to[0,1]; serialize frequency bytes and use plane/band/sine-cosine channel order. No feature normalization is applied. All m, u, t, chart and event inputs are identical to A/U.

D uses a shared `1712→256 LeakyReLU(.1)` trunk, then independent chart heads `[v,h]1968→44 LeakyReLU(.1)→3 linear`. Thus **the complete source/neck vector bypasses the shared trunk into each local head**. D has 1,826,864 parameters, only5,075 fewer than A/U (0.277%). Its local heads have86,771 parameters each versus 87,040 field scalars per chart. Its depth and Fourier features differ; this is a strong full-information allocation package, not a mathematically nested field model. Trunk bytes copy A/U's first layer, but no equal D starting-function claim is made.

Use seed 20261055 for coarse values,20261056 for the common hidden/readout initialization,20261057 for dense local heads, and inherited event seed 20261046. Hidden layers use leaky-Kaiming initialization; final linear layers use Xavier-normal gain.01 and zero biases. Freeze actual arrays and backend identity. Only field/head parameters or D trunk/local-head parameters train; parent, Q, statistics, allocation, charts and all producers stay frozen.

```
def place_detail(x, requested_chart, release):
    P, H = frozen_parent(x)
    c = frozen_tree(P)
    if requested_chart != c:
        return Ineligible(parent_coordinate=P)
    t, u, y0 = frozen_transforms(H, x, P, c)
    m = mask_moments(frozen_A_bitmap[c], u)        # [96], every arm
    if arm in {A, U}:
        z = [bilinear_registered_values(c,p,n,u) for p,n]
        g = concat(z[p,8],z[p,16],z[p,32]+z[p,64]+z[p,128] for p)
        v = concat(t,u,g,m,onehot(c))             # [1712]
        return y0 + shared_field_head(v)
    v = concat(t,u,frozen_fourier48(u),m,onehot(c))
    h = leaky(shared_trunk(v), .1)
    return y0 + local_head[c](concat(v,h))
```

## Persistence and interpretation

The release includes parent/preprocessing, Q/statistics/frames, coordinate-only tree, bitmaps/rank prefixes, weights, kernels and hashes. A source row always has the same root and eligible detail coordinate under that release. Missing fine slots fall back to zero fine contribution, with coarse/full-input paths still evaluated; they do not trigger fitting, repartitioning, reference search or new allocation. Nonfinite evaluation is an explicit failure. Retained training samples are not queried at serving.

Use R3's exact root-only interface: `memberships(x)=[parent,c(P(x))]`; explicit `place`/`switch` outside c returns ineligible plus parent fallback. `select_region(frame="root",closed_box,release)` returns named leaves whose strict-lower/closed-upper halfspaces intersect the box. `select_records(frame="root",closed_box,view,release,population_revision)` selects records by **P inside the box and, for a detail view, membership in that view**, then returns its coordinates. For leaf(L,U] and closed box[a,b], intersection requires `a<=U` and `b>L` on every axis. Local/camera boxes are unsupported. Exact index/release/population revision and scalar/index parity remain required. There is no automatic union, sibling overlap, smooth zoom or shared metric frame.

The mathematical benefit is modest: under an independent equal-variance coefficient prior, top squared-occupancy scores minimize expected omitted-feature error **conditional on quotas**. That prior is not the graph objective. The rare-region counterexample shows the most visited region can be the wrong place to spend the last coefficient. More marginal coverage also does not identify combinations of planes. The full-input path can compensate, making a good complete output compatible with an unused field branch. Even a nonzero branch can only translate a chart. Preserve those R3 attribution limits.

## Events, objective and minimum horizon

Use R3's exact local source objective and exclusion policy. For retained positive outdegree weight d_i, total directed weight W and N_+ positive-degree anchors, cycle positive anchors uniformly without reuse before the fixed reshuffle, sample j with probability w_ij/d_i, and weight the positive loss by N_+ d_i/W. At fixed parameters the expected positive edge mass is w_ij/W. Require at least.999 N_+ distinct anchors reached and report zero-degree/omitted rows separately.

For each of 1,024 positive items draw five independent negative events: chart by W_c/W, anchor uniformly from all chart rows, and destination uniformly from that chart excluding self, whole family and original source positives in either direction. An empty allowed set contributes zero without redrawing chart/anchor. Count rejection attempts and qualify the exact conditional sampler/index. For squared local distance s, epsilon1e−6, use `l+=log1p(s+epsilon)` and `l-=log1p(s+epsilon)-log(s+epsilon)`. Average weighted positive plus five negative terms over the 1,024 items. Do not clip importance weights or normalize by their realized batch sum.

All three fits start fresh, use the identical successful-event stream, and run **80,000 successful updates, also the minimum**. No shorter ladder is allowed. Use FP32 forward/loss and fresh dense AdamW(.001,.9/.999,epsilon1e−8,decay.01), including unused allocated coefficients, with cosine horizon650,874 and no gradient clipping. Each arm attempts491,520,000 pairs and at most983,040,000 endpoint appearances; three fits attempt1,474,560,000 pairs. Up to 3,019,898,880,000 logical input bytes per arm precede endpoint reuse; this is not measured traffic. Attempted work, empty negatives, weights, IDs and cursors are hashed and billed; failed attempts never masquerade as successful exposure.

Calibration diagnostics occur at initialization/40K/80K for each arm, nine passes total. Shared event-support counts rebuild at 40K/80K, twice. Only80K receives full-reference scoring. Observe observed ranges, zero/rare slot fractions, feature and zero-expanded edge bounds, collision/radius drift and existing gradient norms every 1,000 updates without extra backward passes. No coefficient reallocation, smoothing penalty or loss rescue follows the diagnostics. Nonfinite behavior stops the recipe and remains a qualified negative/invalid result, not evidence against all fields.

## Capacity, producers and observer bill

| Quantity | A sparse allocation | U full uniform grids | D dense local |
|---|---:|---:|---:|
| New fitted parameters |1,831,939|1,831,939|1,826,864|
| FP32 weights |7,327,756 B|7,327,756 B|7,307,456 B|
| Weights, gradients and two FP32 moments |29,311,024 B|29,311,024 B|29,229,824 B|
| New one-chart weight payload |2,105,356 B|2,105,356 B|2,101,196 B|
| Maximum learned field scalar reads/point |320|256|0|
| Dense MAC/point including parent+Q, excluding lookup/moments |4,005,632|4,005,632|4,091,588|

The parent adds14,185,484 FP32 weight bytes to every deployment; Q adds98,304 bytes and all statistics/tree/source preprocessing also count. Every arm additionally uses the same432,388-byte full A registry, or 27,028 bytes for a paged chart. A/U field and D local-head paging must be measured. Fine-level mask moments visit96 corners per point and compute384 weighted moment terms in every arm, even D. A can reuse its bitmap tests for field lookup; U/D still pay for the allocation-input producer. Fixed-budget sparse allocation does **not** save fitted-weight bytes against U, and A can perform more field lookups. Small MAC differences do not imply a speed advantage.

The observer covers all candidate vertices, including omitted ones: `V=16*8*(8²+16²+32²+64²+128²)=2,793,472`. Initial full-support int64 counts need22,347,776 bytes. Fine binary64 score arrays need22,020,096 bytes. Three event-support banks—distinct positive anchors, distinct all endpoints, repeated endpoint touches—need67,043,328 bytes. Two int64 row-frequency arrays need16,000,000 bytes; two seen bitsets250,000; canonical addresses64,000,000; chart IDs1,000,000; canonical IDs8,000,000. The calibration t/P cache is 100,859,904 bytes, bounded probe metadata124,928 and scratch8,388,608. Including the registry gives a **310,467,028-byte incremental observer/allocation/calibration allowance**. Source/graph/index state, model activations, source-loader buffers, device duplicates, checkpoint transaction copies and evaluator state are separate.

Initial full-support counting visits at most160M row/vertex incidences; fine squared scoring adds at most96M weighted contributions. Deterministic sorting/top-K covers384 groups and 2,752,512 candidate entries. The producer must price reduction order and scratch; a high-level loop is not a speed claim. At each40K/80K rebuild, at most160M incidences produce480M bank additions, or 960M additions over both checkpoints. Shared event bookkeeping contributes at most1,064,960,000 logical row-frequency increments. All counts use checked int64 and actual positive interpolation weights. Potential occupancy is not a nonzero field-gradient count, and common m features can learn from a support pattern even when field gradients are zero.

The bounded coupling probe uses two hash-fixed vertices per chart/plane/level (1,280 total),16,384 calibration rows and 15 predeclared existing labels plus OTHER/MISSING. Keep2,048 fixed existing-positive and 2,048 fixed uniform training pairs with actual source-distance summaries; uniform is not synonymous with distant. No new graph or label inference is introduced. For a common rare-support cohort define `rho(q)=min_(p,l fine) sum_v alpha_v(u_q)*log1p(full_support[v])`; freeze the 10th-percentile calibration cutoff before fitting. Also report any positive interpolation mass on never-visited fine vertices. These are marginal diagnostics, not joint-support certificates; unsupported query families/cohorts remain unmeasured.

The address cache, full-support/score arrays, two event-counter snapshots, six exact-resume checkpoints (40K and 80K for three arms, FP32 weights plus two moments), registry and bounded probe data total 416,289,652 planned bytes before headers, hashes and per-query summaries. This leaves120,581,260 bytes within a 512 MiB retention cap. The100.86MB calibration cache is reconstructible scratch, not retained in that tally. Source truth and parent are attributed existing inputs only when exact qualified artifacts exist. Temporary coordinate/index arrays and atomic-write copies count toward physical peak; projected reference coordinates need not be retained after validated summaries. A full t cache would cost6,144N bytes and is not included. Preplaced record storage remains33 packed bytes/row before indexes or 13 incremental bytes when root/IDs are explicitly attributed.

## One complete future comparison, not an entitlement

Standalone stage ceilings are **.35h** qualification/preparation (.10h cost-only probe, .15h common parent/chart/address/event producer, .10h allocation/registry producer), **.45h A**, **.45h U**, **.45h D**, **.35h final projections/scoring**, **.25h observers/diagnostics/export**, and **.20h failure/closeout**, totaling **2.50h**. These are unmeasured caps. Require `1.25*nominal_complete_work+.20<=2.50`, hence nominal nonreserve work≤1.84h. No fitting starts without a complete measured forecast. Archive/defer if it does not fit; do not remove D/U, lower80K, or discard observers/scoring to retain the candidate.

The companion ceilings are12 CPU-core hours,8 GiB complete host and 8 GiB device peak,512 MiB new retained artifacts and 2 GiB reconstructible scratch, subject to all stricter [root admission](../../admission-and-budget.md), destination and aggregate commitments. Bind at most96 hours elapsed per card. The first probe separately obeys .10 GPU-stage hour, one CPU-core hour,30 minutes elapsed,8 GiB host/device,1 GiB named-volume scratch and 64 MiB receipts, with at most two one-thread workers. It measures complete forward/backward/dense optimizer/sampler paths, exact bitmap-rank and moment kernels, cold/warm paging, simultaneous lifetimes and intended-size scorer state. Compilation/startup, failed probes and GPU reservation during CPU producer work are charged. No throughput or GPU use is claimed by this research.

Compatible reuse can remove at most the separately owned .15h common producer, giving a 2.35h incremental ceiling only if the **exact** P/H/preprocessing, support/calibration IDs, tree/frames/Q/statistics, address bytes, graph/exclusions and complete event producer already exist with matching receipts. Bind that subtask before execution; a similar R3 producer is not automatic credit, and actual loading/validation remains paid. R4's new allocation/moments, expanded observer grids and new fits cannot reuse R3 fitted I/D checkpoints or old normalization. Producer cost is charged once and attributed to each consumer; historical parent fitting remains inherited exposure. No repeated card or diagnostic allowance enlarges the 48-hour total.

At80K, score4,096 fixed exposed queries against mandatory clean65,536 and 262,144 references. A/U/D, filtered parent and global parent produce **ten final profiles**. There are four coordinate functions per tier; before earned parent/subset reuse,1,310,720 reference-row function evaluations plus query work. A loose full-scan account is 6,710,886,400 geometric query/reference opportunities, not a runtime forecast. Include exact full-source top15/ties/family exclusions, truth construction when unavailable, actual clipped budgets15/250/2000 and.01%/.1%/1% of full reference count, C/R decomposition, conditional recovery undefined at C=0, zero recovery, inverse-budget unreachable tails, source-distance excess, payload tails, indexes and interval computation. The nine calibration passes are not nine additional reference scores. There is no mandatory1M, second-seed or fourth-fit pass.

The primary population is clean262,144. Register A−U R15 for a useful **+.005 allocation-package effect**, A−D with a **−.005 noninferiority margin**, and A−filtered-parent R15 for a useful **+.005 local-utility effect**, with a simultaneous paired query-family interval family. The appropriate lower interval endpoint must exceed the registered useful margin or noninferiority threshold; a mean gain or an interval overlapping zero is insufficient. Broader recovery harm worse than.005, zero-fraction increase worse than.01 or p95 source-excess inflation above10% blocks the corresponding utility route. Bind natural-query weighting, supported cohorts, clipping and zero-control/no-candidate severity conventions before admission. Report all same-cohort/equal-chart summaries and clean65,536 as the mandatory secondary density check. Fixed membership requires identical C and payload across local arms; any discrepancy is implementation error.

An allocation effect can be supported while local utility versus parent fails; preserve both facts. A>D but A≈U supports a field package, not adaptive allocation. A>U with D better supports the allocation contrast but favors the dense implementation. A≈U≈D can be retained-utility evidence only if the registered noninferiority intervals justify it; it identifies neither useful fields nor their transfer. A precise small effect, an imprecise effect, numerical failure, inadequate exposure, resource limitation and unsupported rare cohorts get different learning-record labels. One fit per arm and fixed support do not establish seed or support-draw robustness. Any later field-clamp or allocation-only ablation is a separately selected costed question, not a free rescue.

## Allocation decision across all four rounds

1. **First: R1 J/C/R_HX.** It directly addresses learned geometric bottleneck/display-gradient coupling with its decisive direct residual control.
2. **Conditional next: R2**, when the portfolio wants the global field-versus-dense capacity question. Choose **R3 instead** when persistent windows and coefficient sharing are the prioritized operation and its complete producer/control bill qualifies. Useful local geometry may survive a weak global map or a routing coverage limit; no retroactive global-B15 gate is added.
3. **Archive R4 by default.** It is a concrete new allocation question, but gains no coefficient-byte advantage over U, has extra registry/moment work, and uses a density proxy that can spend capacity away from important rare relations. Reconsider if useful fixed-window geometry is established, uniform fields show consequential underused/overloaded projected regions under compatible statistics, and the full three-arm80K card fits. Direct measurements at 128 require this paid producer, not extrapolation from a 64-level observer. Earlier failures remain recorded; selecting this new question requires a new immutable selection and commitment.

No GPU, source corpus, model/checkpoint, new graph, queue, protected role or child-agent work was performed. Only primary literature, symbolic reasoning and a small scalar/serialization fixture support this proposal. It is ready for adversarial design review, not execution or promotion.
