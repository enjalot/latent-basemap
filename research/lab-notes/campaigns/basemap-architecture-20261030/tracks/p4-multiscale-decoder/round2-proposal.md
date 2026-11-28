# P4 round 2: projected feature planes with a full-input bypass

**Independent second proposal, October30,2026; proposed, not admitted.** No other unpublished second-round draft was read. Round-one files are preserved. Supporting artifacts: [derivations and counterexamples](round2-math.md), [primary-source ledger](round2-sources.md), [tiny checks](round2-checks.json).

The selected mechanism is a bank of learned2D feature tables at four resolutions. A fixed32D projection of the frozen parent neck and raw source vector supplies their lookup coordinates. **The complete parent-neck and raw-input features also reach the display head directly.** The address projection is therefore not an additional information bottleneck. Only four vertices per plane/resolution contribute to one point, allowing many resident parameters with limited per-point lookup work.

This differs from round one's FiLM decoder: input location chooses local learned coefficients; there is no state-generated affine modulation, chart expert, attention memory or continuous-scale claim. The first discriminator compares this table allocation against both a small Fourier-feature head and a nearly exactly parameter-matched larger Fourier MLP, all with identical source/neck information. The strongest objection is that locality in a2D projection need not match source locality; fine tables may learn sparse training accidents while a dense network generalizes better.

## Why choose planes after comparing the field mechanisms?

| Candidate | Relevant computation | Decision for this proposal |
|---|---|---|
| Fourier features | Fixed sine/cosine features alter the decoder's input basis. | Mandatory comparator: cheap, dimension-linear, and capable of explaining a gain attributed merely to finer frequencies. No learned local storage. |
| SIREN | Sinusoids inside every dense layer, with specialized initialization. | Credible dense alternative, but changes activation/optimization while leaving all weights active. It does not test sparse local capacity; defer it rather than add a fourth fit. |
| Full sparse/hash grid in32D/768D | Multilinear interpolation still touches2^D corners even if hashing caps resident entries. | Reject this literal transfer on computational grounds, not the entire grid family. Hashing alone does not solve high-dimensional addressing. |
| All-pair factorized planes | Every coordinate pair gets a2D table. |496 planes at32D and294,528 at768D are unnecessary for a first experiment; they also assume useful coordinate-pair structure. |
| **Selected projected planes** |16 fixed2D projections,4 resolutions,4 channels/vertex; concatenate their outputs and preserve full input. | Chosen: an explicit capacity-allocation intervention with bounded lookup cost and visible projection/support failures. |

The primary sources are [Fourier Features](https://arxiv.org/html/2006.10739v1), [SIREN](https://arxiv.org/html/2006.09661v1), [Instant-NGP](https://arxiv.org/html/2201.05989v2) and [K-Planes](https://arxiv.org/html/2301.10241v2). Their tested coordinate domains, losses and implementation assumptions differ from this problem; precise claim scopes are in the ledger. In particular, the proposal concatenates selected plane features instead of importing K-Planes' product over all coordinate pairs. We deliberately omit its space/time priors because embedding axes are not known spatial or temporal coordinates.

## Evidence and scope

The [comparison contract](../../comparison-contract.md), [navigation contract](../../navigation-contract.md) and [04:06 evidence update](../../evidence/context-update-0406.md) were read. Native3D is now a serious baseline in both datasets. The update reports local native3D–2D B15 gains at clean262,144 of1.948pp in OpenAlex and3.024pp in MONET; those anchor-insertion results are not neural projector evidence or proof that local3D beats global3D. OpenAlex neural dense clean6,275,644 B250 improves9.010%→15.514%, while absolute fine recovery remains weak. Baselines must be refreshed after the active campaign closes.

The earlier frozen-code coordinate students optimized an inadequate target. This proposal instead supervises the actual display from source relations. It does not infer success from high-dimensional recall or MSE. Reading x alongside H also prevents a terminal parent activation collapse from being an unavoidable information loss in the new path, but the retained small-parent experiment does not diagnose the separate307-input large-parent collapse. Pair-loss clipping, displacement reach and low output dimension remain limitations.

This is primarily **contract F**, with one learned native3D endpoint and the retained parent available as another immutable global view. Grid resolution is internal input-address resolution. It is not a semantic hierarchy and is not a new serving zoom axis.

## Exact minimum forward computation

Use the retained MONET A4M small native3D parent at650,874 updates, unchanged. Canonical input x has768 dimensions. Frozen source preprocessing/PCA and parent functions P(x),H(x) retain their existing exposure. Parent weights do not receive gradients.

1. On16,384 prospectively fixed training-support calibration rows, compute mean and standard deviation for concat(H,x). Set every scale to max(std,1e−3), then freeze. This invertible affine transform gives **t[B,1536]**. It does not change P or source truth.
2. Draw a seeded Gaussian32×1536 matrix and orthonormalize its rows once; freeze the resulting **Q[32,1536]** and its exact bytes. This is not regenerated during serving. Calibrate mean/std of Q t on the same training rows with the same positive floor. Set `z=(Qt-mu_z)/sigma_z`, then `u=(2/pi)*atan(z)`, shape **B×32**. The16 disjoint pairs of u define the planes.
3. For each p∈{0,…,15} and n∈{16,32,64,128}, learn **T[p,n]:n×n×4**. Bilinearly sample at u[p]∈(−1,1)^2. Concatenate all16×4×4 scalar features into **g[B,256]**. Tables use dense collision-free addressing; “sparse” refers to active interpolation support, not a hash table or sparse allocation.
4. Concatenate `[t,u,g]`, shape **B×1824**, apply `1824→256 LeakyReLU(.1)→3 linear`, and output

   `F(x)=P(x)+(r0/sqrt(3))*tanh(readout(x))`.

Here r0 is the frozen parent's RMS radius about its calibration mean, rho=1. The actual component cap is r0/sqrt(3); no target outside that box is promised reachable. `parent` returns P exactly, while `field` returns F. No intermediate state is trained or admitted.

```python
def place(canonical_x, view_id, release):
    y0, neck = frozen_parent.forward_with_neck(canonical_x)
    if view_id == 'parent':
        return y0
    t = (concat(neck, canonical_x) - mean_t) / scale_t
    z = (t @ Q.T - mean_z) / scale_z
    u = (2 / pi) * atan(z)
    feature_parts = []
    for plane in range(16):
        uv = u[:, 2*plane:2*plane+2]
        for n in [16, 32, 64, 128]:
            feature_parts.append(bilinear(table[plane, n], uv))
    g = concat(feature_parts)                 # [B,256]
    g = (g - initial_feature_mean) / initial_feature_scale
    h = leaky(linear1824_256(concat(t, u, g)), .1)
    return y0 + r0/sqrt(3) * tanh(linear256_3(h))
```

Normalize each feature channel with **fixed initial** training-calibration mean/std, floor1e−3, to avoid comparing a tiny initialized grid signal with unit-amplitude Fourier features. Grid entries start Uniform(−1,1); the normalization constants freeze before training and are not updated as the grid learns. Hidden weights use the declared leaky-Kaiming policy; the final readout uses Xavier normal gain.01 and zero bias. Initial-state hashes are recorded. This has no guarantee of escaping the probability-clamp dead zone; the same actual-module qualification and training-only cap/clamp checks required in round one apply.

Use independent declared streams: Q seed20261030, Fourier seed20261031, grid seed20261032, shared G/B_FF head seed20261033, D_FF head seed20261034, and pair events seed20261035. Freeze the generator/orthonormalization implementation and complete resulting arrays, not just these seeds. A numerical change to those producers gets a new execution identity before dependent outcomes.

Everything after release—preprocessing, parent, Q, statistics, table values, head and view IDs—is immutable. There is no reference-set input to placement and no source-support search. Canonical numerical batch/singleton/reorder/reload tests remain necessary; the scalar CPU sketch is not production parity evidence.

## The strong information-matched controls

Define128 fixed2D Gaussian frequency vectors: for each plane, two vectors at each standard deviation in{1,4,16,64}, seeded before outcomes. Their sine/cosine pairs give256 features `b(u)`. Both Fourier arms receive **the same entire t and u**, plus b(u); per-channel fixed initial calibration normalization uses the same procedure as G. Frequencies are frozen and charged as state. No frequency sweep is selected from development quality.

| Arm | Trainable field/head | New trainable parameters | Purpose |
|---|---|---:|---|
| **G: projected learned planes** |1,392,640 table values +1824→256→3 head |1,860,611 | Candidate local parameter allocation |
| **B_FF: small Fourier head** |1824→256→3 |467,971 | Same head shape/input access and similar active dense work; tests whether a fixed finer basis is enough |
| **D_FF: large Fourier MLP** |1824→728→728→3 |1,861,499 | Resident-parameter-matched strong dense alternative,0.0477% more parameters |
| **P: native parent** |No new fit |0 | Incumbent utility baseline |

G and B_FF copy the exact same initial head weights, with each feature basis separately normalized by its predeclared training-only rule. D_FF gets the same initialization policy, not an impossible claim of identical weights across shapes. All trainable blocks use the same optimizer, source events, output cap/kernel and successful-update schedule. No auxiliary latent loss or code warm start is used: Q and H are fixed, and x reaches the head directly.

G–B_FF changes learned local parameters **and** resident capacity; it cannot isolate one of them alone. G–D_FF holds resident count nearly fixed while changing allocation, active arithmetic and depth. A win identifies a useful factorization/optimization package at the measured cost, not a universal superiority of interpolation. D_FF can learn from all high-dimensional input directions, so a G gain cannot be explained by withholding H or x from its comparator. A frozen-random-grid ablation, SIREN and a different spectral bandwidth are legitimate further questions, not silently funded mandatory arms.

## Mechanism, and why high-D data can defeat it

With a fixed head, a grid coefficient's derivative is its compactly supported bilinear weight. This permits a parameter change to affect a small part of a projection while preserving the rest of that plane. A dense weight generally influences all inputs. The derived table tangent kernel is a sum of projected overlap kernels, which can provide localized corrections without making every resident coefficient active for every point. [Math§2](round2-math.md) states the precise scope; shared head updates and AdamW are not local in this sense.

For a smooth2D feature h, bilinear error is bounded by grid-spacing squared times its second derivatives. This is useful only if an adequate display residual can be represented through these projected features with manageable curvature and adequate observed support. It is not an approximation theorem for arbitrary768D source geometry. The display Jacobian still has rank≤3.

There are concrete failure cases. Distant full inputs can share one plane cell and therefore share table gradients. A vertex never touched by training endpoints can change an unseen prediction without changing any training output. High-frequency functions can agree at every observed sample and disagree between them. Fine tables can therefore overfit or extrapolate arbitrarily in rare regions, even with a good fitted loss. The full-input bypass prevents a forced address collision of the entire model, but it may leave the dense head doing all useful work.

Do not call an empty projected cell an empty source region: marginal occupancy can hide distinct source clusters projected together. Conversely, many visits from repetitions of one row do not mean many independently supervised examples. Calibration statistics and Q are frozen partly to make these exposure questions measurable; moving learned coordinates would change the table's effective training population.

Training diagnostics therefore include, per plane and resolution: distribution of distinct positive anchors/all training rows touching each vertex; zero,1–9,10–99,100+ row counts; repeated event counts; total and per-cell source-region mixtures on the existing training labels; and sampled source-neighbor versus source-distant projected-cell sharing. These are training-only probes, not a new corpus-neighbor graph. Exact distinct-row visitation is cheap here because addresses never change: a first-seen row bitset triggers its vertex-count increments once. Separate positive/all-row bitsets and348,160 integer vertex counters are charged; no per-vertex million-row bitsets are needed.

Also record field-gradient norms, cap use, q-clamp fractions, endpoint collisions for distinct inputs, lookup-boundary cohorts and address-tail saturation. Grid-level feature ablation at inference can be reported as a perturbation diagnostic, not a causal retrained control or a semantic-scale result. No TV/smoothness/density/seam loss is added to rescue the architecture without a separately matched intervention.

## Resident capacity, active work and serving state

The [arithmetic checks](round2-checks.json) give:

| Quantity | G planes | B_FF small | D_FF large |
|---|---:|---:|---:|
| New trainable parameters |1,860,611 |467,971 |1,861,499 |
| Active grid scalar reads/point |1,024 |0 |0 |
| Fresh-input dense MAC, including parent and Q |4,058,880 |4,059,136 |5,451,464 |
| Extra non-dense work |Bilinear interpolation,4KiB raw table reads |256 trigonometric values |256 trigonometric values |
| FP32 new parameter+gradient+two-moment bytes |29,769,776 |7,487,536 |29,783,984 |

One MAC is two dense FLOPs; table address arithmetic, normalization, activations, transfers, pair loss and source preparation are excluded from that column. G has21,627,928 bytes of FP32 parent+trainable weights, plus the fixed Q(196,608 bytes), calibration statistics and registry. D_FF has almost the same learned weight storage. G uses approximately25.5% fewer dense MACs than D_FF including their common parent and projection. This is an arithmetic comparison, not a latency forecast. Caching and irregular reads can change the result.

There are1,392,640 resident grid values, but at most1,024 directly participate in a single point's interpolation. A large batch may touch most of the table. **Conventional dense AdamW is used for every arm, including the grids**; zero-gradient values can still move through moments/weight decay, and full optimizer state is touched. We do not import Instant-NGP's skipped-zero-gradient heuristic or claim per-point sparsity makes optimizer cost vanish. A different sparse optimizer would be a separate intervention.

The default computes P/H on the fly. No free H cache is assumed. A complete reference array for one3D endpoint costs12N bytes before indexes. G cannot decode arbitrary new outputs from a32D address cache alone: the head also requires t's1536 values. Caching all t is6,144N bytes—6.144GB per million records—before u, IDs or indexes. This is a real disadvantage relative to round one's32D-code-only decoder. For a single fixed endpoint, store its3D coordinates/index and recompute new records; no large hidden-feature cache is required.

Measure cold/warm placement for batch1/32/256 and the canonical evaluation batch; include PCA/source preparation, P/H, Q/statistics, lookup or Fourier encoding, head, output transfer and candidate loading if claimed. Reference projection/index construction and view loading are separate workloads. Activation/corner-index buffers and the1M input/event source can dominate the small optimizer-memory figures. No latency or memory-budget admission is inferred from these arithmetic counts.

## Interface and navigation

The minimum release implements `root(x,release)=P(x)` and `place(x,'field',release)=F(x)`, with every eligible record in both global views. `memberships` returns these two global IDs; the default is parent and an explicit detail-view selection enters field. `select_region(rectangle,view_id,release)` selects records using that view's frozen coordinate index, not source-neighbor truth or a hidden per-rectangle fit. `switch(record,parent,field)` returns its canonical destination coordinate and marks the complete common membership; it promises no single camera transform or continuous trajectory. Arbitrary query batches cannot alter canonical placement.

A bounded later window audit may restrict this same F to a frozen parent-overview tree and compare unchanged-coordinate parent filtering. That would be **one global field viewed through fixed memberships**, not newly learned local chart coordinates. The deterministic coordinate-only tree/selection policy must satisfy the navigation contract, and full-source C,1−C,R,C−R and actual payload remain visible. No atlas utility claim is part of this first field screen. The full-input and cache cost makes arbitrary state-conditioned redecoding a separate deployment decision.

## The2.5-hour discriminator

This is an alternative use of P4's existing screen allocation inside the **48 GPU-stage-hour aggregate**, not an additional entitlement. Mandatory roster: G, B_FF, D_FF, plus retained P. One native3D MONET cell first, existing A1M source support/graph, inherited A4M parent. The union of parent support, head supervision and calibration remains at least4M basemap-training rows; encoder/PCA exposure remains disclosed.

Use **80,000 successful updates per head**, with a40K observation and final80K checkpoint. Each update contains16,384 events:1,638 positives and14,746 negatives. Total per arm is131,040,000 positive and1,179,680,000 negative events. Positives cycle a seeded permutation of all positive-degree A1M anchors and choose an eligible existing graph neighbor uniformly; binary labels, no edge-weight resampling. Target1M distinct positive anchors where degree permits; require≥999,000 and disclose exact zero-degree exceptions. Negatives cycle these anchors and sample a uniform support destination excluding the identical canonical ID; count graph-positive false negatives. Counter-based event generation, including rejection and failed-attempt handling, is identical across arms and hashed before fits. Repeated multiplicities remain; deduplicate only endpoint forwards.

The objective is one plain mean BCE over events from the **displayed F coordinates**, with standard `umap` a=1.9328,b=.7905, length1 and q clamp[1e−7,1−1e−7]. Use the qualified exact-zero radial branch; no kernel annealing, pair scaling, rank mining, negative-loss cap, distance-band weighting or auxiliary/coordinate loss. This differs from the parent's complete training recipe; P comparison alone does not isolate architecture. FP32 forwards/kernel/BCE, LeakyReLU.1, AdamW lr.001, betas(.9,.999), eps1e−8, weight decay.01 on all new parameters, no gradient clipping. Cosine LR uses the same650,874-update horizon, so this is explicitly a short active prefix, not presumed convergence. Fresh optimizers and no warm producer; calibration/Q generation and initial feature-normalization work are charged.

Cost ceiling: .15h qualification/calibration; .50h G fit; .50h B_FF fit; .75h D_FF fit; .35h projections/scoring qualification; .25h failure/closeout =**2.50h**. A cost-only pilot must forecast the complete three-fit comparison and its evaluation before admission. Remove optional clean1M/window probes first; if the mandatory roster still fails, defer or register a common shorter resource-limited horizon before outcomes. Do not drop D_FF or its input information to fit the budget. CPU scoring is separately capped initially at12 core hours; disk/host/VRAM and free-space floors also require admission.

Score the same4,096 exposed development queries against clean65,536 and262,144 references, clean1M only if qualified. Exclude all inherited/new training and calibration families. Keep fitted and unseen panels separate, exact truth/ID/metric hashes, complete source/map ties, B15/B250/B2000 and full-population.01%/.1%/1% budgets. Include zero fractions, inverse-budget unreachable tails, source-distance excess, natural/equal-region and support-distance cohorts, native movement and collision groups. Fixed small-panel broad metrics and conditional query-family intervals retain their original scope. No protected confirmation or full-density claim.

Primary contrast is **G–D_FF**, with G–B_FF and all versus P published regardless of sign. Define the relation-error endpoint on each scored clean tier as follows: for each fixed development query, positive pairs use its complete source-top15 set with fractional cutoff-tie weights summing to15; negatives are135 fixed uniformly sampled references without replacement, excluding that complete positive set and the same canonical ID. The per-query loss is `.1*sum_positive(weight/15 * BCE(1,q)) + .9*mean_negative(BCE(0,q))`, with the same declared display kernel/clamp. Hash the negative stream before fits and average over the fixed query population. A10% relative reduction refers to this loss versus D_FF; it is distinct from training BCE and latent retrieval.

A quality route uses the existing useful B15+.005 and relation-error−10% planning margins, broader recovery harm flag−.005, zero-fraction harm+.01 and p95 source-distance-excess harm+10%. An efficiency route requires a prospectively declared noninferiority interval to exclude B15 harm worse than−.005, retained broader/tail limits, and at least20% measured complete-placement latency reduction at a declared batch/workload—not merely fewer MACs. Freeze the complete contrast family/interval rules before outcomes; no composite score or promotion claim.

Interpret a G gain over only B_FF as compatible with extra resident capacity. G≈D_FF with lower measured cost can be a useful allocation result. Better fitted loss with worse unseen rare-cell recovery is support/overfitting evidence. An active curve, widespread clamp/cap limitation, insufficient endpoint coverage or a missing dense control makes a negative inconclusive at that scope. None rejects neural fields as a family.

## One conditional follow-up and the choice versus round one

If G yields a useful cost/quality result, the selected **3–5-hour follow-up** compares **fixed Q versus learned lookup Q**, with the same full-input bypass, table bank, source events and head. Initialize both from a common selected G checkpoint. Keep the readout's direct u input fixed at the original Q0 address in both arms; only table lookup uses Q_theta in the learned arm. This prevents a changing direct feature basis from being the uncontrolled intervention. Add32×1536 trainable address weights as Delta_Q, initially zero, and set Q_theta to row-normalized(Q0+Delta_Q); apply the identical row-normalization convention to fixed Q0 and qualify equal initial forwards. Reject a row norm below1e−8. Freeze calibration statistics and do not assert row independence or orthogonality. The learned arm adds49,152 parameters and a second49,152-MAC projection per point because Q0 still feeds the head; charge both.

Give both arms the same continuation horizon/support and reset optimizer states identically before that continuation. Address drift, cell turnover and row/plane redundancy become required diagnostics; per-vertex distinct-row counts need time-windowed accounting because addresses move. This tests whether fixed lookup projections were limiting. It does not test auxiliary geometry, learned routing or continuous zoom. The follow-up competes with all other tracks and is not added to the2.5h screen automatically.

**Recommendation:** retain round one's repaired J/C/R_HX as P4's first choice if only one screen is funded: it resolves the more direct display-gradient question with smaller serving state. Keep this second-round G/B_FF/D_FF screen as the materially different alternative if the portfolio wants a local-capacity hypothesis, or as a replacement for optional FiLM scale work after a useful residual is established. Do not spend both envelopes automatically. The reason to retain the plane idea is sparse per-point use of many local coefficients; the reason not to lead with it is the unproven alignment of those projected neighborhoods with source structure and its full-input redecoding cost.

No GPU, training, corpus/checkpoint access, graph rebuild, protected outcomes, queue changes or child agents were used in this research. The tiny standard-library checks passed under the prescribed single-thread, low-priority and memory limits; they establish only the stated algebra and accounting.
