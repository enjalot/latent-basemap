# P3 round two: a finite learned landmark placement field

**Proposed on2026-10-30; no corpus fit or GPU work performed.** Replace the first round's convex moment/proximal field with six explicit majorization steps against a frozen multiscale landmark field. The question is whether a geometric computation that repeatedly reads source ranges improves final native3D retrieval over a strong static decoder given exactly the same information. The majorizer supplies bounded states and per-level energy descent; it supplies neither contraction nor source-neighbor fidelity.

The first discriminator is **two arms × two embedding spaces**, with two registered update checkpoints per fit. It competes for the existing P3 **2.25-hour initial GPU-stage ceiling**, with at most5.75 conditional hours, inside the portfolio's48 hours. It does not add four fits to the first round's six. My current preference is this second-round screen because its information-matched static control asks a sharper placement question and uses fewer fits. The first round remains the safer contractive alternative if the field fails qualification or measured cost admission.

[Mathematics and failures](round2-math.md), [primary-source reading record](round2-sources.md), [synthetic check](round2-check.py), [saved result](round2-check-results.json). All first-round artifacts remain historical and unchanged.

## Motivation and scope

The public [04:06 context update](../../evidence/context-update-0406.md), based on the03:42:53 report, makes native3D an essential baseline: the full-work neural clean1M B15 gains are +2.075 pp OpenAlex and +3.237 pp MONET. On the separate OpenAlex clean6,275,644 density panel, B250 rises9.010%→15.514%, while zero-B15 remains81.445%. Local native3D insertion gains +1.948/+3.024 pp B15 in OpenAlex/MONET at clean262,144; the corresponding global native dimension gains are +2.088/+4.110. These contrasts have different starting geometries and do not show that local maps beat global maps. Native insertion, neural projection and density panels also have different scopes. Refresh these baselines after the active campaign closes before admitting future work.

The hypothesis addresses an approximation failure: a single head may not turn useful source information into a good displayed neighborhood, while a state-dependent radial field can condition that placement repeatedly. The shared hidden loss gives the field a32D space in which to maintain coarse relationships before exporting its last3 coordinates. This is a testable inductive bias, not a claim that the source geometry admits a distortion-free35D or3D map. Direct source-pair supervision avoids coordinate-teacher averaging, but its sampled BCE remains a surrogate. Source ranges to128 landmarks cannot reveal every source distinction, and fixed coordinates cannot adapt when new competitors arrive.

Classical stress majorization motivates the update, but its original setting optimizes a whole configuration; here only one point moves against fixed learned centers. [de Leeuw and Mair2009](https://www.jstatsoft.org/article/view/v031i03) supplies the majorization framework, while [de Leeuw2024](https://arxiv.org/html/2407.12945v1) makes the local convergence assumptions and gauge issues explicit. [Bengio et al.2003](https://papers.nips.cc/paper/2461-out-of-sample-extensions-for-lle-isomap-mds-eigenmaps-and-spectral-clustering.pdf) is the reason to take static out-of-sample extension seriously. [openTSNE2024](https://file.biolab.si/papers/2024-Policar-JSS.pdf) provides a relevant fixed-reference insertion precedent, but its source-reference affinities and iterative optimization do not establish a bounded128-prototype, six-step network.

## A complete persistent F interface

`project(canonical_embedding_768, release) -> coordinate_3`.

The release contains source/PCA identity, canonical normalization/arithmetic, trunk weights,128 source prototypes,128 learned35D locations, three temperatures, β, six step sizes, the fixed16/64/128 schedule and a coordinate frame. Every request starts at its own trunk output and executes six steps. The exact online state is that fixed release plus one input vector and temporary per-row arrays. The128-prototype scan is a counted fixed source memory of393,216 FP32 bytes; it is not free information, an ANN lookup, a source-corpus neighbor search or a fit to the incoming batch. Source prototype IDs are audit metadata, not a runtime support index. Insertion changes no release tensor and no old coordinate.

The only eligible view is `global`. `root` and `place(x,global)` return the same endpoint, `memberships` returns `[global]`, and `select_region(rectangle,release)` returns unsupported for detail-view selection. The internal three levels are computational stages, **not viewer zoom levels or registered charts**. No automatic camera transform, region-selected window or A-map is claimed. The first-round [conditional atlas card](round1-atlas-card.md) remains a separate alternative requiring its own admission; this screen does not fund it. This follows the [navigation contract](../../navigation-contract.md).

## Frozen source construction and common information

Reuse only the bound `train_A_1000000` support in each space, the existing fuzzy graph, existing development queries and clean1M truth. [round1-bindings.json](round1-bindings.json) gives the exact small-metadata paths and hashes; actual numerical byte verification/restoration and implementation hashes are future admission requirements. No new source graph, encoder, development-derived partition or protected role is introduced.

For each space, take the first16,384 support rows in frozen role order as a candidate pool. Choose128 prototype **IDs** by deterministic farthest-first traversal: first smallest stable ID in that pool; thereafter maximize distance to the selected set, breaking equal distances by stable ID and excluding previously selected IDs. Distances use the clipped cosine expression below in FP64 on canonical stored vectors. Export the selected FP32 vectors, ordered IDs and selection log. The first16 and64 form nested subsets; duplicate source vectors can remain if the candidate pool requires them, and their incidence is reported. This costs roughly128×16,384×768 source-distance arithmetic plus reads, not a new graph. It has no complete-corpus coverage guarantee.

Let `d_j²=2-2 clip(<x,u_j>,-1,1)`. Before fitting, freeze each τ_l using the first1,024 rows of the same support order. With `ω_j^l=.95 softmax(-d_j²/τ_l)+.05/m_l`, solve `mean_x H(ω^l(x))=log P_l` for `P=(8,16,8)`, `m=(16,64,128)`. Use40 bisection steps on log2τ in[−16,8], selecting the final bracket midpoint, then save FP32τ. If the target is outside the endpoint entropy range or a value is nonfinite, fail setup and preregister a repair before candidate outcomes; do not tune on dev retrieval. This defines nested landmark scales with a finer final affinity target, not a theorem about spatial resolution. Exported τ bytes define serving. All arms receive every δ and all three ω vectors.

Both arms use the inherited small residual body:768→1024→768, two768 residual linear blocks, then768→1024→35. Preserve the inherited internal residual/activation layout and replace the final up ReLU with SiLU in both; no BatchNorm or dropout. Pin the body implementation hash before qualification. With output v, set `c=8v/sqrt(64+||v||²)` and split35D state `[ζ32;y3]`. ζ represents the dimension-normalized hidden coordinates, so its pair radius is `||ζ_i-ζ_j||²`. Shared tensor initializations are byte-identical using fit seed42 and named RNG streams. All common preprocessing, initial tensors and source state receive hashes.

Use `δ_j=sqrt(β²d_j²+.05²)`, `β=.5+1.5sigmoid(b)` initialized1. β is trainable in both arms. The common feature vector is `z=[c35;δ128;ω16;ω64;ω128]`, dimension371. Both arms have the full raw x only through the same trunk, and the same direct source-range path through z. The field has learned center parameters; the static head has its own learned weights. Neither reads another record at serving time.

## Exactly two initial arms

**L: learned landmark field.** Locations are `L_j=3.9a_j/sqrt(3.9²+||a_j||²)`. Initialize their effective values from the common initial c(u_j), radially clipping to norm3.5, then invert this parameterization: `a_j=3.9 L_j/sqrt(3.9²-||L_j||²)`. Charge the128 trunk evaluations. Location j is paired with u_j, but no equality `L_j=F(u_j)` is imposed during training. Report that discrepancy; do not call this exact landmark interpolation.

At level l define

`E_l(s|x)=.5||s-c||²+.5Σ_(j≤m_l)ω_j^l(sqrt(||s-L_j||²+.05²)-δ_j)²`.

Starting s=c, take two steps per level16→64→128:

`T_l(s)=.5[c+Σ_j ω_j^l(L_j+δ_j(s-L_j)/sqrt(||s-L_j||²+.05²))]`,

`s←(1-η_t)s+η_tT_l(s)`, `η_t=.5+.5sigmoid(κ_t)`, κ_t initially0.

Export the last3 coordinates of s_6. All6 steps are differentiated. E is the architecture's field, not an additional training loss. There are4,487 extra trainables including β and η; total3,583,658.

**S: stronger static decoder.** `s=Π_ball8(c+B2 SiLU(B1 z+b1)+b2)`, B1:64×371, B2:35×64. Initialize B1 Xavier, biases0 and B2=0, so S initially returns c. Use the same β and final display/hidden losses. Total3,605,255 trainables:0.60265% more than L. The field and static head do not start as identical functions; this optimization difference remains explicit. A weaker11-unit approximately head-parameter-matched decoder is deliberately omitted. The strong64-unit head is the relevant inexpensive alternative.

The contrast identifies the **complete learned field package versus this static architecture**, conditional on the shared pair recipe. It does not isolate time sharing, hidden-state evolution, the multiscale schedule or superiority over every static network. A positive result could reflect a better optimization bias. A static win is useful evidence against paying for this solver at the registered scale.

## Loss and replay: bind the target, not just the pair counts

Use the first-round revised scalar definitions verbatim, with ζ replacing `sqrt(3/32)h`. For squared display or ζ radius r²,

`Q(r²)=(1-1e-6)/(1+r²)`;

`ell(p,r²)=log1p(r²)-p log(1-1e-6)-(1-p)log(r²+1e-6)`.

Each successful update samples P=1,638 existing directed fuzzy-edge rows uniformly with replacement. Their soft targets p are the saved fuzzy weights; no extra weight multiplier is applied. N=14,746 negatives use positive event `k mod P`, choose either endpoint by a fair bit, and choose a uniformly random nonself support partner. Graph neighbors and same-family identities are not newly rejected. Keep event multiplicity after unique endpoint projection/gather. For each coordinate type, `L_z=mean_pos ell + .5^.75 mean_neg ell`; total `L=L_y+.1L_ζ`. No landmark-energy penalty, landmark-consistency penalty, rank-window refresh or hidden inherited importance factor is added.

Replay is Philox4x32-10, key `(271030,dataset_id)` with OpenAlex0/MONET1, counter `(successful_update,event_index,stream_id,rejection_index)`, streams0/1/2 for edge row/anchor bit/negative row. Bounded integers use the first32-bit word and rejection above `2^32-(2^32 mod n)`; nonself partners use the inherited fixture's skip-self index conversion. AMP skips replay the same successful-update counter. Hash complete ordered IDs, targets and event multiplicities. The [first-round scalar fixture](round1-revision-fixture.py) is normative for sampler vectors; changed kernels require agreement tests, not a new stochastic policy.

AdamW lr.001, betas(.9,.999), eps1e−8, decay.01; cosine multiplier `.5*(1+cos(pi*u/650874))`, u starting0. Train one fit per arm/space to163,840 successful updates, retaining81,920. These are partial-horizon fits, not convergence claims. The final exposure is268,369,920 positive and2,415,984,640 negative repeated pair events per fit. Byte-identical event streams bind L and S. Report actual attempts/skips and all actual work.

## Heldout utility, branch diagnostics and falsification

Use4,096 existing dev queries, full clean1M references, existing exact source-top15 truth and the bound complete-family exclusions. For source truth weight w normalized to sum1, exact FP64 squared map distance on canonical FP32 coordinates gives g strictly closer candidates and t ties. Inclusion is `P_B=clip((min(B,Neligible)-g)/t,0,1)`. `C=Σ_eligible w`, `R(B)=Σ_eligible wP_B`; `1-R=(1-C)+(C-R)`. Both arms are global F and have C=1. Save the full tie intervals; do not use hidden-space retrieval as the map score. Budgets are15,250,2000 and `ceil(.0001N),ceil(.001N),ceil(.01N)`. Save inverse10/25/50/75/90% full-source-mass budgets, unreachable fractions, zero-B15, collisions, recall quantiles and existing region/density/support-distance/language cohorts. These are the [comparison contract](../../comparison-contract.md), with exact definitions in [round1-revised sections3–4](round1-revised.md).

The separate pair diagnostic uses all source-top15 IDs with fractional weights and label1, plus15 with-replacement uniform far draws per query from the complement of positive-mass source truth and self, label0. Stream3/counter `(evaluation_pack_position,far_event_index,3,rejection_index)` fixes those IDs before outcomes; serialize/hash them. `D_q=.5Σ_near w ell(1,r²)+.5/15 Σ_far ell(0,r²)`; D is the query mean, not a family mean or fuzzy development-graph target. Near/far halves and raw fixed-scale results are reported separately. A10% D reduction is a surrogate finding only; changing spread can improve it without improving ranks.

There are four registered B15 contrasts: L−S × two spaces × two checkpoints. Use2,000 paired complete-family bootstrap resamples, seed271028; report descriptive95% and Bonferroni-adjusted98.75% marginal intervals for the four-contrast interpretation, conditional on these fits. Do not pool the spaces. A final adjusted lower bound above+.005 absolute B15, while respecting the registered harm flags, supports useful improvement. An upper bound below+.005 is a **scoped negative for that useful margin at this exposure**, even if a longer fit might later change it; an interval spanning the margin is inconclusive. An upper bound below0 supports harm at that scope. Incomplete fits, failed qualification or poor exposure invalidate the intended comparison. One seed supplies no seed/support-draw robustness claim.

Harm flags are more than.005 loss at a broader budget, more than.01 increase in zero-B15 or unreachable90%-mass fraction, and more than10% increases in p95 source-distance excess or reachable inverse90% budget. [The registration clarification](round1-registration-clarification.md) fixes severity as the query's fractional-map-top15 mean additive source-distance excess, with p95 the left empirical quantile, and handles zero controls without dividing by zero. Any positive candidate p95 against zero control is flagged and its relative change undefined. Save actual differences/intervals, not just flags. A high-quality static result at lower measured time favors S.

At the final checkpoint, use the first128 calibration queries in frozen evaluation-pack order, all existing clean1M references and their existing truth for these bounded diagnostics:

- L state ζ/y profiles at t=0,2,4,6, S final ζ/y, field energies before/after each own-level step, radius/range residuals, effective affinity entropy and source-prototype distances. Intermediate levels remain internal diagnostics.
- Per-step state Jacobian norm, mixed y←ζ block singular values/rank (threshold1e−6 times its largest singular value), and coordinate change. Report p50/p95/max and zero/degenerate cases. Exact small35×35 Jacobians are diagnostic work only.
- Frozen-L hidden clamp: reset ζ to c_ζ before and after each step while updating y, preserving the trained parameters. Compare final y ranks/D with ordinary L. This diagnoses reliance on hidden evolution; an off-manifold intervention is not a retrained necessity proof.
- Frozen-L fine-level continuation: after the usual six steps, repeat the last two η values at m=128 for58 more steps, giving64 total. Compare endpoint E,D and ranks; this output can never replace the release's six-step result or be selected per query. A zero residual does not stop the run.
- For the128 source prototypes, record `||s_6(u_j)-L_j||`; learned centers are not assumed to be network-consistent anchors.

All reference projections and exact rank passes for these diagnostics enter the forecast. Hidden32D scoring uses exact streamed distance counts, not an ANN shortcut. At each runtime calibration stage, check source-input directional gains on a fixed synthetic tangent set as an additional finite check; no source perturbation is presented as a new real record. If diagnostics are unaffordable, narrow the preregistered claim before outcomes rather than quietly omit them.

The strongest objection already has a constructive answer: with perfectly valid unit source vectors and all128 landmark ranges identical, six legal updates can reduce field energy while reversing a correct nearest-neighbor ordering. The [math note](round2-math.md) and CPU receipt give the values. Finite states stay bounded, yet the six-step warm-state derivative at a symmetric saddle exceeds17,000. This rules out a blanket stability/fidelity argument. The field must earn its cost through measured ranking.

## Actual implementation qualification and cost

Use ordinary finite BPTT through all six steps, all center occurrences, β, every c reinjection and the trunk. No implicit backward, detached reference occurrence, adaptive stopping, learned runtime iteration count or warm cache. Scalar sigmoid and smooth radial parameterizations implement constraints; no unverified spectral normalization is needed. Field/source-feature arithmetic and pair losses are FP32 with TF32 disabled; the trunk may use the inherited common AMP path. Export the effective locations and step values; preserve raw training tensors separately when restarting. Canonical serving uses fixed per-row reduction order and a pinned arithmetic implementation independent of arrival batch shape.

Before any result is interpreted, require small finite-difference/JVP checks for all parameter paths; the source clipping/bounded-norm special cases; energy majorization on scalar witnesses; synthetic branch reversal; scalar/vectorized sampler identity; repeated-event gather loss/gradient identity; complete export/reload; and **byte-identical** singleton, mixed, reordered, repeated-row and reloaded canonical output. If ordinary GEMM is batch-shape dependent, qualify a fixed row/tile implementation and charge its cost. Do not replace exact persistence with an unreported tolerance. Check the code has no batch-wide residual stop. Runtime qualification, source/PCA hashes, zero/duplicate source inputs and finite overflow handling are mandatory future work; the current tiny check establishes none of those production properties.

| Quantity | Field L | Static S |
|---|---:|---:|
| Trainables |3,583,658|3,605,255|
| Shared frozen FP32 values |98,307|98,307|
| Dense trunk + source dot FLOPs/point |7,346,176|7,346,176|
| Extra field scalar-vector / static dense estimate |101,504|51,968|
| Sequential field evaluations |6, totaling416 centers|0|
| FP32 weights + source memory |14,727,860 bytes|14,814,248 bytes|

These estimates omit common/nonlinear operations, solver square roots/divisions, event assembly, backward and transfers. The source map scans every128-vector memory; all field locations are active over the six steps, and there is no per-point sparse-parameter saving. Naively saved displacement tensors at B=16,384 consume954,204,160 bytes before other activations. Activation checkpointing/tiled reductions can lower this with measured recomputation. Do not claim DEQ-style constant training memory.

| Initial stage | GPU-stage planning allowance |
|---|---:|
| Actual-path cost/identity qualification, both heads |.15h|
| Source prototype/temperature preparation and input restoration/materialization |.20h|
| Four163,840-update fits including the81,920 export |1.40h forecast|
| Clean1M projections, complete bounded diagnostics and scoring handoff |.30h forecast|
| Failure reserve |.20h|
| **Initial ceiling** |**2.25h**|

Propose12 CPU-core hours for exact scoring/instrumentation, .75GiB retained and2GiB scratch, independently admitted. Eight weights-only exports are about118MB including per-export memory; two shared directed-edge uint32 count arrays about198MB, with120MB for compact per-query/diagnostic output and40MB endpoint/config metadata before compression. Reserve room for measured overhead; one optimizer restart and temporary projections use scratch. Inherited embeddings/graphs are existing bytes or separately measured materialization, never hidden new permanent copies. Exact negative-pair distinctness by external sort exceeds this scratch allowance and is not promised; if no separately admitted exact method fits, report it as unmeasured.

Actual-path admission must forecast the **entire four-fit plus eight primary profiles plus calibration-diagnostic roster**, at least1.25× measured steady-state work plus observed fixed costs. Historical small-model timings are only a starting estimate. The sequential solver, checkpoint recomputation, diagnostics and canonical row arithmetic can dominate the tiny nominal parameter increase. Log peak RAM/VRAM, CPU/GPU active and wall time, serving latency, transfer/restoration and failures. If the complete roster cannot fit, revise it before outcomes or leave it unadmitted; do not silently shorten fits. Equal-update quality and measured timing are separate from an equal-wall-time frontier, which requires separately registered common-time exports.

Exposure logs retain repeated positive/negative counts, unique directed graph rows, unique unordered positive pairs, ever-seen graph-weight mass, repeated weighted exposure, endpoint/family/cohort counts and counts by source-prototype responsibility. For landmark j, report `Σ_present ω_j(x)` and `Σ_present 1[j=argmax ω(x)]` by level using the actual unique forward endpoints and, separately, event multiplicity. Every j receives the floor, but diffuse tiny responsibility is not meaningful local training. Softmax ties use fractional argmax attribution for the exposure report. At least95% positive-incident endpoints and95% graph weight mass must be exposed, with frozen cohorts of≥30 query families visible. These thresholds do not certify population coverage. Source candidate scans, temperature calibration and landmark initialization use only the existing1M training union; report their additional example visits and inherited PCA/encoder exposure separately.

## One conditional follow-up and the portfolio choice

If L wins the useful B15 contrast with qualified costs and no decisive branch/coverage harm, the **one conditional scientific follow-up** is a separately trained fine-only field: six steps all using the128-prototype final-level weights, same locations/β/η counts, common initialization, sampler, losses and exposure. Fit it in both spaces and compare with the already registered multiscale L endpoints. It consumes, rather than expands, the≤5.75 conditional-hour envelope. Its question is whether the nested schedule is useful; equal nominal six steps are not equal arithmetic because the fine-only arm evaluates768 centers per point versus416. Record both. It must be admitted with its complete scoring and a fresh contrast registration before outcomes; reusing existing endpoints makes those controls conditional, not an independently replicated effect.

Do not also add a4M extension, atlas, extra seed, equilibrium model, y-only retraining or time-untied grid inside this follow-up. If the claim instead shifts specifically to hidden evolution, replace the fine-only follow-up with an information-matched y-only trained control and preregister that narrower question; the current evidence supports no such claim yet. If S matches or wins, retain S as the cost-effective endpoint and stop P3 expansion. If the interval is wide or exposure incomplete, record that specific uncertainty; no automatic conditional spend follows.

The ambitious future architecture is a larger learned landmark field with one geometrically registered hierarchy, additional hidden capacity and calibrated source scales, still finite and pointwise. That is only an unallocated direction: neither increasing landmarks nor adding charts has a current quality/cost justification. The concrete funded choice remains the four-fit L-versus-S screen. It tests a materially different field from the first round's convex moment map while retaining the strongest lesson from that round: optimizing an internal energy is not evidence that the displayed neighbors are better.
