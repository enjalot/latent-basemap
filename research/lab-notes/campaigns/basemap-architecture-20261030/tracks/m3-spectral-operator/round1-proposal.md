# M3 — Amortized spectral fields for persistent maps and named windows

**Round 1, frozen for independent review.** Researcher: M3 spectral-operator track. Date: 2026-10-30. Status: proposed, not admitted; no GPU work performed. This file is the original submission and must be preserved when revising. Mathematical details and falsifying constructions are in [math.md](math.md); primary-source reading is in [sources.md](sources.md); the small synthetic check is [cpu_sketch.py](cpu_sketch.py) with [results](cpu_results.json).

## The claim worth testing

A pointwise network may learn a useful persistent 3D map more efficiently if its hidden representation is supervised by **globally compatible heat and wavelet fields of the training source graph**, rather than only short-range pair events. These fields are responses to source-geometric functions, not arbitrary record IDs or separately aligned local coordinates. They are invariant to eigenvector sign and repeated-eigenspace choices, have an explicit independent-query extension, and can provide a coarse coordinate space for frozen chart routing.

The moonshot is not “diffusion is semantic” or “128D internally defeats 3D crowding.” It is that useful coarse placement can be learned as a stable family of global functions, leaving a source-trained 3D decoder and named local decoders to resolve the remaining geometry. The strongest competing explanation is ordinary source-feature auxiliary supervision or extra decoder capacity. Both receive matched controls.

A literal FNO/NORM over the arriving query set is unsuitable: its function aggregation would make an answer depend on other arrivals. Our serving model **compiles the training operator's fields into a pointwise network**. This is an amortized spectral-field model, not an assertion of function-space universal approximation or zero-shot transfer between encoder populations. The operator structure is a training prior whose benefit must survive comparison with a similarly sized ordinary MLP.

## Evidence inherited and what changes

Read-only sources include the complete architecture brief, repository AGENTS, goal correction and hierarchy amendment, current batch2 report/atlas/window/seam/insertion reports, newly available native3d-detail and overview-chart status, design-space round2 and depth review, evaluation framework and benchmark review, universality plan, current MLP and relevant kernel/training code, and October 30's topic log. No other researcher's draft was read.

| Current observation | Consequence for M3 |
|---|---|
| Round2 arbitrary-ID time1 targets chose same-hash neighbors 99.95–100%; removing the zero-move atom still gave poor source recovery. Free coordinates improved target KL while B15 remained 0.0023–0.0089. [Report](../../../basemap-design-space/round2/report.md) | No hashes in the input field. Audit target geometry, extension, fit and final map separately. A useful training surrogate is not a map result. Our extension retains a geometric zero-move term; it does not pretend that term disappeared. |
| Local coordinate students approached their constrained MSE floors while coordinate optima themselves retrieved poorly. [Report](../../../basemap-design-space/round2/report.md) | No averaging incompatible chart coordinate teachers. Fields derive from one frozen global operator. Charts remain explicitly named, with direct source supervision and measured transitions. This solves target gauge ambiguity, not necessarily output-frame compatibility. |
| 47.21M-parameter MONET head had a 307-record exact collision group after an all-zero final up.ReLU. [Review](../../../basemap-universality-capacity/checkin-review-2026-10-29.md) | A direct linear source bypass and a smooth decoder activation leave another route for input variation. All matched new controls have the same bypass/activation, so any improvement over the historical head is not assigned solely to spectral supervision. Collapse is still possible and must be counted. |
| Small A4M native 3D gains MONET clean1M B15 by 3.237 pp under full matched work; current clean69,722,800 B250 is 5.833%→9.681% for the small 2D→3D pair. OpenAlex neural 3D is not yet a completed result in the report read at 02:50 UTC. [Live report](../../../basemap-universality-capacity/batch2/report.md) | Start with 3D and retain the native 3D context. Do not relabel small-body dense results as the older medium-head 6.725% result, or claim a cross-space 3D finding. New field models still need a density ladder. |
| First-batch medium A4M MONET 2D B250 falls 62.819%→6.725% from clean1M to clean69.7M; original1M targets also lose recovery. [Goal record](../../../basemap-universality-capacity/goal-alignment-2026-10-29.md) | Improved coarse fields may not stop fine-neighbor competition. Current and fixed-original-target density tests are separate. |
| Fitted OpenAlex window t-SNE with d−1 kernel uses 32D far better than 2D; tested UMAP barely uses extra dimensions. [October 30 log](../../../../../logs/topics/basemap.md) | Target/objective choice can squander dimension. These transductive windows do not prove an unseen neural spectral field or a 3D decoder will work. |
| At 262,144 unseen references, overview routing has source15 coverage 61.55% OpenAlex / 73.89% MONET at 16 windows, versus source-tree 55.86% / 54.32%. [Seams](../../../basemap-universality-capacity/batch2/seam-report.md) | A spectral router must beat a strong learned-overview router at matched payload, not merely a weak source partition. Coverage and within-window distortion remain distinct. |
| Frozen 65,536-support lookup insertion costs roughly 106 ms OpenAlex / 171 ms MONET for a singleton median, excluding encoder/network/UI; support vectors alone are 192 MiB. [Cost](../../../basemap-universality-capacity/batch2/insertion-performance.md) | Pointwise distillation has a plausible serving benefit, but no speed claim is made until complete inference is measured. The operator teacher's source lookups are not free serving inputs. |

The atlas evidence is mixed rather than a family rejection. Current local-geometry B15 gains at 65,536 unseen references coexist with strong exclusion costs and a fitted/unseen gap. Native 3D detail has completed MONET 65,536-reference gains but its larger and OpenAlex quality cells remain pending in the files read. Overview-chart geometry is prepared, not registered or a new result.

## Minimal model: F, a compiled four-band field

**Input:** the existing canonical preprocessed embedding `x ∈ R^{768}`: OpenAlex DenseOn768 or MONET frozen DINO PCA768. Models are separate by encoder. Existing encoder exposure and MONET PCA-fit exposure are inherited and explicitly retained.

**Training information:** exactly the declared existing support graph and rows, initially A1M. `H∈R^{n×32}` contains 16 training-fit source principal components and 16 source-prototype radial functions. All probe fitting uses training rows only. For the graph transition `P`, form the 128-dimensional signature

`T = [E_8 H, (E_1−E_2)H, (E_2−E_4)H, (E_4−E_8)H]`, where `E_t=exp(t(P−I))`.

Use a degree-32 shared power-series evaluation of four heat fields; no eigensolver, new semantic graph, or per-eigenvector label is required. The graph is fixed. Target standardization is fitted on training support with a variance floor. Full graph exposure counts even if an early diagnostic reads fewer targets.

**Network:** retain the existing width1024/neck768/three-layer residual-bottleneck trunk, excluding its final output projection. Add a linear `1024→128` field head, a separate linear raw-source bypass `768→64`, and a decoder `192→128→3` with SiLU in its hidden layer. The trunk's existing ReLUs remain unchanged in the first matched test. The field loss is auxiliary to the same direct source-relation map loss used by the matched control.

```text
# Training-only preparation
P, graph_manifest = normalize_existing_training_graph(support)
probe_state = fit_geometric_probes(X_train)          # no query/reference exposure
T = heat_bank(P, probes(X_train), times=[1,2,4,8])  # common sparse recurrence
field_norm = fit_target_scales(T, variance_floor)

# Learned pointwise forward, independent for every row
h = trunk(x)                                     # B × 1024
s = field_head(h)                                # B × 128
v = source_skip(x)                               # B × 64
y = decoder(concat(s,v))                         # B × 3

# Matched positive/negative events + uniform auxiliary rows
loss = registered_source_loss(y_src, y_dst, targets)
loss += beta * mean_squared(s_uniform, standardized_T[uniform_ids])
```

All arms use the same uniform-row stream and forward work, including the no-auxiliary arm. A permuted training-row schedule ensures the auxiliary targets reach the entire support rather than 33K repeatedly visited records. Record unique families, unique row targets, positive/negative endpoints and pair counts separately.

**Inference API:** `place(x[B,768], frame="root") -> y[B,3]`. `encode(x)` can expose the hidden fields for diagnostics; it is not a replacement retrieval product. Freeze preprocessing, probe normalization, all weights and output frame. No source index, graph, support vectors, other corpus records, batch statistics, or optimization enters `place`. Disable dropout and batch-normalization updates. Algebraic independence is necessary; exact canonical-batch/reorder/singleton/reload parity still requires implementation qualification.

### What the high-dimensional space actually does

The 128 fields are fed into the 3D decoder and receive its source-objective gradient. They provide a globally shared coordinate vocabulary for training points and predict a vocabulary for unseen points. This differs from distilling many independently aligned local coordinates. The raw-source bypass can carry distinctions absent from the spectral dictionary; its necessity is also an objection, since it may explain the whole gain.

The final map is scored using its own 3D distances. Hidden-code quality, lower field error, spread-out coordinates or attractive clusters do not substitute for that score.

## Ambitious model: learned spectral mixing and frozen named charts

Use 64 source probes and eight spectral bands at heat times `{1/8,1/4,1/2,1,2,4,6,8}`. Retain the `t=8` low-pass field plus differences between successive times: 512 channels in total. A `1024→512` field head predicts those responses. Learn eight channel matrices `R_s∈R^{64×64}` and combine them as

`u(x)=Σ_s T_hat_s(x) R_s ∈ R^64`.

These are shared spectral-band multipliers; they do not assign unrelated parameters to individual eigenvectors. Learn a root decoder `128→256→3` from `[u,source_skip]`. The function bank and channel mixing are jointly optimized with the source objective and target loss; learned times or sharp spectral cutoffs are deliberately excluded from the first experiment.

For an A version, freeze 64 named chart centers in the first 32 channels of the predicted coarse `t=8` field on training support. Use deterministic nearest-center routing and a frozen overlap margin. Each chart has a 16-vector embedding. A shared local decoder `144→128→3` receives `[u,source_skip,e_c]`, and returns a bounded residual in a fixed chart frame:

`y_c(x) = A_c y_root(x) + b_c + rho_c * tanh(local_decoder(...))`.

`A_c,b_c,rho_c` are fixed using training support and the declared root frame; no query alignment is allowed. Direct source-pair supervision trains the local decoder, with unchanged full-reference truth for evaluation. Cross-chart agreement on shared training rows is an optional single preregistered intervention, not a guarantee. Strong agreement can destroy useful local variation; report both effects.

**API:** `route(x) -> (chart_id, boundary_margin)` and `place(x, chart_id) -> (root_coordinate, named_chart_coordinate)`. A point has the same coordinates in a named chart after reorder, insertion or reload. Selecting another chart intentionally selects another coordinate system. Root coordinates remain an F map. Atlas coordinates are A; they are not concatenated into one global metric space. Any continuous zoom interpolation would need intermediate-level quality and motion tests; the initial design promises discrete named charts only.

A route is fixed by the input and frozen codebook, never by source-truth-selected ancestors. Reference eligibility uses the same frozen owner/overlap rule. Time routing, chart inference, payload loading and placement separately; report their sum where measured.

This ambitious form is still a compiled spectral-field network. Calling it an unrestricted neural operator would overstate the scientific change. A variational learned-eigenspace alternative and its freezing obligations are derived in `math.md`, but are not a dependency or promised six-hour deliverable.

## Parameters, state and work

Counts include biases and assume 3D. The synthetic arithmetic script computes them without loading a trained head. One fused multiply-add is counted as two FLOPs; nonlinearities, memory traffic and preprocessing are additional.

| Item | Minimal F | Ambitious F + A bundle |
|---|---:|---:|
| Existing trunk without final projection | 3,543,296 parameters | 3,543,296 |
| Field head | 131,200 | 524,800 |
| Raw-source bypass | 49,216 | 49,216 |
| Spectral band mixers | 0 | 32,768 |
| Root decoder | 25,091 | 33,795 |
| Chart embedding + shared local decoder | 0 | 19,971 |
| **Total trainable** | **3,748,803** | **4,203,846** |
| FP32 weight payload | **14.30 MiB** | **16.04 MiB** |
| Dense arithmetic per query | about 7.49 MFLOPs | about 8.4 MFLOPs for root plus one chart |
| Additional frozen routing/frame state | none | about 11.3 KiB for 64×32 centers plus 64 frames/scales, excluding metadata |
| Teacher targets at 1M / 4M, FP32 | 0.477 / 1.907 GiB | 1.907 / 7.629 GiB |

Both bundles additionally include existing preprocessing. MONET's 1536×768 FP32 PCA matrix alone is 4.5 MiB. Probe construction needs approximately 0.1 MiB minimal / 0.2 MiB ambitious training state; probe state can be dropped from F serving if no probe-based warning is exposed. Output coordinates cost 12 MB per million points for one 3D frame, before IDs and map indexes. Atlas memberships, extra chart coordinates and viewer payload can dominate the small neural codebook; a 100M-point chart cache is not free.

For graph construction with up to `2nk` directed nonzeros after symmetrization, int32 destinations and FP32 weights cost up to `16nk` bytes plus row pointers: approximately 244 MB for `n=1M,k=15`, 976 MB for 4M. Existing canonical graph bytes may be inherited, but normalization and target-work copies still count. Fixed polynomial targets cost `O(K|E|m)` sparse arithmetic. At `K=32,m=32,|E|=30M`, the sparse products alone are about 61.4 GFLOPs, with memory traffic likely more consequential. No timing is inferred from FLOPs alone.

A Nyström or one-way-field lookup diagnostic needs support vectors and stored graph responses, plus search/index state. It has A dependencies even if its coordinates are frozen. An exact 1M×768 support scan is roughly 1.54 GFLOPs per query and 2.86 GiB of FP32 source vectors; an ANN path requires a separate accuracy/reload audit. Neither dependency exists in the proposed F forward pass.

## What can fail, and the decisive controls

1. **Wrong target geometry.** Heat may smooth away true neighbors, overemphasize density bottlenecks, or preserve an approximate-graph shortcut. Before a large student run, score native hidden fields on fitted and independently inserted points against direct source truth. Include all six budgets, effective rank, stationary-mode fraction, rare/bridge cohorts, and raw PCA/RBF controls. A target ordering result alone is not sufficient, as round2 already showed.
2. **Feature aliasing despite gauge stability.** On a cycle, structural heat diagonals are constant; if all probes respect a symmetry, every filtered field respects it. `math.md` gives the counterexample. Source-derived probes and a bypass are necessary safeguards, not proofs that the aliasing is absent in the corpus.
3. **Extension mismatch.** The analytic one-way extension fixes a specific off-by-one operator error and avoids small-eigenvalue division. It does not establish that the practical attachment row matches training symmetrization, or that a one-way frozen graph represents an unseen bridge population. Compare actual fresh query attachments with replay rows and report lost reciprocal-edge mass.
4. **Network cannot learn the useful fields.** Measure fitted and unseen field error, constant and raw-probe controls, code rank and rare-tail error. A 10% lower surrogate error without 3D benefit is a surrogate result. Failure at a short prefix does not reject larger networks or other eigenfunction parameterizations.
5. **Decoder discards the useful code.** Compare teacher fields through the same bounded decoder, predicted fields, and a detached-field diagnostic. A good 128D/512D code can fail in 3D. The hypercube toy illustrates only this logical point; it is not a 3D impossibility theorem.
6. **Router gains are filtering gains.** Compare all-reference root, root with frozen filtering, local chart under identical membership, and overlap/fallback. Show `1−R=(1−C)+(C−R)` with full-source denominators, same payload constraints, boundary cohorts and source-excluded tails. The strongest overview router is the baseline.
7. **Capacity or activation explains everything.** The no-auxiliary and raw-geometric-auxiliary arms use identical heads, source bypass, decoder, activations, update horizon and forward work. Compare spectral with the stronger matched control, and separately retain the unchanged native map. Improvement only over a degraded control is not incumbent utility.
8. **Source-population shift defeats the fixed operator.** Density reweighting, missing rare support and unseen bridges can change the relevant geometry. Report nearest-support and rare-region cohorts, current versus original targets as references grow, and inherited encoder/PCA exposure. No query-population graph update is permitted to rescue an F score.

The simplest explanation that would kill the spectral-specific claim is: source PCA/RBF auxiliary supervision gives the same 3D result at equal work, or removing the spectral code from the trained decoder leaves quality unchanged. A useful generic auxiliary head would remain a result, but M3 would not have justified its graph construction cost.

## Future experiment card: compete for six of the portfolio's 48 GPU-stage hours

These are forecasts, not reservations or measured runtimes. Admission must recalibrate stage costs on the actual runtime and bind exact support/graph/role hashes. This research session ran no training, source-neighbor rebuild, corpus projection or GPU command. The portfolio budget is **48 total**, not 48 per track.

### Initial screen: at most 2 GPU-stage hours, 32 CPU-core hours, 3 GiB retained / 6 GiB peak new scratch

**Question:** on A1M support in each core space, does gauge-stable spectral-field supervision improve a matched 3D map more than source-feature reconstruction alone?

Six fits: three arms × two spaces, with the same minimal architecture and 100,000 successful updates from matched initialization. Arms are (C0) no auxiliary target, (C1) 128 source-only geometric probe targets, and (S) the four-band 128 spectral targets. C1's probe bank is fitted only on the same support and its 128-dimensional output/forward cost is matched; it is the deliberately strong simple baseline. Exactly the same source sampler, kernel and positive/negative events are replayed where implementation permits; sampler adaptation that depends on evolving outputs is recorded rather than misrepresented as identical realized pairs.

Use a fixed uniform auxiliary stream of 128 rows per update, completing at least one full support pass by 7,813 updates. At 100,000 updates this permits 12.8M repeated auxiliary events and 100% distinct-row coverage; family counts and actual successful coverage are audited. If 1,638 positive pairs per successful update remain valid, each fit sees 163.8M repeated positive events. These are event counts, not new independent examples.

Planned GPU charge: six fit/projection stages at 0.25 h = 1.50 h; shared qualification/evaluation 0.30 h; failure/headroom 0.20 h. CPU target construction and source truth reuse are separately charged. If measured forecasts exceed the cap, reduce the common horizon prospectively for all arms or mark cells resource-limited; never silently truncate only a candidate. This is a mechanism screen, not the 2M benchmark promotion comparison.

Use existing family-disjoint 4,096 development queries and clean1M references with exact source truth and exact map ranks. Report fitted-query/fitted-reference, unseen-query/fitted-reference and unseen/unseen panels separately where roles permit. The graph and probe-fit rows are training exposure even when only a subset appears in an optimizer batch. Confirmation and predecessor reserves remain sealed.

**Mechanism readout:** paired spectral versus C1 map quality; code use via a fixed replacement-with-training-mean intervention; native field utility; fitted/unseen approximation error and effective rank. The default 10% mechanism-error margin is descriptive for field fitting, not a substitute for map utility. A field with no useful source ordering and no decoder benefit stops this exact dictionary; a coarse-only improvement can motivate the predeclared routing branch, not an unqualified fine-neighbor claim.

**Utility readout:** B15/B250/B2000 and 0.01%/0.1%/1% budgets; zero fractions; inverse budgets including unreachable targets; source-distance excess; source-region/support-distance tails; collisions; density occupancy; fixed-panel RNX/trustworthiness/continuity; full placement costs. Planning useful-effect margin is +0.5 pp B15 against the stronger matched control. Prospectively proposed harm limits are −1 pp at B250/B2000 and +1 pp zero-B15, with intervals retained. These are new exploration margins, not changed historical promotion gates. Report each source separately and keep every adverse metric.

### Deeper discriminating version: at most 4 additional GPU-stage hours

Only after a valid screen shows source signal worth testing, spend a fresh matched four-fit block on the ambitious 512-field architecture: spectral versus raw-geometric auxiliary control in each space, A1M support, common Wshort=323,102 successful updates, native 3D. This changes field capacity and functional mixing together; it is a new registered depth intervention, not a continuation that pretends to isolate one scalar. Reuse the existing exact source truth and retain all learning-curve prefixes.

Forecast: four fit/projection stages ×0.70 h = 2.80 h; bounded named-chart decoder/router comparison on frozen winning/control codes in one prospectively selected source = 0.60 h; dense projection/serving qualification = 0.40 h; one cause-discriminating repair/failure allowance = 0.20 h. Total 4.00 h. The 0.70 h bound extrapolates cautiously from current small-model timings but is unmeasured; a cost-only pilot can reject admission. Missing full-horizon or cross-space atlas cells remain unresolved.

Chart controls hold support, code, chart count and payload policy fixed: root-all; root-window; local-window; and the retained learned-overview routing baseline. A codebook with a larger payload does not pass a routing-quality claim merely by retaining more neighbors. Report coverage at matched mean and p95 payload, chart occupancy, same-point root/child/sibling movement, cross-boundary recall, transition turnover and reload/order invariance. Any agreement intervention is the one bounded diagnostic, not an expert-count sweep.

Grow the frozen selected F models from clean1M to clean4M references with current and original1M source targets. Larger MONET tiers, 2M/4M training support, output2D, independent seeds/draws and full-catalog scoring require portfolio reallocation; they are not all promised inside M3's six hours. At 4M support the ambitious FP32 teacher targets alone exceed 7.6 GiB, so a 4M extension needs a new streaming/storage design and error-qualified precision plan.

Suggested portfolio accounting, for coordinator revision: eight 2-hour screens = 16 h, at most six 4-hour follow-ups = 24 h, and 8 h shared controls/density evaluation/diagnostics = 48 h. M3 asks for a conditional maximum of six hours within that total, not entitlement to a follow-up. Shared controls may reduce duplicated work only when architecture, objective, support, initialization and schedule identities actually match.

### Decision boundaries and uncertainty

Validity precedes interpretation: support/family roles, graph weights, finite targets, row exposure, field formula, exact ties, eligible-mass accounting and independent inference must qualify. A code/graph error is engineering-blocked until corrected under a new identity. Numerical repairs cannot change gates.

A positive mechanism result requires a spectral-specific advantage or an identified useful routing/extension effect. A lower surrogate alone is insufficient. A positive utility claim retains the full profile and complete serving state. Promotion is not assessed: the two-hour screen is too small in support/work, and the six-hour program lacks replication and confirmation.

Use paired query-family intervals conditional on the frozen fits and reference population, with the complete contrast family declared before outcomes. They do not include graph/support/fit variance. If spectral and raw-control intervals overlap materially, or target learning is still improving at the final prefix, the result is inconclusive or optimization-unresolved rather than proof that the spectral family fails. The program also remains inconclusive about full-density universality if only 1M/4M reference tiers fit its cost envelope.

## Strongest adversarial case and next comparison

This may be a costly way to teach an MLP a few smooth functions of its own inputs. The fields can throw away the distinctions needed for fine neighborhoods, the bypass can do the real work, and a flexible decoder can make the claimed spectral mechanism impossible to identify. The very invariance that stabilizes eigenspaces can erase positions when probes fail to break graph symmetries. Finally, operator-learning literature mostly studies families of fields on known domains; a single approximate kNN graph of encoder vectors supplies neither that geometry nor that data distribution.

The next comparison should therefore be **the identical 3D architecture with spectral versus raw-geometric auxiliary targets, at matched unique supervision and work**, preceded by the frozen-field source-truth audit and accompanied by the code-use ablation. If it does not improve that comparison or a precisely measured routing/extension tradeoff, stop this dictionary and spend the portfolio budget elsewhere. Do not respond by merely doubling eigenfeatures or calling an attractive high-dimensional code a map.
