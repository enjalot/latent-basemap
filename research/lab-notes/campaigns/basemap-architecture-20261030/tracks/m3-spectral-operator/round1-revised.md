# M3 revision — graph-derived field supervision for a persistent 3D map

Revision of the frozen [round1 proposal](round1-proposal.md), responding to the independent [review](../../reviews/m3-spectral-operator/round1-review.md). Originals, [mathematics](math.md), and [primary-source bibliography](sources.md) remain unchanged. This document governs the revised experimental recipe where it differs from them. No corpus computation, GPU use, model load, graph rebuild, or queue change occurred in this research session. The new numerical evidence is synthetic only.

## Claim and scope

The minimal test asks whether **one specified graph-derived auxiliary target recipe improves a frozen pointwise 3D map over an undiffused target recipe using the same 32 source probes**. The serving model is an ordinary residual MLP. Its graph operation occurs in training-label preparation, not in a nonlocal inference layer. An affine field head followed by an affine mixer can be folded; neither extra head width nor that reparameterization establishes operator learning. FNO's function-to-function approximation results do not apply to this model.

The attraction remains a common set of smooth functions on one training graph: unlike independently aligned local-coordinate teachers, their labels share a definition and do not depend on arbitrary graph eigenvector signs or repeated-eigenspace bases. Their information can still be poor, difficult to predict for new points, or useless to a 3D decoder. The proposal tests that possibility rather than assuming propagation has become useful.

The funded proposal is narrowed to the minimal model. The original 512-channel/mixer/chart bundle is deferred. A numerical chart recipe below makes the next research question reviewable, but its fitting, source search, storage, and GPU costs require a separate allocation; it is not silently included in the six-hour request.

## Evidence context, corrected through the 03:36 UTC update

The [coordinator update](../../evidence/context-update-0336.md) completes the neural native-3D context: at clean1M, full-work B15 improves by +3.237 percentage points in MONET and +2.075 [1.851, 2.318] in OpenAlex. These are A4M small-model controls, not equal-support/equal-work baselines for the proposed A1M screen. The original's pending OpenAlex status was accurate at its earlier read time.

The retained **neural** A4M 2D overview has 16-window source15 coverage 79.60% OpenAlex / 91.16% MONET at clean1M and about 62.5K mean payload. Its 64-window coverage is 68.90% / 86.65% at about 15.7K payload; registered overlap raises it to 77.68% / 91.58% at about 29K. The **native atlas** overview uses 65,536 fit support and clean262,144 insertion: its 61.55% / 73.89% coverage, 192 MiB support payload, and roughly 106/171 ms singleton insertion costs belong to that different system. They cannot be transferred to neural H0 or used as a paired neural-versus-native comparison. A new router must face the declared parent neural overview at matched loading.

New native MONET detail3D gains at clean262,144 are B15 +3.024, B250 +5.356, B2000 +2.069 pp. The separate native global-root dimension control has B15 +4.110 on this population. Neither implies that local3D beats global3D. These are frozen-support insertion results, not neural seed replication.

Earlier negatives still motivate the design: arbitrary-ID propagation preserved same-hash structure; removing the zero-move atom did not repair its geometry; fitted local-coordinate targets themselves could be poor despite students near their MSE floors; an all-zero final ReLU produced distinct-input collisions; and dense references sharply reduced recovery. Shared geometric probes change the target definition, while the same bypass in every new arm controls one activation failure. None removes crowding or proves generalization.

## Frozen preparation recipe

Use separate models for existing OpenAlex DenseOn768 and MONET frozen DINO/PCA768. Preserve existing encoder/PCA exposure, family roles, source-truth metric, and input preprocessing fingerprints. Initially use exactly the registered A1M support and its existing nonnegative weighted neighbor graph. No new semantic graph or corpus is introduced.

Let directed, sorted, duplicate-free CSR weights be `A`. Set `W=(A+Aᵀ)/2`, remove diagonal entries, and set `W_ii=1` only for otherwise isolated rows. Define `d_i=Σ_j W_ij`, `P_ij=W_ij/d_i`, and `π_i=d_i/Σd`. If the reusable artifact already contains the required symmetric weights, validate and use it. Freeze artifact hash, transformations, precision, component/degree statistics and edge count. Mathematical `P` uses FP64 degree sums of the stored nonnegative weights. The implementation's sparse FP32 arithmetic receives a separate numerical audit.

**Probes are now fully specified and shared by S and C1.** Generate one `768×32` Gaussian matrix using PCG64 seed 20261030, reduced QR, and column signs chosen to make `diag(R)` positive. Freeze the actual FP32 `Q` bytes and generator/library fingerprint; reproducing a seed alone is not an interoperability guarantee. For a canonical vector `x`, let `v=x/||x||₂`, or zero if its norm is zero. Compute `a=vQ`. Fit uniform-training-row means and standard deviations of `a`, using floor `10^-3`; compute `z=clip((a−μ_a)/max(σ_a,10^-3),−5,5)`. Fit uniform-row `μ_z,σ_z`, and define `H(x)=(z−μ_z)/max(σ_z,0.05)`. No PCA fit, prototype selection, support IDs as features, heldout fit, or graph-derived normalization is used in this probe bank. Common input normalization for these auxiliary probes does not change the frozen source-truth metric or the network's canonical input.

Uniform centering does not necessarily remove the stationary graph mode. Keep that fact visible rather than silently changing the raw control. For each connected component, its degree-weighted probe mean determines the stationary part; coarse fields can retain different component constants. Wavelet differences remove all exact stationary modes. Measure the global constant and component-constant contributions separately.

Define `E_t=exp(t(P−I))`, `F_t=E_tH`, and raw bands

`T=[F_8, F_1−F_2, F_2−F_4, F_4−F_8] ∈ R^(n×128)`.

For each of the 128 channels independently, fit its uniform-training-row mean `μ_T` and RMS deviation `σ_T`; use `Z_S=(T−μ_T)/max(σ_T,0.05)`. Save raw scales, floors activated, and unstandardized diagnostics. Do not clip field targets. The undiffused control is exactly `Z_C1=[H,H,H,H]`, with the common frozen probe transforms above. Repetition matches the supervised head size but adds no rank. This comparison tests smoothing/band construction **including its declared scaling**, not an abstract operator effect invariant to every alternative normalization. No additional 128-probe control is fitted.

Use `V_0=H`, `V_(k+1)=PV_k`, up to degree 32. In the same pass accumulate, for each `t∈{1,2,4,8}`,

`F_t=Σ_(k=0)^32 exp(−t)t^k/k! V_k`,

`G_t=R_t(P)H=Σ_(k=0)^31 exp(−t)t^(k+1)/(k+1)! V_k`.

Keep FP64 accumulators and FP32 recurrence arrays, then convert the final target and `G` banks to FP32 in row chunks. The scalar truncation tail at `t=8` is 3.194×10^-11; this bound does not cover FP32 sparse summation. A future full-support, one-probe FP64 degree-48 sentinel run compares implementation error on registered rows. Require finite outputs and report standardized per-band max/p99 errors; `10^-4` of target standard deviation is the proposed numerical tolerance. A failure blocks interpretation until repaired under a new numerical identity.

## Actual query attachment and what its error means

The analytic diagnostic has frozen-support lookup dependencies. It is not F serving. Its **actual** attachment rule is:

1. Form `v(q)` as above. Exhaustively scan the canonical support in fixed blocks, normalize support vectors in FP64, and evaluate squared Euclidean distances between these normalized vectors in FP64. No ANN or reverse-neighbor approximation is used.
2. Exclude a matching stable record ID when reinserting a training record; otherwise include every support row. Do not remove other training family members. Heldout query/reference families are disjoint from support by the inherited roles. Rank distance ties by stable ID.
3. Choose the nearest `k=min(15, number eligible)` support rows. Set `b=max(d²_(k),10^-6)`, `w_i=exp(−d²_i/b)`, `p_qi=w_i/Σw`. Thus zero-distance ties remain finite; all-zero embeddings have a deterministic, explicitly uninformative attachment. If no support is eligible, the diagnostic is invalid.
4. There is no reciprocal-neighbor addition and no update to the support graph or its degrees. Store the 15 IDs, distances, weights and query/probe fingerprints in the diagnostic receipt.

This outgoing query kernel generally **does not reproduce** the symmetrized weighted training row, even if the existing directed graph happened to use the same outgoing weights. It may also differ from the graph's original kernel. That mismatch is deliberate scope, not a hidden claim of Nyström consistency. Existing graph edge recall and provenance are inherited evidence; a tiny audit cannot establish global ANN quality.

The one-way extension solves the block transition problem with support dynamics unchanged:

`F_t^attach(q)=exp(−t)H(q)+p_q G_t`.

It follows by integrating `f_q'=p_qF−f_q`; there is no inverse small eigenvalue. It differs from a jointly symmetrized or recomputed graph. For a training row `i`, compare all of:

- **Algebra replay:** use `p=P_i`. This must recover `F_t(i)` within implementation tolerance, but tests only the formula.
- **Practical reattachment:** remove the stable ID and use the actual four-step rule. Record standardized differences between `F^attach(i)` and the stored target, band by band, plus outgoing/reciprocal mass diagnostics.
- **Student approximation:** compare the network field head with its actual stored training target. For genuinely unseen points, compare it with the declared one-way label and call this *student-versus-extension discrepancy*. It combines extrapolation, attachment shift and student error; there is no identified unseen “true spectral target.”

The review's three-node witness survives the proposed rule at `k=1`: source positions `(1,0,−1)` give symmetrized middle row `(2/3,0,1/3)`, while fresh outgoing self-excluded attachment gives `(1,0,0)`. For its centered probe the `t=1` error is `(2/3)e^-1=0.245253`, despite zero algebra-replay error. The new synthetic script also exercises `k=15` on a 32-node geometric fixture. Neither test asserts corpus fidelity.

## Network, objective and inference

Retain the original minimal architecture: existing residual trunk `768→1024→768→(two residual 768 blocks)→1024`, linear field head `1024→128`, linear raw-input bypass `768→64`, and SiLU decoder `192→128→3`. It has **3,748,803 trainable parameters**, 14.30 MiB FP32 weights, approximately 7.49 MFLOPs per row, excluding nonlinearities, preprocessing and memory traffic. All C0/C1/S arms have this architecture, initializer and direct source-relation loss.

```text
prepare training graph P, fixed probe transform, H
prepare raw/scaled T and G using the shared degree-32 recurrence
for each successful training update:
    endpoints = registered source-pair sampler()
    auxiliary_ids = next 128 rows of a seeded permutation stream
    h = trunk(x)
    s = field_head(h)
    y = decoder(concat(s, source_skip(x)))
    loss = existing registered source/map loss(endpoints, y)
    loss += beta * mean((s[auxiliary_ids] - Z_arm[auxiliary_ids])**2)
    update all parameters
freeze preprocessing, parameters and root frame
place(x[B,768]) -> y[B,3]
```

Set `β=0.1` for C1 and S; C0 has `β=0` and receives the same auxiliary input/forward stream. Do not tune β, floors, probes or times after map outcomes in this screen. Uniform auxiliary sampling is independent of the positive-pair degree distribution. Gradients from the 3D map objective can change the predicted fields away from their teacher values. Consequently a useful S result can be an auxiliary-regularization result even if precise spectral mediation fails.

F serving needs only preprocessing and weights. It requires neither support, graph, `Q/H/T/G`, source search, arrival-batch statistics nor optimization. MONET's existing PCA matrix adds 4.5 MiB independently of the head. Verify singleton/batch/permutation/insert/reload parity and deterministic tie handling; arithmetic hardware differences receive explicit tolerance. Output storage is 12 MB per million rows before IDs/indexes. Map pair ranking uses the final 3D coordinates alone.

Replacing field-head values by their training mean is a **channel-necessity intervention**, not proof that graph-derived teacher content mediates an improvement. A bounded teacher substitution at the same decoder can also be an off-distribution intervention. No detached-field or separately trained teacher-decoder experiment is promised in the initial budget, and mediation remains unresolved unless separately admitted.

## Bounded native-field audit and information diagnostics

Freeze panel IDs and family roles before quality outcomes. Per source, use:

| Panel | Rows receiving analytic fields | Reference population and interpretation |
|---|---|---|
| Fitted geometry | 256 training-calibration queries + 4,096 disjoint training-calibration references | Lookup stored fields; measures fit-support geometry on this small population. |
| Actual reattachment | The same 256 training queries, self-excluded | 256 exhaustive support searches; compare stored versus attached fields per band. |
| Independent geometry | 256 development queries + 2,048 development references, mutually family-disjoint and disjoint from training | 2,304 exhaustive support searches; source ordering is scoped to these 2,048 references. |

Total: **2,560 support searches per source**, not 1M unseen teacher references. Search work is roughly `2×2560×10^6×768=3.93216 TFLOPs` of dot products per source, plus norms, normalization, exponentials, top-k selection, exclusions and gathers. Both teacher reference and query fields are independently inserted; no unseen graph is constructed. Full 4,096-query/clean1M neural utility evaluation remains mandatory and separate.

Report source ordering for raw `H`, unscaled `T`, scaled `Z_S`, and predicted codes; all six budgets are retained with actual integer budgets and duplicates/caps disclosed on small panels. Use existing exact source/map tie rules. A poor standalone field ranking rejects its use as a standalone metric, not automatically its use as an auxiliary training signal.

Before map outcomes inspect component sizes, isolated-row mass under both uniform rows and π, component-constant energy fractions, per-band energy, activated floors, raw and standardized covariance spectra, effective rank `(tr C)^2/tr(C²)` (defined as zero for zero C), near-zero channels, and probe/field/student approximation tails. Use all training rows for means/variances; use one frozen 8,192-row training panel for the full 128×128 covariance and rare/bridge cohort descriptions. “Rare” and “bridge” are existing registered or training-defined cohorts, not selections from bad outcomes. Where a bounded panel lacks cases, report inadequate cohort coverage.

Gauge invariance is conditional on frozen probes: `U_b h(λ_b) U_bᵀH` is unchanged by `U_b→U_bQ_b`. It says nothing about probe identifiability, component choice, or population transfer. In a complete graph, every centered probe has the same nontrivial eigenvalue, all four bands are scalar copies of `H`, and `rank(T)=rank(H)≤32`. An eigenspace orthogonal to all probes remains unexcited. Standardization can amplify negligible numerical bands, which is why floors and unscaled spectra are reported. Equal probe rows can still alias; the bypass can rescue them but must not be credited to the operator.

## Complete initial resource envelope

These are forecasts and hard admission caps, not observed corpus timings. Sources run sequentially. No large artifact is created in this research session. `MB/GB` below are decimal; caps use binary GiB. The initial request remains **2 GPU-stage hours total and 32 CPU-core hours total across both sources**, with **4 GiB peak new host working memory, 8 GiB GPU-memory ceiling, 6 GiB peak new scratch and 3 GiB retained artifacts**. Canonical inputs and existing truth are reused, not copied into this allowance; their read traffic and exposed rows still count. If the runtime cannot respect these envelopes, stop admission or register a uniformly smaller experiment before quality inspection.

| Work / storage for one A1M source | Concrete accounting |
|---|---|
| Existing directed graph and symmetrization | At 15M directed entries: input CSR about 124 MB. Build its transpose about 124 MB, merge sorted rows into ≤30M-entry symmetric CSR about 244 MB; row counts/cursors/degrees ≤32 MB. No 30M-row COO sort or simultaneous permutation arrays. Validate sorted/unique input first; a different artifact format requires a new measured conversion receipt. Delete only newly generated transpose scratch after verified merge. |
| Probes | Dense `n×768×32` projection: 49.152 GFLOPs, plus input norms, QR on 768×32, clipping and reductions. One canonical-source streaming pass and subsequent 128 MB probe-file passes; no dense PCA fit. `Q` is 98,304 bytes. The 128 MB H file is reused by C1, so no replicated 512 MB raw-control file exists. |
| Heat and extension recurrence | 32 sparse multiplies: ≤61.44 GFLOPs. Eight FP64 accumulators (four F, four G): 2.048 GB; two FP32 work arrays: 256 MB; H: 128 MB; final graph/degrees/π: about 260 MB. Straightforward coefficient accumulations add ≤16.640 GFLOPs (4×33 heat plus 4×32 extension updates). Include the one-probe FP64 sentinel (≤2.88 GFLOPs sparse work). |
| Conversion / peak arrays | Convert one bank at a time in bounded row chunks; target and G files each 512 MB. Release F accumulators before converting G, and release G accumulators before search. Largest planned simultaneous numeric payload is under 3.3 GB, leaving the 4 GiB host cap for chunks, sparse-library workspace and runtime. Pilot measures the real peak; no unbounded sparse temporary is allowed. Peak new on-disk arrays are under 4 GB before checkpoints/receipts, within 6 GiB. |
| Search | No ANN index, no reverse-neighbor construction. 2,560 exact searches: 3.93216 TFLOPs. With 32 queries/block and 16,384 support rows/block, a normalized FP64 support tile is about 101 MB, distance tile about 4.2 MB, and all query vectors under 16 MB. Eighty support passes read about 246 GB of canonical vectors per source; norms and normalization are charged. Heap/selection buffers stay tile-bounded. No complete query×support distance array is retained. |
| Field gathering and teacher scoring | G gather ≤2,560×15×128 float values, about 19.7 MB before repeated reads. Store attached fields only for the declared panel. Exact fitted/independent panel source distances cost about 2.42 GFLOPs of dot products; each 128D field distance table costs about 0.40 GFLOPs. Stream ranks rather than storing all table variants. Covariance/rank work on 8,192 rows is about 0.27 GFLOPs. |
| Neural evaluation | Six fits total each project clean1M once, plus queries and bounded panels. Coordinates: about 12 MB/model; full exact map-rank scans inspect 4.096 billion query/reference pairs/model. Source truth must be the existing compatible manifest; if absent, exact truth adds 6.291 TFLOPs/source and must be costed before admission. Largest-budget source-distance excess can require about 41M gathered rows/model (up to 126 GB of logical source reads/model); compute in bounded query blocks and include this I/O in the pilot extrapolation. |
| Retention | Two sources' H+scaled targets: 1.280 GB total. Six FP32 heads: about 90 MB; continuation optimizer moments/grad-state checkpoints up to another 270 MB; coordinates about 72 MB; manifests, normalization, 2,560×15 attachment receipts/source and per-query metrics are small. Retain no full F/G banks or generated graph copies after the audited future stage unless replacing another item within 3 GiB. G is reproducible from retained recipe and canonical inputs. Diagnostic cache/index metadata remain explicitly charged. |
| Training GPU memory | FP32 weights+gradients+Adam moments are about 60 MB/model; activations, endpoint expansion, target batches, optimizer/library workspace and input staging dominate. Measure the registered pair/auxiliary batch, preserve its semantics, and require peak ≤8 GiB. No claim is made that parameter bytes alone bound training memory. |

Memory traffic of sparse recurrence and FP64 accumulator updates is of order hundreds of GB per source; counting FLOPs does not predict wall time. CPU allocation ceilings are: 0.5 core-hour cost-only pilot; 8 preparation/sentinel; 10 attachment/panel audit; 6 neural rank/severity scoring; 7.5 remaining qualification, I/O and failures, summing to 32. These are accounting bins, not guaranteed runtimes. They include both sources and use bounded worker counts under future runtime rules.

The future pilot reads only training/calibration roles, benchmarks actual source blocks and graph kernels without inspecting map quality, logs RSS/disk/I/O/throughput, and applies a 2× extrapolation safety factor. The nominal shared exact-truth reuse must be validated by manifest. Missing truth, larger graph degree, uncontrolled temporaries, or an estimated envelope breach prevents admission until the recipe/cost allocation is revised. A CPU-cheap mathematical toy does not admit this corpus workload.

## Matched GPU study within the 48-hour portfolio

The initial six fits are C0, C1 and S in each source, common A1M support and 100,000 successful updates. Each uses the same parameterization, initialization, source-pair policy and uniform auxiliary row schedule. Replay realized events if possible; output-dependent adaptive negative sampling can diverge and must be reported. At 128 auxiliary rows/update, each sees 12.8M auxiliary events and traverses all 1M rows by update 7,813. If 1,638 positive events/update remains the actual registered batch, that is 163.8M repeated positive events, not distinct supervision. Record row/family coverage, graph exposure, pair events and actual GPU time separately.

Forecast: six fit/projection stages ×0.25 h = 1.50 h; shared qualification/evaluation 0.30 h; failure allowance 0.20 h. Total 2 h. If a cost pilot rejects 100K updates, reduce the horizon for all arms prospectively or leave the screen unadmitted. C0 isolates auxiliary training from the matched decoder/bypass architecture. C1 isolates this spectral recipe from the same undiffused probes. The unchanged native 3D incumbent supplies utility context; unequal support/work is always labeled.

Evaluate the complete neural maps against the existing 4,096 development queries and clean1M references with exact source truth and map ranks. Retain B15/B250/B2000 and 0.01%/0.1%/1%, zero fractions, inverse budgets/unreachable targets, source-distance excess, collisions, occupancy, source/support-distance tails, bounded RNX/trustworthiness/continuity, and full placement latency/state. Fitted versus unseen panels stay separate. Confirmation and predecessor reserves remain sealed.

Primary contrast: S−C1 B15, with useful-effect planning margin +0.5 pp, plus visible C0/incumbent contrasts. Proposed harm bounds remain −1 pp B250/B2000 and +1 pp zero-B15. Use paired query-family intervals conditional on these frozen fits/reference population; do not call them seed/support uncertainty. The full contrast family is declared before outcomes. Missing a useful effect with a sufficiently narrow interval at adequate common work can stop this dictionary; broad intervals or still-improving fit curves are inconclusive. Lower field MSE alone does not pass.

**Deeper version: at most 4 additional GPU-stage hours, not the ambitious bundle.** If optimization is the unresolved question, continue the four S/C1 fits to common Wshort=323,102 successful updates, preserving optimizer state and all prefixes. Forecast four continuation/projection stages ×0.65 h = 2.60 h; frozen selected-model clean4M density projection and serving qualification 0.80 h; evaluation/failure allowance 0.60 h. Total 4 h. Keep the same probes, β, decoder and graph. This answers depth at fixed intervention. It does not provide a Wshort C0 result; where C0 remains competitive, require an explicit reallocation to continue C0 too, or withhold a strongest-control claim.

That continuation gets its own CPU/disk admission: at most 16 additional CPU-core hours, 4 GiB host, 8 GiB GPU memory, 6 GiB scratch/3 GiB retained; no new teacher generation or extra graph support. Stream 4M coordinates in bounded blocks and retain selected endpoints only. Existing compatible 4M current/original source truth is required; otherwise scoring cost must be newly allocated before claiming the density step. There is no promise of 69.7M/100M scoring, new seeds/draws, larger training support, or output2D in six hours.

If instead the screen primarily exposes attachment failure, spend only an explicitly selected diagnostic allocation; if it shows coarse-only routing promise, the deferred chart recipe requires a newly priced branch. Do not make all three follow-ups implicit deliverables. A possible whole-portfolio ledger remains eight 2 h screens + six 4 h follow-ups + 8 h shared work = **48 h total**. M3's maximum six hours is conditional, not an entitlement or 48 hours for this track.

## Deferred, concrete named-chart recipe

This is a future A intervention on a frozen minimal-model checkpoint, not an initial-screen dependency. It also supplies a simpler next step than simultaneously increasing probes, bands and decoder capacity. The original 512-channel architecture remains an unadmitted combined intervention; its affine mixer offers no isolated inference-layer advantage.

1. Freeze the entire root network, target scaling and checkpoint hash. Extract predicted 32-channel coarse code from a fixed 65,536-row training-only routing panel. Fit 64 centers by k-means++ seed 20261031 followed by exactly 20 Lloyd passes, squared Euclidean distance in the frozen standardized code. Resolve equal assignments by center ID; replace an empty center by the farthest current panel row, ties by stable ID. Sort final center IDs by the minimum assigned stable row ID and freeze them. No gradient or later root change is permitted.
2. A row's owner is its nearest center. Optional second membership is its second-nearest center only when `d²_2≤1.21 d²_1`; exact zero/zero gets the second center by tie order. Thus at most two memberships. Query window selection uses the owner only; references are eligible when they have that membership. Fix this rule before heldout scoring, with no source-truth-selected chart or query fallback. Empty queried windows are reported as failures.
3. On owner-assigned routing-panel rows, set `m_c=mean(y_root)` and `r_c=max(sqrt(mean ||y_root−m_c||²),0.01 r_global)`, with `r_global` defined analogously and absolute floor `10^-6`. Use frame `z_c=(y_root−m_c)/r_c`, no fitted rotation. The local model is `y_c=z_c+0.25 tanh(D([s,v,e_c]))`, `e_c∈R^16`, and shared `D:208→128→3` with SiLU. Its final affine output initializes to zero; other layers use the fixed initializer. Root, `s`, `v`, centers, memberships and frames stay frozen; only the 64 embeddings and D train. Additional trainable state is 28,163 parameters (112,652 bytes), not a new full trunk.
4. Reuse source-positive events only when both endpoints are eligible for the same named chart. A pair eligible in two charts chooses the lower chart ID, avoiding duplicated event counts. Draw the registered number of negatives uniformly among training rows eligible for that chart, with stable-ID exclusion. Train the existing source/map objective on local coordinates, and report this changed negative population explicitly. Endpoint-only/one-sided eligible pairs are not local positives; record their excluded mass. Use a seeded uniform-chart schedule over nonempty charts and charge repeated rows/events. No cross-chart agreement term is included initially; adding one is a separate registered intervention.
5. Compare whole-root, root distances restricted to these memberships, and local distances under **identical** memberships. Separately compare this router with a 64-leaf balanced spatial tree from the **same frozen neural root** and same routing panel: recursively split the longest root-coordinate range at its stable-ID-resolved median. The retained A4M H0 overview remains external context unless population/support/root are actually matched. For the tree, use its owner leaf plus axis-box overlap at the fixed training-registered dilation grid {0,0.05,0.10,0.20} times each finite leaf side length; unbounded outer faces remain unbounded. Publish coverage-versus-mean/p95-payload curves without selecting a new margin from heldout outcomes. The fixed 1.21 spectral overlap rule may fail to match both payload measures, in which case no paired routing win is claimed. A larger loaded population is not a routing gain.
6. Report full-source coverage C, unconditional recovery R, excluded `1−C` and eligible-but-missed `C−R`, boundary cohorts, chart occupancy, mean/p95 payload, within-window distortion, root/child/sibling movement, reload/order parity and loaded bytes. Root and local outputs are distinct coordinate systems. Chart IDs, 64×32 centers, frames and scales add about 9.2 KB before metadata; memberships, IDs, coordinate caches, local sampling lists, payload indexes and their construction are additional. A chart-count/payload/training-per-chart scaling experiment remains unresolved at 100M scale.

`route(x)` returns owner ID and nearest/second-distance margin. `place(x,c)` returns the frozen root coordinate and coordinate in the explicitly requested chart c. Query batch contents and other corpus rows cannot alter either coordinate; membership only controls the disclosed reference eligibility. The recipe fixes the mathematical contract, not its cost admission. The 65,536×64×32 center assignment passes alone are about 5.37 GFLOPs before updates; panel extraction, source-positive filtering, membership construction over reference tiers, and local fitting have not been timed. A later registration must price those stages and compare the same frozen root/router throughout.

## Three distinct shift questions and final falsifier

| Question | Fixed and changed objects | Permitted conclusion |
|---|---|---|
| Frozen-map density utility | Same F checkpoint, preprocessing and coordinates; references grow clean1M→clean4M. Score current source targets and fixed original1M targets separately. | Measures crowding and utility under a larger reference population. Does not test operator consistency under changed support. |
| Attachment fidelity | Same training support/operator; exact stored-row replay versus the declared practical attachment; independent queries use that attachment. | Measures training/query rule mismatch and student-versus-extension discrepancy, with no identified unseen spectral ground truth. |
| Operator-population shift | Training support, edges, degrees or rare/bridge population changes. | The same-index bound `||E_t(P)−E_t(P')||∞≤t||P−P'||∞` does not cover this. No corpus graph refit is included. Generalization remains empirical; a T refit cannot rescue an F score. |

The review's symmetric augmentation example makes the last distinction concrete: one-way attachment can converge to zero while a genuinely augmented undirected graph converges to 1/4. Both calculations are correct for their different operators. Gauge invariance does not make them equivalent.

The strongest adversarial explanation is still that these are costly smooth functions of the network's own input, with the bypass supplying useful detail and the map objective teaching the head nonteacher residuals. The decisive first comparison is the same minimal network and same probes with S versus C1, plus C0 and incumbent context. If this precise recipe gives no useful map improvement at adequate common work, or its CPU/attachment costs defeat the proposed advantage, stop this dictionary. Do not infer that spectral methods as a family fail, and do not relabel an attractive hidden code as a reusable 3D-map result.
