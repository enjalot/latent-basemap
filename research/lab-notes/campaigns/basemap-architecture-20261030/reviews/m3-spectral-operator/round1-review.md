# M3 independent adversarial review — round 1

**Disposition: repair then test the minimal form.** The finite-graph heat construction is sound, its pointwise student meets the intended F contract in principle, and the proposal makes unusually careful distinctions between a spectral target and a useful map. The largest remaining issues are the unspecified practical query attachment, incomplete accounting for the teacher diagnostics, and attribution of any benefit to the spectral information. None justifies rejecting spectral methods as a family. The ambitious atlas should remain conditional.

Reviewed on 2026-10-30 against the frozen [proposal](../../tracks/m3-spectral-operator/round1-proposal.md), [mathematics](../../tracks/m3-spectral-operator/math.md), [sources](../../tracks/m3-spectral-operator/sources.md), [submission manifest](../../tracks/m3-spectral-operator/round1-manifest.json), and original CPU artifacts. Verified proposal SHA256 `cbddfc8c46ca34db72f9916dfa5708a7a0de49b3847ef3516f5dd9964df50e72`; mathematics `4feda2b248ffcc4f5f51b07bc99e545cdb1268e07d43501ac8acb4270d20ee87`; bibliography `c97d1e0ba1a4efe88cbbde606cb52128de49eaabd541f3762e759539b79f79b7`. No other researcher draft was used. The review writes only this review directory. There was no GPU use, model/corpus load, source-neighbor rebuild, protected-role access, or queue change.

## What is actually proposed

The useful hypothesis is that a common bank of graph-smoothed source functions supplies better coarse training information than the current local pair events alone. Unlike independently aligned local coordinate teachers, these functions have one frozen training graph and one frozen probe definition. That removes one concrete source of target inconsistency. It does not establish correct source neighborhoods, unseen transfer, or a good 3D decoding.

The minimal model is an ordinary pointwise residual trunk, a 128-channel auxiliary head, a 64-channel linear input bypass, and a small 3D decoder. Its serving inputs are the canonical 768-vector and the frozen root frame. Its serving state is preprocessing and neural weights. The graph, support vectors, probes, and target arrays are training/diagnostic state. This is **F**, provided the implementation qualifies singleton, batch, permutation, and reload parity.

The ambitious version predicts 512 targets, compresses them linearly to 64 channels, and optionally selects one of 64 frozen named charts. Its chart input includes the chart ID; persistent state additionally includes the centers, overlap/eligibility rule, chart embeddings, transforms, and scales. This is **A** for named-chart output and **F** for root output. The root and local coordinates do not jointly constitute a single distance space. The analytic teacher is a frozen-support lookup with disclosed A dependencies, not the proposed F serving function. A recomputed joint graph would be a different diagnostic/contract.

The source bypass plausibly avoids the specific all-zero final-ReLU bottleneck, but it has rank at most 64 and can itself be ignored or collapse. The proposal correctly gives every new control that bypass and the same activation change. It cannot assign a collision improvement over the historical network solely to spectral supervision.

## Primary-source checks

These were independently read in the primary text, rather than accepted from the submission's summaries.

| Source and exact location | Check and implication |
|---|---|
| [Bengio et al., NeurIPS 2003](https://proceedings.neurips.cc/paper/2003/file/cf05968255451bdefe3c5bc64d550517-Paper.pdf), §3 Proposition 1, equations (9)–(12); §4 Proposition 3 | The extension uses the same training-dependent kernel and divides by its eigenvalue. Equation (12)'s training replay follows from that kernel reproducing the training matrix. This supports the proposal's conditioning warning. It does **not** establish that an arbitrary outgoing-neighbor query row reproduces a symmetrized training row, or that M3's different heat extension is Nyström. The submission correctly acknowledges that change of problem. |
| [Lim et al., SignNet/BasisNet](https://arxiv.org/html/2202.13013v3), §4.1 and Appendix G.1, equations (41)–(43) | Equal scalar multipliers within an eigenspace make the operator invariant under orthogonal basis changes. M3's `h(L)H` construction satisfies this condition, conditional on the same `H`. Arbitrary per-eigenvector multipliers would not. This result is about representation symmetry, not stability under population changes. |
| [Hammond et al., graph wavelets](https://arxiv.org/pdf/0912.3848), Theorem 5.8 and §6 Lemma 6.1, equations (48)–(55) | The polynomial approximation and scalar-filter error argument are applicable through the symmetric normalization. The frame result concerns the full collection of localized wavelets/scaling functions. It does not make 32 probed functions a complete positional representation. M3 states this limit correctly. Its degree-32 power series is an original implementation choice, not the paper's Chebyshev recipe. |
| [Coifman et al., PNAS 2005](https://www.weizmann.ac.il/math/Nadler/sites/math.Nadler/files/publications/geometric_diffusion_as_a_tool_for_harmonic_analysis_and_structure_definition_of_data_part_i-_diffusion_maps.pdf), pp. 7427–7428, diffusion-distance identity and Theorem 2.1 | The complete spectral identity concerns the chosen diffusion metric. The continuum statement uses a specific normalization, densely sampled manifold assumptions, and a bandwidth limit. A fixed-k approximate encoder graph plus a small probe bank does not inherit either source-top15 fidelity or density invariance. The submission's qualification is appropriate. |
| [Li et al., FNO](https://arxiv.org/html/2010.08895v3), §2 and §3 Definitions 1–2, equations (2)–(3) | FNO learns a distribution of input/output functions with nonlocal integral layers interleaved with nonlinearities. M3 predicts one bank of graph-derived values from each point's embedding. It is a defensible adaptation of training information, but its serving network is not an instance of the function-to-function operator claim. |
| [Shaham et al., SpectralNet](https://arxiv.org/html/1801.01587v6), §3.1, orthogonalization paragraph and batch-size discussion | The final orthogonalizing linear layer is frozen for inference; global orthogonality is approximate. This supports the optional variational alternative's serving qualification, but not its sample complexity or 3D-map quality. The alternative is correctly outside the promised minimal experiment. |

The geometric-harmonics, NORM, and sign-equivariant papers in the submitted bibliography were not independently relied on for this review. Their presence is not evidence that their theorems apply to M3. The central claims above have independently checked sources plus the derivations below.

## Independent mathematics and counterexamples

**The proposed extension is correct for its declared operator.** With support dynamics `F'(s)=(P−I)F(s)`, the added node solves

`f_q'(s)=p_q F(s)−f_q(s)`, with `f_q(0)=H(q)`.

Variation of constants gives

`f_q(t)=e^(−t)H(q)+∫₀ᵗ e^(−(t−s))p_q e^(s(P−I))H ds`

`=e^(−t)H(q)+e^(−t) p_q Σ_{k≥0} [t^(k+1)/(k+1)!]P^kH`.

This equals the submitted divided difference, including its removable value at `μ=0`. It has no small-eigenvalue inversion. If `p_q=P_i` and `H(q)=H_i`, it equals the original row because `P R_t(P)=E_t(P)−e^(−t)I`. This validates the formula, not the construction of `p_q`.

**A perfect replay can coexist with a large practical attachment mismatch.** Consider an exact directed 1-NN graph with `0→1`, `1→0`, `2→1`. This can arise from scalar source locations `1,0,−1` with a fixed tie rule. After the proposed symmetrization,

`P = [[0,1,0], [2/3,0,1/3], [0,1,0]]`.

The stationary-centered probe is `H=(5/6,−1/6,−7/6)`. Reinsert node 1 with stable-ID self exclusion. Its outgoing-only attachment is `p=(1,0,0)`, while its training row is `(2/3,0,1/3)`. Since `(p−P_1)P=0`, the field error is exactly

`f_fresh(t)−F_t(1) = (2/3)t e^(−t)`.

At `t=1` this is **0.245253**, while exact-row replay has zero error. At `t=2,4,8`, errors are 0.180447, 0.048842, and 0.001789. There is no ANN error, eigensolver ambiguity, or unseen semantic shift in this example. The practical row rule alone creates the discrepancy. The example tests reattachment under self exclusion; it does not assert that ordinary fresh queries should exclude an unrelated nearby support record.

**One-way extension and a symmetric augmented graph are different objects.** Let two support nodes be connected, with `P=[[0,1],[1,0]]`, `H=(1,−1)`. Add a query with `H(q)=0`, attached to node 0. One-way extension gives

`f_oneway(t)=e^(−t)−e^(−2t)`.

If instead an undirected edge of weight one is added between the query and node 0, retaining the original support edge, the normalized joint graph gives

`f_joint(t)=1/4−(3/4)e^(−2t)+(1/2)e^(−t)`.

At `t=1`, these are 0.232544 and 0.332438. At `t=8`, the gap is 0.249832. Their limits are zero and 1/4 because the latter changes support degrees and stationary measure. This is a genuine symmetric edge augmentation, not a claim to have recomputed a kNN graph. Rebuilding all kNN neighborhoods could introduce further changes. Therefore joint-graph agreement is not a correctness requirement for M3's one-way formula; it is a separate population/contract question. A future transductive joint-graph score must not be used as the F model's target guarantee.

**The stability and truncation statements survive review, with their stated scope.** For two nonnegative row-stochastic matrices on the same indexed support, stochastic-semigroup contraction and Duhamel's identity give `||E_t(P)−E_t(P')||∞≤t||P−P'||∞`. This does not compare different support sets. The submitted `4δ` sufficient pair-order gap and `2ε` centroid-routing margin are also correct. Independent arithmetic gives `Pr[Poisson(8)>32]=3.19377×10⁻¹¹` and the stated Chernoff bound `3.53485×10⁻¹⁰`. Degree 32 is a **polynomial approximation**, not a hard cut to 32 eigenmodes. Criticizing it as rank truncation would be wrong.

**Probe information, rather than eigenvector gauge, can be the bottleneck.** On an n-node complete graph, every centered probe satisfies `PH=−H/(n−1)`. All four target bands are therefore scalar multiples of the original `H`, and `rank(T)=rank(H)`, however accurately the heat fields are computed. If the variance floor is inactive, per-channel standardization makes corresponding positive bands copies of the same normalized probe. A nominal 128-channel head need not contain 128 independent coordinates. This does not imply that all low-rank point sets collide; equal probe rows do collide in this construction. More generally, filters cannot recover an eigenspace direction with zero probe coefficient. The bypass may rescue such distinctions, so this is not a counterexample to every possible final M3 network.

**The ambitious band mixer is an affine reparameterization at inference.** Write predicted band `s` as `T̂_s(x)=h(x)W_s+b_s`. Then

`u(x)=Σ_s T̂_s(x)R_s = h(x)[Σ_s W_sR_s]+Σ_s b_sR_s`.

Thus the 512-field head plus eight mixers can be folded into one `1024→64` affine head for root decoding. An atlas still needs its 32 routing channels separately. The auxiliary losses can make the training trajectory different, but there is no extra nonlocal operator in this forward pass. The minimal head is likewise followed immediately by a linear decoder input transform. This is a useful training-prior experiment; inference architecture alone does not identify the spectral mechanism.

Independent [CPU script](round1-checks.py) and [results](round1-checks.json) verify the examples, mixer fusion, and cost arithmetic. They use only the standard library, one thread, nice 19, hidden accelerators, and a 384 MiB address-space cap. Recorded process peak RSS was about 11.9 MiB and arithmetic time about 0.0033 seconds. These are synthetic algebra checks only.

## Cost, serving, and experiment audit

The trainable parameter totals agree with the current residual-trunk code: **3,748,803** minimal and **4,203,846** ambitious, including the stated chart components. The 14.30/16.04 MiB FP32 weight figures and approximate 7.49/8.4 MFLOPs are reasonable for the unfused implementation. The roughly 11.3 KiB chart-center/frame state is also consistent with 64 centers of width 32 plus 3×3 transforms, offsets, and scalar radii. It excludes memberships, IDs, map indexes, chart coordinate caches, metadata, and preprocessing, as it must. The 1536×768 MONET PCA matrix adds 4.5 MiB; PCA arithmetic and encoder work remain separate from the head timings.

The full construction path needs a more explicit ledger:

| Work/state at n=1,000,000 | Minimal | Ambitious | Assessment |
|---|---:|---:|---|
| Symmetrized CSR, up to 30M nonzeros, int32 indices/pointers + FP32 weights | about 244 MB | same | Correct final representation; source graph, normalization copies, sorting/coalescing, and transient buffers are additional. |
| Sparse recurrence FLOPs, K=32 | 61.44 GFLOPs | 122.88 GFLOPs | Matches the submitted sparse count. |
| Field accumulation FLOPs, straightforward shared recurrence | 8.192 GFLOPs | 32.768 GFLOPs | Additional to sparse products; memory traffic still needs measurement. |
| Two work arrays plus heat accumulators | 768 MB | 2.560 GB | Does not include all source/probe/graph/output allocations or library temporaries. |
| Stored training target bank | 512 MB | 2.048 GB | The proposal's binary-GiB conversions are correct. |
| Additional `R_t(P)H` bank if retained for query extension | 512 MB | 2.048 GB | Not recoverable by merely averaging the stored heat targets; either accumulate/store this bank, repeat the recurrence, or specify another correct streaming plan. |

Producing 16 PC values plus 16 full-source radial responses costs about 49.15 GFLOPs in their dense projection/dot products alone, before fitting PCA, choosing prototypes, normalization, or exponentials. The exact PCA/prototype algorithms are unspecified; their costs cannot be inferred from the tiny retained probe state. A 128-probe raw control also needs its own construction cost.

The native-field diagnostic has an important scope ambiguity. Exact attachment for 4,096 queries to 1M×768 support requires about **6.29 TFLOPs** of dot products. If independently inserted teacher fields are also computed for 1M unseen references, this becomes **1.536 PFLOPs per source** before top-k selection, field gathers, and ranking. A bounded teacher panel is a legitimate alternative, but its result is then panel-scoped. An existing ANN index may reduce work only with its state, missing/reverse-edge behavior, parity, and attachment-error audit disclosed. None of this is F serving overhead; it is nevertheless part of the proposed research's real cost.

The initial 2 GPU-stage-hour forecast and conditional 4-hour follow-up fit arithmetically inside a **48-hour total portfolio**. They are not measured admission evidence. CPU target/teacher work could be limiting even when the GPU fit budget fits. The deeper version gives no complete new CPU/storage envelope: two ambitious spectral target banks alone occupy 4.096 GB, already more than the initial screen's 3 GiB retained envelope, before raw-control targets. Sequential generation or regeneration can solve this, but must be specified. The initial 6 GiB scratch figure must not silently become a deeper-stage promise.

The proposed evaluation is otherwise strong: common family roles, inherited encoder/PCA exposure, distinct fitted and unseen panels, exact map ranks, six candidate budgets, tails, collisions, source-distance excess, and fixed-fit uncertainty. Whole-map versus unchanged-coordinate filtering versus local geometry is the right atlas decomposition. Equal parameters, successful updates, distinct auxiliary rows, realized positive/negative pairs, and GPU time remain different controls. Identical samplers do not imply identical realized adaptive negative events. The proposal already acknowledges this; the executed receipt should preserve that distinction.

## Severity-ranked objections and closure conditions

There is **no demonstrated fatal mathematical error** in the core heat formula. “Blocker” below means a blocker to a stated interpretation or cost admission, not rejection of the family. Closure at this research stage requires a concrete revised design; future numerical outcomes must remain unclaimed.

| ID | Severity / type | Objection | Repair and evidence that would close it |
|---|---|---|---|
| **R1** | **High — target/implementation validity** | `p_q` is not operationally defined. The proposal acknowledges missing reciprocal mass, but its replay test uses the desired row by construction. It cannot qualify the actual teacher extension or justify calling fitted and unseen target error the same approximation problem. See the exact 1-NN witness above. | Freeze the query kernel, k, weights, normalization, self/family handling, ties, reverse-neighbor rule, and search approximation. State whether the same rule reproduces training rows. Add actual-rule reattachment and independent-heldout checks, reporting standardized bandwise discrepancy, not only missing edge mass. If it cannot reproduce rows, either construct labels with the declared extension rule, adopt a consistent frozen kernel, or explicitly separate attachment shift from student approximation. The F auxiliary-loss comparison can still be valid without a perfect extension, provided its narrower claim is stated. |
| **R2** | **High — cost/admission risk** | The teacher-field diagnostic population and the full construction/storage schedule are not fixed. `R_t` buffers, probe fitting, reverse-neighbor/search work, and ambitious-stage CPU/storage are not covered by an implementable ledger. A per-query scan cost does not bound a million-reference diagnostic. | Specify exactly which fitted/unseen rows receive teacher fields, how `R_t` is produced, peak live arrays, retained artifacts, preprocessing passes, index/reverse-neighbor construction, and complete scoring work. Provide separate CPU, disk, host/GPU-memory, and GPU-stage forecasts. A future calibration-only cost pilot must fit the cap before quality work. Alternatively bound the teacher panel and narrow its claim; do not remove the full-reference neural utility score. |
| **R3** | **Medium — mechanism attribution / comparison** | The intervention is mainly graph-derived auxiliary supervision, and the ambitious mixer folds into an affine layer. Replacing predicted fields by their mean tests dependence on those channels, not whether the graph-derived part supplied the benefit. The jointly trained head can carry useful nonteacher residuals. C1's 128-probe bank is also unspecified and differs from S's 32-probe input bank. | Explicitly label the primary estimand as the complete spectral-target recipe versus a declared raw-target recipe. Freeze C1's exact probes/normalization and ensure the common 32 probes are visible in the audit. Retain C0 and the incumbent as different controls. Label mean replacement as a channel-necessity diagnostic. If claiming actual spectral-field mediation, add a bounded teacher-versus-prediction/residual or detached-field comparison with its extra training charged, or leave that claim unresolved. A pure operator-effect claim needs a same-probe control; it is not automatically established by equal head widths. |
| **R4** | **Medium — unresolved target information / stability** | Channel count and graph-gauge invariance do not imply positional information. Disconnected zero modes, probe-null directions, PCA/prototype fitting, and per-channel scaling can dominate the dictionary. “Variance floor” is not yet a reproducible rule. The complete-graph example shows exact rank stagnation without numerical error. | Freeze probe fitting, scales/clipping, target standardization/floor, and β selection before map outcomes. Report component/isolated-node mass, stationary-mode fraction, raw versus standardized covariance/effective rank, per-band signal and approximation error, and source ordering on the declared panel. Condition gauge claims on frozen probes. A poor direct-field ranking can reject use as a standalone metric; it does not alone reject a useful auxiliary loss unless the matched decoder/map test also fails. |
| **R5** | **Medium — ambitious atlas implementation / invalid comparison risk** | The named-chart contract is plausible, but center fitting, overlap eligibility, frame construction, local pair sampling, and training/freeze order are incomplete. If the field network changes after fitting centers or root frames, routing/frame state no longer has the declared meaning. Root-window versus local-window comparisons must use identical memberships and the same root geometry. | Write a staged freeze procedure and a numerical chart recipe: code checkpoint, center fit, owner/overlap rule, frame/scale construction, local sampling, endpoint policy, and any agreement intervention. Fix routing and root weights during the comparison, or declare retraining as a separate intervention. Report cross-boundary source coverage and local distortion separately at matched mean/p95 payload. Keep the 512-channel/chart branch deferred until the minimal target contrast warrants it and its own costs are admitted. |
| **R6** | **Low — population-transfer interpretation** | The same-index perturbation bound and exact F persistence say nothing about equivalence to a jointly augmented population. The symmetric-augmentation witness establishes a real mismatch even with exact arithmetic. The planned 1M→4M reference ladder tests crowding with a fixed model, not changed-support operator consistency or unseen-topology robustness. | Carry the distinction into the revised claims and result schema: frozen-map density utility, attachment fidelity, and population/operator shift are separate questions. Keep the planned current/original-target density comparisons. State that bridge/rare-support generalization remains empirical and that a T graph refit cannot rescue an F score. No costly new corpus graph rebuild is requested to close this scope correction. |

## Minimum discriminating future test

First close R1/R2 in the recipe and cost ledger, using the existing synthetic fixtures for mathematical qualification. Then perform the bounded native-field audit on a prospectively declared panel: raw probes, spectral fields, actual-rule reattachment, and genuinely independent insertions, with source truth and role distinctions intact. Include both unstandardized and standardized bands. This step distinguishes a formula error, attachment shift, probe loss, and target-geometry failure before blaming the student.

The smallest useful GPU contrast is the proposed **identical minimal 3D network with S versus fully specified C1**, common support/initialization/successful-update schedule and auxiliary coverage, in each source. C0 remains helpful within the proposed six-fit screen, and the unchanged native model remains the incumbent-utility context. The primary statement should be “this graph-derived auxiliary target recipe improves the frozen 3D map over this raw-target recipe.” That is scientifically useful and falsifiable without pretending the model has acquired an operator-layer architectural advantage.

Retain the submitted full six-budget profile and harm margins, code-fit tails and rank, collisions, and complete F placement cost. Treat channel-mean replacement only as a dependence test. If S wins while code matching is weak or the bypass supplies the distinctions, report an auxiliary regularization result and keep mediation unresolved. If the precise contrast excludes the planned useful effect at adequate common work, stop this dictionary. If fitting is still improving or intervals are broad, the short run is inconclusive; neither result rejects the spectral family.

Do not automatically spend the four-hour follow-up on simultaneous changes in probe count, bands, mixing, decoder, and charts. Choose the next question from the screen: more common-horizon work if optimization is unresolved; attachment/teacher-versus-student diagnosis if the target is good but unseen prediction fails; a frozen-code routing comparison if the benefit is coarse only. The proposed ambitious bundle is admissible as a newly named combined intervention, not as isolated confirmation of the minimal mechanism.

A live evidence update should be incorporated in the revision without altering the frozen original: the [batch2 report](../../../basemap-universality-capacity/batch2/report.md), updated at 03:22:30 UTC after submission, now contains OpenAlex native-3D results at both registered horizons. Its full-horizon clean1M B15 change is +2.075 pp [1.851, 2.318]. The original proposal accurately labeled that result pending as of its reading time; this is a freshness update, not a citation failure. Use the completed native-3D context prospectively and preserve all population/work distinctions.

## Coordinator handoff

**Strongest surviving insight:** smooth responses to shared geometric probes give globally compatible training labels without arbitrary graph eigenvector gauges, while allowing a compact, independently evaluated F student. The one-way heat formula is correct and useful as an explicitly scoped teacher.

**Most serious objection:** exact-row replay can hide a large train/query attachment mismatch; the actual query rule and the complete teacher diagnostic cost must be fixed before interpreting or admitting the experiment.

**Minimum next test:** cost-qualified actual-rule field audit followed by identical minimal S/C1 3D fits, with the existing C0/incumbent context, direct full-reference source truth, and scoped code-use diagnostics.

**Budget:** a conditional 2-hour screen plus at most 4 additional GPU-stage hours is compatible with a 48-hour aggregate portfolio only as a coordinator-selected allocation. No execution is authorized here. CPU/search/storage accounting and deeper-stage scope still need repair; no replication, full-catalog universality, or operator-transfer claim is supported by that six-hour envelope.
