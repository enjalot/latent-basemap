# P2 — Attention to fixed anchors, with a per-point relational bottleneck

**Independent first submission. Status: proposed, not admitted.** Evidence boundary: 2026-10-30 02:57 UTC, reading batch2's 02:54:53 UTC report. No GPU work, model loading, corpus projection, source-neighbor rebuilding or protected-role inspection occurred. All new artifacts are in this track. This proposal has not read another researcher's draft.

The strongest candidate is a small network that builds **one point's relations to fixed learned anchors**, processes those relations through an eight-slot attention bottleneck, and returns a persistent 3D overview plus optional frozen named-chart coordinates. Its claim is an efficiency hypothesis: structured relation processing might learn useful coarse geometry and chart coordinates more economically than an MLP. It has no known expressive advantage over a sufficiently capable MLP on the same features.

The minimal fixed-key/value alternative is worth specifying but should receive little experimental budget: it is exactly a factored linear–softmax–linear layer and a weighted Gaussian RBF smoother. A nominal “attention gain” explained by this simpler model would count as a useful kernel/bypass result, not evidence for a special attention mechanism. The derivations, explicit counterexamples and parameter counts are in [math.md](math.md); eight primary papers and official implementations are recorded in [sources.md](sources.md).

## 1. What the new architecture is trying to change

The evidence separates four problems:

- **Approximation/optimization:** the large MONET final ReLU erased all features for a 307-record group of distinct inputs. A path from x directly to a code can bypass that specific bottleneck. A SiLU or residual-MLP bypass may suffice; attention does not earn credit merely by changing activations.
- **Coarse representation:** a directly supervised 32D code can organize a router before the final 3D projection. The proposed code is used in a nonlinear display decoder and in frozen chart assignment. Improving only code-space retrieval would remain a diagnostic result.
- **Reusable local geometry:** named chart outputs admit different local coordinates for the same point, avoiding a forced average of incompatible teacher frames. Direct source-relation supervision replaces teacher-coordinate regression. This changes a causal assumption of the earlier residual-expert/teacher recipes.
- **Final-space competition:** every single 3D output still has the usual crowding constraints. A router can reduce the candidate population only by changing the view contract and possibly excluding true neighbors. Neither attention nor hidden width removes this tradeoff.

The proposal targets F and A contracts. It contains no T arrival optimization. Training may use existing source graphs; serving cannot read neighboring corpus embeddings, update latent memory, recenter a batch, or optimize the arriving points.

## 2. Attention forms considered and disposition

| Form | What actually depends on x? | Serving dependence and cost | Decision |
|---|---|---|---|
| One query to fixed learned K,V | Attention weights; keys/values are parameters | O(mk+mr) arithmetic; O(m(k+r)) state | Minimal candidate and exact kernel control. No unique attention claim. |
| Several heads to fixed K,V | Several affinity systems, followed by mixing | Linear growth with heads; can still be compiled to parallel softmax feature banks | Only add heads after a one-head failure is attributable to competing relation types. No initial head-count sweep. |
| Self-attention among only fixed trained memory tokens, then query readout | The final readout alone | Memory-only processing can be precomputed at export | Do not charge fixed-token self-attention as a necessary online relational mechanism. Compare against its compiled K,V. |
| Set Transformer/Perceiver over a frozen training-support set, frozen latent export | Decoder query; encoded support memory fixed after export | O(nm) offline encoding plus O(m) query read; all support exposure disclosed | Valid F/A adaptation, but redundant with learned memory unless support encoding improves initialization/generalization. Deferred. |
| Set Transformer/Perceiver over arbitrary arrivals | Encoded memory and all output coordinates | Batch composition changes geometry, even if order-equivariant | Reject for this persistent-map claim. May be a separately named T diagnostic only. |
| Attention over query-time source neighbors | Retrieved keys/values and source search | Index/vector bytes and search dominate; approximate search can change geometry | Different A contract; existing insertion baseline supplies context. Not this proposed projector. |
| **Per-point anchor-relation tokens, latent cross/self attention** | Nonlinear relation tokens, their keys/values and latent summaries | O(Mc²+SMc+S²c) per point; fixed model state; no B² term | **Main architecture test**, compared with pooled and joint-MLP controls. |

Set Transformer equations (9)–(10), Perceiver §3.1 and Perceiver IO §3.2 help distinguish learned initial tokens from input-dependent latents. Their original set inputs are not automatically persistent basemaps. The adaptation above preserves their useful computational pattern while making the attended set belong to one record.

## 3. Minimal version: frozen memory residual map

Input is canonical x∈R^768: OpenAlex DenseOn768, or MONET after its frozen DINO1536→PCA768 preprocessing. A model only accepts its declared encoder/preprocessing fingerprint.

| Tensor | Shape per batch B | Meaning |
|---|---|---|
| h=G(x) | B×1024 | Existing small residual-bottleneck body without final output |
| q=linear(x) | B×64 | Direct input path, bypassing a dead final body activation |
| K, b, V | 128×64, 128, 128×32 | Learned fixed memory and logit biases |
| a=softmax(qKᵀ/τ+b) | B×128 | Soft weights over all fixed tokens |
| u=linear(h)+aV | B×32 | Internal code |
| y=MLP(u) | B×3 | Nonlinear decoder 32→128→3 |

All trainable state freezes at export. The minimal version supplies global coordinates only; a later frozen router can use u under the same atlas protocol. No key is replaced by a newly arriving record. Use one fixed temperature initially, registered from a training-only scale calibration; it must not be tuned on development B15.

Trainable parameters: **3,642,339**. FP32 model payload: **14,569,356 bytes (13.89 MiB)**. Leading arithmetic: **7.28 MFLOPs/point**, excluding nonlinearities/softmax. The low extra cost over the old 3.545M body is attractive, but the unchanged large body dominates cost. At inference, code and attention arrays need not be stored per corpus record.

Two controls are mandatory if this version is ever fitted: (i) exactly equivalent weighted-RBF/softmax implementation parity, which needs no extra scientific fit; (ii) a direct-input residual MLP with the same activation changes, 32D auxiliary objective, approximate parameter count and matching event stream. If the latter explains the gain, report an optimization/bypass improvement.

## 4. Main version: per-point relational bottleneck and named charts

The root model has a 768→256 stem, two width-256 residual blocks, and a 32D initial code with a direct x skip. For 64 learned anchor codes ck∈R^32, form an 81D relation token from signed differences, elementwise squared differences, total squared distance and a 16D anchor label. Initialize the anchor codes from 64 deterministic uniformly selected training IDs under the initial stem; then learn them as independent parameters. Record this initialization exposure and share IDs/tensors with controls. A shared 81→64→64 MLP maps those tokens to T(x)∈R^(64×64).

Eight learned initial slots cross-attend to these tokens, then undergo one latent self-attention block; two heads each have width 32. Flatten the 8×64 latent array and map it to p(x)∈R^32. A nonlinear decoder 32→128→3 supplies the overview. Residual connections and SiLU FFNs remain in the attention blocks. There is no activation after the final coordinate layer.

The chart decoder uses a requested immutable chart ID j∈{0,…,15}. Its 16D chart embedding concatenated with p(x) forms a 48D query, projected to width 64. This query cross-attends to **the same point's** eight latents and produces yj(x)∈R^3. One decoder is shared by all charts. The decoder does not attend to the displayed records.

```text
encode_one(x):
    h = stem(x)                              # [256]
    u0 = affine_h(h) + affine_x(x)            # [32]
    delta = u0[None, :] - anchor_codes        # [64,32]
    r = concat(delta, delta*delta,
               sum(delta*delta, axis=-1), anchor_labels)  # [64,81]
    tokens = token_mlp(r)                     # [64,64]
    z = cross_block(initial_latents, tokens)  # [8,64]
    z = self_block(z)                        # [8,64]
    p = affine(flatten(z))                   # [32]
    return p, z

place(x, chart_id=None):
    p, z = encode_one(frozen_preprocess(x))
    overview = root_decoder(p)               # [3]
    memberships = nearest_two(p, router_centers, tie_by_chart_id)
    if chart_id is None: return overview, memberships
    q = chart_query(concat(p, chart_embedding[chart_id]))  # [1,64]
    local = chart_output(chart_cross_block(q, z))         # [3]
    return overview, memberships, local, frozen_frame_id[chart_id]
```

The API may be vectorized across B, but every attention has batch shape B×heads×query_slots×key_slots. The attended axis is never B. A mathematical pointwise map is not automatically byte-identical across different BLAS/GPU kernels: export must qualify singleton, reorder, mixed-batch, fixed internal padding/chunk size and reload arithmetic. If that fails, use a canonical evaluated path or mark serving qualification blocked. Do not quietly replace exact parity with a tolerance.

**Frozen windows.** Train root/p first using display and internal source-relation losses. Freeze that encoder and root; cluster its training p codes into 16 fixed centers. Each record belongs to its nearest two centers. A query's default detail chart is its nearest center, with the full overview always available. The membership rule depends only on that record and frozen state. It does not rebalance based on the current corpus. Fit chart decoders on existing source relations whose endpoints share a chart, counting shared positives only once in aggregate. No unseen evaluation records enter clustering, chart fitting, temperature selection or frame alignment.

**Frames.** Local distances are meaningful only within the requested chart. Fit each chart's similarity transform to the fixed overview using training support, then freeze it. Keep both local coordinates and the displayed transform. Do not concatenate charts and claim a global Euclidean rank. A viewer can interpolate between the overview and a chart for a fixed member set, but quality and movement must be measured at t=0, .25, .5, .75, 1; smooth animation is not retained neighborhood structure.

**Higher-dimensional mechanism.** The code p receives its own source-pair loss; its distances determine windows before local projection. In a named chart, the full 8×64 activation array remains available to the decoder, so all fine placement need not pass through one 3D overview coordinate. The 512 latent entries are functions of u0∈R^32 and cannot restore information u0 discarded; they are a nonlinear expansion, not 512 independent source dimensions. Whether these activations encode useful geometry is an empirical question: code validation, routing coverage and chart ranking are separate measurements.

## 5. Learning and simpler explanations

The exact losses and gradients are in `math.md`. Display and 32D code use the same registered source-pair labels and kernel family initially. Set one common auxiliary multiplier by a frozen training-calibration gradient-norm rule applied to the reference MLP; use that identical numerical multiplier in every architecture control. Do not calibrate a different objective weight for each architecture. A no-auxiliary arm isolates the objective change. The recent fitted-window evidence that the tested UMAP barely used higher dimensions is a reason to measure this mechanism, not assume it works.

For a causal architecture comparison, use a common frozen pair-ID schedule. A candidate-dependent rank-negative sampler would otherwise give different models different negative relations. The initial choice is a registered, reproducible uniform-negative stream over the declared training support, with equal positive/negative counts and identical labels across arms. This changes the sampler relative to an adaptive-rank incumbent, so fresh MLP controls under this schedule are essential; inherited native models are descriptive context. Reconstruct events from counter-based seeds rather than retaining an enormous pair list. Preserve successful update counts, attempted/skipped steps and endpoint multiplicities. This is an architecture comparison within the shared new sampling recipe, not a claim to isolate attention from every part of the incumbent recipe.

Three non-attention explanations deserve strong controls:

1. **Kernel/bypass:** the minimal model's fixed attention is already a kernel smoother, and the direct x path alone can prevent a dead-body bottleneck.
2. **Shared nonlinear features:** a DeepSets-style mean of the same relation tokens plus a larger MLP may explain the full main-model benefit. Replace latent attention with this construction while matching parameters as closely as practical and reporting its lower arithmetic cost.
3. **Joint relation function:** feed the same 64 token vectors to a shared linear 64→8 compression, concatenate in immutable anchor-ID order, and use a joint MLP 512→64→128→64→512. Reshape the result to 8×64 and retain the same code projection and root/chart decoders. This removes attention while retaining learned interactions and the same downstream latent interface. Its compression is learned; no preselected token coordinates are discarded. It is not permutation-invariant to relabeling anchors, but anchor IDs are fixed model state. This control has **515,182 parameters**, 3.13% above the attention model, and substantially fewer FLOPs. A direct uncompressed concatenation MLP is a stronger but larger frontier alternative; the matched compressed control is not a theorem about all MLPs.

An ordinary residual MLP with identical auxiliary code and output decoder is also an essential contextual control. A concrete root-only control uses 768→480, one residual 480→64→480 block, p=affine480→32+affine768→32 and the common 32→128→3 decoder: **475,715 parameters**, versus **462,371** for the attention root alone. Use SiLU in both. The joint MLP root has 477,995 parameters and supplies the same latent interface for the later chart comparison; the plain MLP is not needed in that deeper atlas roster. In the small budget, the joint relation MLP is primary; the pooled control can be the bounded diagnostic if relational attention moves its mechanism but not utility. Match parameter count within 5% where possible; retain exact counts, active FLOPs and measured cost. Equal parameters and equal wall time are separate views, not interchangeable claims. The original 3.545M model supplies an incumbent frontier point, not a parameter-matched causal control for a 0.5M model.

## 6. Full state and compute account

| Item | Minimal F | Relational F/A |
|---|---:|---:|
| Trainable parameters, including chart decoder where present | 3,642,339 | 499,558 |
| FP32 weights | 13.89 MiB | 1.91 MiB |
| Root leading FLOPs/point | 7.28M | 4.064M |
| Root + one named chart | Not included | 4.253M |
| Two charts after root, shared decoder K,V | Not included | 4.311M |
| Router/frame state | None in minimal F | About 3 KiB plus metadata |
| Corpus source index at serving | None | None |
| Query-time corpus-neighbor lookup | None | None |

These exclude inherited preprocessing. For MONET, the FP32 1536×768 PCA matrix alone is 4.5 MiB, plus its mean and normalization state. Frozen encoder/PCA exposure is inherited; “unseen” means excluded from basemap training, not unseen to the upstream encoder or PCA.

The main model's materialized 64×64 relation tokens use 16 KiB/point. A batch of 1,024 uses 16 MiB for those tokens alone; backpropagation intermediates, QKV tensors, optimizer state and source-loader buffers are additional. The internal attention arrays scale linearly with independent points. There is no unrestricted B×B record interaction.

If a viewer caches a root coordinate and two 3D chart coordinates per record, FP32 coordinates use 36 bytes/record, versus 12 for root-only. Two uint8 chart IDs add two bytes, and a uint64 stable ID adds eight: **46 MB per million rows before indexes/containers**, versus 20 MB for root+ID. Storing only the overview and recomputing chart coordinates changes latency/source-input availability, so cannot be called a free saving. Region indexes, loaded-row payload, transfers and renderer work must be charged separately.

Construction costs include prototype initialization, model training, router clustering, chart supervision, training-only frame fits, export and qualification. End-to-end timings begin at the declared encoder output and include source normalization/PCA, model loading, root, routing and requested charts. Report warm/cold single-point and B=32,256,1024 times; separately report catalog placement throughput. No latency is inferred from FLOPs or a routing kernel alone.

## 7. Comparison with measured failure modes

| Existing observation | Changed assumption | What remains unresolved / falsifier |
|---|---|---|
| MONET 47.21M model has a 307-record exact collapse after final ReLU | Direct input code path; smooth residual blocks in the ambitious model | Equal-value/saturated attention can still collapse. Same-activation MLP fixing it would remove an attention-specific explanation. |
| Native small A4M 3D improves clean1M B15: MONET +3.237 pp, OpenAlex +2.075 pp at full work | Use 3D as initial display endpoint | This does not predict additional attention gains. Model, support and event-work controls are required. |
| Matched small MONET clean69.7M 3D B250 reaches 9.681%, B15 1.107%, zero-B15 86.719% | Optional named charts reduce the competing view | Full-source exclusions and absolute detail may still be poor. Root density gains must be measured separately from chart filtering. |
| Earlier medium MONET B250 62.819%→6.725% from clean1M→69.7M | No claim that hidden code prevents final-space competition | Keep this historical medium-2D comparison distinct from the newer small 2D/3D pair. |
| Fitted OpenAlex d−1 t-SNE windows improve greatly in 32D; tested UMAP scarcely does | Independently supervise/inspect the code and route with it | Fitted transductive evidence is not neural unseen evidence or a 2D impossibility theorem. Auxiliary code may fail under the chosen kernel. |
| Teacher-coordinate students approach error floors but preserve poor source neighborhoods | Direct relation losses, named outputs, no average teacher coordinate target | Bad source-pair surrogates or insufficient chart support can still fail. Fitted relation error alone is insufficient. |
| Frozen atlas local geometry improves some metrics, but source-window coverage is around one half at 16 leaves | Learn code-based membership and preserve two memberships | Coverage may still cap recall. Existing overview routing already improves coverage with modest payload changes; an attention router must beat that context at a disclosed payload. |
| Existing atlas insertion stores 192 MiB support and takes roughly 106/171 ms warm singleton OpenAlex/MONET | Export learned model/codebook; no source-support search | This is a cost hypothesis. Tiny matrix operations, preprocessing and model startup can dominate. Only complete measured timings establish savings. |

All cited campaign scores are fixed-fit exploratory results with conditional query-family uncertainty. OpenAlex dense-global3D outcomes were absent at the evidence boundary; local-chart3D results remained pending. No claim is made about either missing result.

## 8. CPU checks completed

[cpu_checks.py](cpu_checks.py) and [cpu-results.json](cpu-results.json) contain a tiny pure-Python job with no fitting or corpus access. It ran at nice 19 with `CUDA_VISIBLE_DEVICES=''` and all specified thread variables equal to 1. It uses one process and small lists, well below the 512 MiB constraint. The first command found no `python` binary; `python3` completed immediately.

- Fixed attention and weighted Gaussian RBF outputs agree to 1.11e−16.
- The analytic attention gradient agrees with finite differences to 3.80e−11.
- Row-local outputs are exactly unchanged under query reorder and subset selection in this small implementation.
- Arrival self-attention moves an existing x=0 from 0.5 to 1.333… when another record is added.
- Unrepresented key directions and extremely sharp attention each produce exact synthetic coordinate collisions.

These checks establish algebra and failure constructions only. They do not demonstrate trained attention generalization or production numerical parity.

## 9. Future experiment cards within a 48-hour portfolio

**Requested share: at most 6 GPU-stage hours total: a 2-hour initial screen and a conditional 4-hour deeper comparison.** This is one eighth of the portfolio, not an additional allocation. All timings below are forecasts; a future cost-only pilot can reduce the roster before quality outcomes. The current research session executes none of it. CPU evaluation/construction is separately forecast at ≤40 core-hours and retained new artifacts ≤1 GiB, with scratch and existing free-space floors requiring admission.

### Initial screen — 2 GPU-stage hours, OpenAlex first

**Question:** Does query-dependent relation processing improve an unseen 3D map over the same relation features processed by an MLP, when both receive the same 32D auxiliary objective?

Use existing A1M training families, existing graph and exposed calibration/development roles. Preserve inherited PCA/encoder exposure and exclusion manifests. Support is 1M because a 33K-target student cannot answer this question. No new dataset or source graph is needed.

Four fresh arms, fixed initialization policy and common frozen pair schedule:

1. Relational attention, λ>0.
2. Joint relation MLP, λ>0; same 64 anchors/token features/code decoder and matched total parameters.
3. Plain residual MLP, λ>0; same input bypass, code width and output decoder, matched total parameters.
4. Relational attention, λ=0; objective-mechanism control.

The fixed-memory minimal model is not an extra compulsory fit: its exact kernel equivalence is already established. Add it only by replacing an arm prospectively if the coordinator prioritizes the cheap bypass question.

Use common successful-update checkpoints at 81,920 and 163,840 with the same full-schedule learning-rate definition. At 1,638 positive events/update this would be 134.2M and 268.4M repeated positive events; audit actual counts. Require reported distinct positive endpoints, negative endpoints, anchor use, per-region exposure and loss-weight mass. Target at least 90% of the 1M support receiving positive supervision, and at least 80% within every sufficiently populated frozen cohort. If not met, call support adequacy unresolved; do not infer a family negative from repeated exposure to a small subset.

Forecast: 0.15 h qualification/calibration, 1.20 h four short fits, 0.35 h projections and GPU profiles, 0.30 h overhead/failure allowance. These estimates are not measurements for this architecture. If the full planned prefixes cannot fit, run fewer preselected contrasts or label the screen resource-limited rather than pretending seconds-long fits satisfy it.

**Primary mechanism:** heldout 32D source-relation error improves by at least 10% relative to the joint MLP, while 3D source recovery establishes whether that relation improvement reaches the display. Attention entropy, anchor occupancy, latent singular values and gradient conflict are diagnostics, not success scores.

**Utility:** retain six budgets, zero and inverse-budget tails, false-neighbor severity, exact distinct-input collisions, source-region/support-distance cohorts and small-panel RNX/trustworthiness/continuity. Use the same 4,096 queries and clean1M references across arms; retain fitted and unseen panels separately. The planning useful B15 margin is +0.5 pp; register B250/B2000 harm allowances (proposed −1 pp each), zero-B15 harm (+1 pp) and supported-cohort losses before candidate outcomes. A mechanism gain without these utility profiles is insufficient.

### Deeper comparison — up to 4 additional GPU-stage hours

Proceed for a genuinely informative positive, an unresolved tradeoff, or one documented optimization ambiguity; do not auto-continue an unchanged dominated recipe. Select the attention/joint-MLP pair prospectively from the screen's rule, then compare both on OpenAlex and MONET at the common 650,874-update horizon if the refreshed forecast fits. Keep the initial prefixes and learning curves. This is four fit endpoints, reusing the completed OpenAlex prefixes where their optimizer schedule permits exact continuation; it is not four new replications.

Freeze the two root encoders, construct training-only 16-window routers and train the shared chart decoders with a matched bounded chart-event budget. Root-only projection and router coverage do not depend on chart success. For each resulting router, compare **root/all**, **root/same window**, and **chart/same window**, holding candidate membership fixed within the geometry contrast. Keep separate common-reference and fixed-original-target density profiles at 65,536→262,144→1M; add clean4M only after calibration cost admission. The 2D-overview partition from retained evidence is a contextual routing control with its own payload; use coverage–payload curves, not a claim that unequal loaded populations are matched.

Forecast: 2.70 h remaining/transfer root fits, 0.70 h chart fits, 0.40 h projection/profiles, 0.20 h qualification/failure reserve. If the measured bound cannot cover both spaces and charts, prioritize the primary global attention–MLP contrast in both spaces, then mark the atlas branch not tested. Do not reduce support or work after seeing a favorable metric. This budget does not promise a 69.7M projection of every arm, a full 2D×3D grid, a seed sweep or promotion.

For the atlas, report full-source `C`, `R_B`, `1−C` and `C−R_B`, per-window population, loaded-row p50/p95/p99, duplicated cache bytes, chart occupancy, boundary/interior recovery and source-edge exclusions. Require old-root immobility, exact insertion/order/reload qualification, root-to-chart displacement and same-point overlap disagreement in native and fixed displayed frames. Report transitions at intermediate t. A good chart conditional score with low full-source coverage remains a limited view.

### Interpretation and stopping

Validity, mechanism, utility and promotion get separate dispositions. Promotion is **not assessed** in this exploratory share: 1M support and exposed queries do not satisfy every existing benchmark/confirmation requirement. Query-family bootstrap intervals condition on fits, partitions and the reference population; one seed does not establish fit robustness. Do not select only a favorable checkpoint, source or B15 outcome.

Stop the tested unchanged variant for identity/inference failure, nonfinite behavior or convincing domination at both checkpoints. A negative short screen rejects only that intervention at that work. Allow at most one bounded pooled-token/optimizer diagnostic, funded inside the six hours, when it distinguishes an observed mechanism–utility discrepancy. Dense-population scalability, seed/draw variation and unexecuted chart cells remain unresolved if the portfolio ends first.

## 10. Strong adversarial case

The proposed “attention architecture” could be an expensive encoding of distances to a few prototypes. Its global output is still a pointwise function of a single 768D vector. The useful gain may come entirely from a direct skip, SiLU, an auxiliary code loss, training work or the named-chart contract. Fixed-anchor attention has an exact kernel description; relational attention merely composes learned pointwise functions. Prototype coverage of a million common examples does not imply coverage of rare unseen source directions. The training-only router might make clean charts by excluding hard boundary edges, and a lower code loss may pull against the 3D task. A shared chart decoder can still underfit incompatible local shape despite accepting a chart ID.

The cheapest decisive next comparison is therefore **relational attention versus a joint MLP on exactly the same relation tokens, with the same code/display losses and common pair stream**, retaining parameters, wall time and full-source quality. If that control matches the gain and is cheaper, choose it. If both beat the old model, the architecture-specific attention story is unsupported but the structured-code/chart story may remain useful. If only the 32D code improves, this has not achieved the requested map. If charts improve solely through filtering, report a serving tradeoff rather than new local geometry. Even a clear six-hour win would justify a bounded deeper or independent confirmation study, not a universal-map claim.
