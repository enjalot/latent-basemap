# P4: learn the code and the displayed residual together

**Independent round-one submission, 2026-10-30. Proposed, not admitted.** No other architecture researcher's draft was read. No GPU, training, corpus projection, source-neighbor rebuild, or protected numerical role was used. Supporting artifacts: [mathematics](math.md), [primary sources](sources.md), [small algebraic checks](cpu-checks.json).

The proposal is a **shared continuous coordinate decoder over a jointly learned 32D residual bottleneck**, attached to a frozen existing overview. The first version is a small add-on to the current network: a trainable encoder reads its frozen neck features plus a direct source-input skip, and a FiLM decoder produces bounded 2D/3D displacements. Source relations supervise the actual displayed coordinates, with a small separately ablated source-geometric loss on the hidden code. A more ambitious version learns a separate 64D source encoder and uses a low-rank hypernetwork to condition one decoder on named windows.

The causal claim is narrow: allowing displayed-neighborhood gradients to change the code can allocate hidden information to directions that the low-dimensional decoder actually uses. This differs from improving a frozen retrieval code and regressing coordinates afterward. It also differs from averaging independent local teacher frames. It does **not** remove the dimensional obstruction, guarantee faithful interpolation, or fix a window that excludes true neighbors.

The strongest simpler explanation is that direct source supervision and more unique training support do all the work; an ordinary source-input residual MLP could match this model. That control is mandatory before attributing any benefit to a geometric bottleneck or continuous conditioning.

## What the latest evidence permits

The shared brief, repository AGENTS.md, goal amendment, hierarchy plan, required evaluation guides, current model/trainer, and the listed dated reports were read directly. The following is the evidence snapshot used for this submission; active batch-2 reports can change afterward.

| Observation | Consequence for this proposal |
|---|---|
| Design Space round 2's coordinate students get within 1.04–1.30% of their constrained coordinate-error floors; even the exact optima have poor source recovery. | No coordinate-regression success criterion. The primary objective and evaluation inspect the produced display against source truth. |
| The larger frozen-code decoder improved coordinate MSE by about 14% without useful tight geometry; the source-input decoder control also failed. | Neither hidden width nor raw-source access is enough. The new contrast changes joint training and direct display supervision; its matched source-input residual control must receive the same targets/work. |
| 47.21M-parameter MONET's largest exact collision group contains 307 distinct inputs, with an all-zero final up.ReLU. | The new trainable path has no terminal hard rectifier and receives raw x through a linear skip. Frozen overview failures remain at s=0; correction at s>0 is a hypothesis. Leaky activations do not prove absence of other collapse. |
| Native small-body A4M 3D improves MONET clean1M primary B15 by 3.237 pp [2.871,3.615] at 650,874 updates. | Use native 3D as a serious baseline, not a cheap projection of a better high-D code. Each output dimension has its own experiment identity. |
| The batch-2 report updated 02:40:24 UTC now includes MONET **69,722,800 clean** references: small 2D→3D B250 5.833%→9.681%, and zero-B15 94.336%→86.719%. It does not yet list full 92.7M-serving 3D or an OpenAlex 3D outcome. | The clean full-density gain is completed evidence; serving full-density and OpenAlex 3D remain unreported in this snapshot. The 3D gain still leaves fine detail weak. Do not confuse these small-body baselines with the earlier medium 62.819%→6.725% clean B250 density result. |
| The Oct-30 bounded OpenAlex fitted-window diagnostic gives d−1-kernel t-SNE 75.5% B15 in 32D versus 32.0% in 2D on 1,500-point subsets; the tested UMAP barely uses added dimensions. | Hidden geometry and objective choice are plausible mechanisms, but these fitted panels neither validate neural insertion nor prove that 2D cannot improve. Hold the output kernel fixed in the architecture screen. |
| Batch-2 source-tree windows have roughly 50–53% full-source coverage at 65,536 references, although local geometry improves versus restricted root anchors. Overview-derived windows have better coverage in the tested atlas. | Freeze an overview-based window policy, report unchanged-coordinate filtering, and separate exclusion from distortion. Do not count filtering as a decoder improvement. |
| The separately read native3D-detail report now has MONET 65,536-unseen-reference 3D−2D gains: +6.053 pp B15 for the root and +3.626 pp for the local window, with matched coverage. Its OpenAlex profiles and overview-partition chart quality remain pending. | Local 3D is an existing positive comparator under anchor interpolation, not a P4 prediction or a neural generalization result. Its fitted and unseen rows remain separate. |
| The initial scale-sharing study supervised only 33,766 distinct rows, despite millions of events and a million-reference test. | At least 1M distinct eligible training rows are targeted for the screen, with actual positive endpoint coverage and per-state counts reported. The 1M screen remains below the older 2M promotion floor. |

Relevant local records: [goal amendment](../../../basemap-universality-capacity/goal-alignment-2026-10-29.md), [batch-2 report](../../../basemap-universality-capacity/batch2/report.md), [atlas](../../../basemap-universality-capacity/batch2/hierarchy-atlas-report.md), [window ceiling](../../../basemap-universality-capacity/batch2/hierarchy-window-report.md), [seams](../../../basemap-universality-capacity/batch2/seam-report.md), [insertion cost](../../../basemap-universality-capacity/batch2/insertion-performance.md), [native 3D detail](../../../basemap-universality-capacity/batch2/native3d-detail.md), [overview charts](../../../basemap-universality-capacity/batch2/overview-charts.md), [round-2 teacher evidence](../../../basemap-design-space/round2/report.md), [depth review](../../../basemap-design-space/depth-review.md). All paths resolve within latent-labs.

## Serving contract and why this is a distinct architecture

**Inputs.** Canonical x has width 768: OpenAlex DenseOn or MONET DINO PCA768 under the existing frozen normalization/PCA contract. Encoder/PCA population exposure is inherited. A basemap-heldout record is not claimed to be unseen to those upstream stages.

**Minimum, contract F.** `encode(x)` returns parent coordinates y0 and a 32D residual code z. `decode(y0,z,view_id)` returns d-dimensional display coordinates for an immutable state (s,c=0,r=r0). A fixed named scale gives a pointwise map. The reference population, batch membership, batch order, and insertion history are absent from the formula. Evaluating s=0 returns the old overview exactly. Every reference is eligible for the primary global-map comparison.

**Window extension, contract A.** `route(x)` uses the frozen parent coordinates and a training-defined spatial tree. `decode(...,window_id)` looks up the window's immutable center, radius, overlap rule, and scale, then applies the same decoder. One state is shared by the query and all references in that view. No chart is centered on the current query, and a reference does not choose its own different state while being compared to that query. A point can have different stable locations in different named windows; those are separate frames/views, not one global Euclidean retrieval metric.

The model has neither a learned expert per cell nor attention over stored training exemplars. Its state dependence is a small continuous vector passed through shared weights. The router selects a view, not an independent network. There is no source-anchor lookup at placement time, no retrieval-code search used to define coordinates, and no arrival-batch optimization. Candidate fetching from already placed records remains a separate viewer operation with its own cost.

For a versioned frozen model, all preprocessing, parent weights, new weights, length scales, state registry, and tree thresholds freeze. New named windows may be generated only under a declared versioned policy; the first scientific result covers the registered finite set, not arbitrary off-distribution windows. Mathematical pointwise independence still requires a qualified canonical floating-point implementation: batch-shaped GEMMs may change rounding. Require the existing exact canonical-batch/reorder/singleton/reload audit, and disclose padding or canonical batching if needed to meet it.

## Minimal implementation M1: 32D code, one modulated residual block

Use the existing small parent of approximately 3.55M parameters. Export both its unchanged d-dimensional output and the 768D neck after the residual blocks and before the final up-projection/ReLU. Keep the parent entirely frozen and in evaluation mode.

| Tensor or operation | Shape per batch B | Learned? |
|---|---|---|
| Canonical input | X: B×768 | Frozen preprocessing |
| Existing parent neck/output | H: B×768, Y0: B×d | Frozen |
| Adapter hidden | V=LeakyReLU(H Bᵀ+b): B×256 | B:256×768, b:256 |
| Residual code | Z=V Aᵀ+a+X Uᵀ: B×32 | A:32×256, U:32×768, a:32 |
| Decoder start | H0=LeakyReLU(Z W_inᵀ+b_in): B×256 | W_in:256×32 |
| State generator | q=(s,c,log r): d+2 →64→512 | Shared MLP; once per state |
| Modulation | gamma=1+.25 tanh(g), beta=.25 tanh(b) | 256 gains and 256 biases |
| Decoder block | H1=H0+W_h LeakyReLU(gamma⊙H0+beta)+b_h | W_h:256×256 |
| Residual readout | T=H1 W_outᵀ+b_out: B×d | W_out:d×256 |
| Global-frame output | Y=Y0+s r rho tanh(T)/sqrt(d) | rho frozen scalar |

Use leaky slope .1, no BatchNorm, no dropout, no final hard ReLU, and a small nonzero readout initialization. rho=1 is an initial planning value; r0 is the parent RMS radius computed on training-only calibration support before new outcomes. Fix these in the actual registration. The tanh cap is a deliberate locality bias, not a theorem that this displacement is sufficient. Log saturation rates and the fraction of examples at the cap.

```python
def encode(x):                              # x [B,768]
    y0, neck = frozen_parent.forward_with_neck(x)
    v = leaky(adapter(neck), slope=.1)      # [B,256]
    z = code(v) + source_skip(x)            # [B,32], no output activation
    return y0, z

def decode(y0, z, state):
    s, c, radius = state.scale, state.center, state.radius
    g, b = state_net(concat(s, c, log(radius))).split(256)
    gamma, beta = 1 + .25*tanh(g), .25*tanh(b)
    h = leaky(in_layer(z), slope=.1)
    h = h + block(leaky(gamma*h + beta, slope=.1))
    delta = rho / sqrt(d) * tanh(out_layer(h))
    return y0 + s * radius * delta

def train_event_batch(events, states):
    # Preserve repeated pair multiplicities; deduplicate only forward endpoints.
    x_unique, pair_inverse, target = materialize_existing_training_events(events)
    y0, z = encode(x_unique)
    display_loss = 0
    for state, selected_events in states:   # same total event budget across arms
        y = decode(y0, z, state)
        display_loss += event_bce(y, pair_inverse, target, selected_events)
    latent_loss = event_bce(z, pair_inverse, target, latent_events,
                            fixed_length_scale=latent_scale)
    loss = display_loss + .1 * latent_loss
    loss.backward()                         # parent receives no gradients
    optimizer.step()
```

The code and decoder are jointly trainable. This is **not** full finetuning of the inherited trunk. That distinction is intentional: M1 asks whether a cheap jointly learned residual geometry is enough while preserving the overview. M2 removes this restricted encoder as a possible explanation.

Continuous s is trained on a fixed mixture of atoms at .25/.5/1 and uniform values in [.05,1]; register their frequencies. Each state receives the same direct source relation target in the minimum. Accordingly s means deformation allowance, not a newly learned semantic hierarchy. Score intermediate scales prospectively, including unseen interpolation values. A static residual at s=1 with a simple external interpolation is the critical simpler scale baseline.

## Ambitious implementation M2: source encoder and shared window hypernetwork

Replace the small adapter with a separate trainable source encoder `768→1024→768→two residual 768 blocks→64`, plus a direct `768→64` linear skip. Use leaky preactivation residual blocks and a linear final code. Keep the original parent as the frozen overview/router. This makes the new 64D geometry independent of the inherited neck's information bottleneck while retaining stable parent placement.

Use a `64→256` decoder and three 256-wide residual blocks, with progressive C1 gates `a_l(s)=smoothstep(clip(3s-l,0,1))` for l=0,1,2. A shared state MLP outputs three sets of FiLM parameters and three 8-vectors alpha_l. Each block has a low-rank conditional correction

    W_l(q) h = W_l h + U_l diag(alpha_l(q)) V_l h,
    U_l:256×8, V_l:8×256.

Evaluate this factorization without materializing per-window dense matrices. Bound alpha with .25 tanh for the initial version. These are shared basis directions, not discrete routed experts. The context remains `(s,c,log r)`; there is no learned chart-ID embedding that can simply memorize each chart's layout.

The atlas branch freezes 16 training-defined overview windows and one overlap rule before dependent outcomes. Train on source edges and negatives at those windows plus a global-view reservoir. All coordinates in an event use the same state. Preserve global source neighbors crossing boundaries in the truth and diagnose their exclusion; do not replace truth by local-neighbor lists. Record per-window unique positive endpoints, edge weights, negative distributions, and the extra training-information/work change from conditioning the sampler. Decode untrained intermediate parent/child states only for the registered transition diagnostic, not as a proven arbitrary zoom service.

The low-rank hypernetwork is conditional on M1 showing useful learnable residuals. FiLM already provides cheap modulation. Adding a full weight generator without a measured expressivity limitation would spend parameters without a mechanism test.

## Cost and state accounting

The following counts are exact for the stated layer shapes, including biases, from the tiny arithmetic script. MAC counts cover dense multiply-accumulates, excluding nonlinearities, transfers, pair loss, indexing, and source/PCA work. One MAC is counted as two FLOPs. Context generation is once per named view; caching its result is optional.

| Model | Frozen parent params | Trainable params | Total FP32 weights | Dense MAC/point including parent | Context MAC/view |
|---|---:|---:|---:|---:|---:|
| M1, d=2, k=32 | 3,545,346 | 338,018 | 15,533,456 B | 3,844,608 | 33,024 |
| M1, d=3, k=32 | 3,546,371 | 338,339 | 15,538,840 B | 3,845,888 | 33,088 |
| M2, d=3, k=64 | 3,546,371 | 3,183,067 | 26,917,752 B | 6,618,880 | 100,160 |

M1's forward arithmetic is roughly 9% above its frozen parent, not a measured latency ratio. M2 includes two source paths and is roughly 1.87× the parent arithmetic. Training can reuse unique endpoint forwards within a batch. It must not silently treat cached frozen features as free: a 1M×768 FP32 neck cache would be 3.072 GB. The proposed implementation recomputes the parent on the fly; a cache is a separately costed alternative.

Adam's parameters/gradients/two moments require about 5.41 MB for M1's trainable path or 50.93 MB for M2, before activation memory, parent weights, graph/events, or mixed-precision copies. Backprop through the parent is absent. Runtime must measure actual peak memory rather than infer it from this small state term.

Inference on B points is O(B(P_parent+P_encoder+P_decoder)) arithmetic and O(B×maximum width) activations. If z/y0 are cached after freezing, each additional view requires only the shared decoder: M1 approximately 74.5K MAC/point, M2 approximately 226K. Cache state is 128 MB per million 32D codes or 256 MB for 64D codes, plus 8/12 MB of parent coordinates. Persistent native d-dimensional coordinates cost 4dN bytes **per saved view**. None of these caches is required to place one new point; repeated-view service may need them for acceptable latency.

A 16-window state registry/tree is kilobytes, plus IDs and halo metadata; precomputed M1 FiLM vectors add 2,048 bytes per window, M2 adds 6,240. Candidate indexes, repeated overlap records, loaded row payloads, and output coordinate caches are separate state. MONET's inherited 1536→768 FP32 PCA matrix is approximately 4.72 MB plus centering/normalization metadata. Existing encoder compute and vector storage remain inherited, not zero-cost. End-to-end timing must include source preparation/PCA, parent, new encoder, state selection, decoder, transfers, and candidate loading when claimed.

For auxiliary-coordinate diagnostics, 1M rows with a 32D U table and three 3D Y tables occupy 164 MB just for values, about 656 MB with FP32 parameters/gradients/Adam moments. At 4M this is 2.624 GB before any graph/model memory. Therefore use a bounded 65,536-row training-only panel first: about 10.75 MB values or 43 MB optimizer-inclusive. These tables are training-only and are discarded for serving. No claim of a cheap all-pairs solve is made.

## Why this might work, and where it still fails

The core mathematical object is the decoder-induced metric `J_Dᵀ J_D`. Its rank remains at most d. Joint training can rotate/reorganize the code so that the source relationships needed in a particular display survive that rank restriction. A frozen retrieval code can place important variation in directions invisible to the readout. The actual chain-rule path, a conditional approximation/margin bound, and seven counterexamples are given in [math.md](math.md).

The frozen parent isolates coarse/detail interference exactly: every new parameter has zero derivative on the s=0 output. Conditional residual features then provide different computations at different s/windows without loading different expert networks. This does not prevent detail states from competing in shared weights or latent supervision from hurting display quality. Log their gradient dot products and norm ratios; a conflict intervention is justified only if those diagnostics and the lambda=0 comparison implicate the auxiliary code objective.

The initial two-term objective is deliberate. No reconstruction, teacher-coordinate, density, seam-agreement, graph-diffusion, or adversarial loss is added. Each would change what is optimized and complicate attribution. Broad structure is protected at the overview by the frozen path and measured at detail views, where losses are possible. Smoothness comes from the function and bounded displacement, but good neighborhood transitions still require measurement.

The global teacher-frame inconsistency is removed as an input to the problem: there are no independent local coordinate targets. The model learns one consistent function per named state from source relations. This cannot make contradictory 2D distance constraints satisfiable. The model can still learn bad folds, distort large regions, memorize the training pairs, or ignore its code. A low coordinate error or good hidden-code score never becomes the decision rule.

A deeper auxiliary-coordinate branch adapts MAC: jointly optimize global row-indexed latent/display tables with penalties tying them back to the encoder/decoder, alternating those coordinates with the network. It is a learnability diagnostic, not another teacher-distillation prescription. One coordinate per row per named state avoids accidental duplicate-frame targets. If free display coordinates improve source quality while the network does not, approximation/optimization is implicated; if both improve only loss, surrogate mismatch is implicated. Full constraints, costs, and convergence caveats are in the mathematics note.

The output kernel is a major competing explanation. The recent fitted-window d−1 result justifies a separate kernel control, but mixing it into the first architecture comparison would make a positive result uninterpretable. Similarly, M1's activation choice could explain a gain. A source-input residual MLP with the same leaky activations, movement cap, pairs, and source-display objective is essential. The local trainer explicitly distinguishes historical `legacy_lp` from standard `umap` and generalized Cauchy kernels; the future registration must bind the actual retained parent recipe and reuse that kernel across all new arms. The radial derivation in the math note concerns standard `umap`, not an assertion about every retained checkpoint.

## Future experiment card: 2.5 hours first, 5 hours only if selected

**Status:** proposed_not_admitted. These times are forecasts to be calibrated, not measurements or reservations. The overall program has 48 GPU-stage hours shared across eight tracks. P4 requests at most 2.5 hours for its initial screen and, if selected for deeper work, 5 additional hours. It does not assume every track gets both stages. One feasible portfolio pattern is bounded screens followed by a small number of 3–6-hour deeper comparisons and shared evaluation; the coordinator owns that allocation.

**Primary question.** With the same parent, source events, code start, and decoder, does letting source-display gradients update a 32D code improve unseen display geometry more than keeping that code fixed?

**Population/exposure.** Reuse authorized stream-A training rows, calibration/development families, source graph, and exclusion rules. Target 1M distinct rows receiving new residual supervision for the screen, with anchor cycling so every eligible support row receives positive supervision where graph degree permits. The retained A4M parent has already trained on 4M rows: if the residual support is its subset, the system's total basemap-training support union is still 4M. This is not a 1M-trained system. Report the inherited parent graph/work, exceptions, actual families, endpoint uniqueness, per-state counts, and exposure histogram. No new external graph or corpus is needed. Evaluate 4,096 existing exposed development queries against 65,536 and 262,144 clean references first; existing exact truth may be reused only with exact ID/metric hashes. Add clean1M after a measured projection/scoring forecast. Training, fitted-query, and unseen-query panels remain separate. No confirmation or reserve opens.

**Initial arms.** The parent is a retained baseline with zero new fit cost but nonzero inherited training cost. Use d=3 MONET first because a matched successful native baseline already exists. If a cost-qualified OpenAlex 3D parent is not yet completed, cross-space confirmation starts with retained native 2D and is labeled a separate dimension/source cell.

| Arm | Intervention | What it controls |
|---|---|---|
| J: joint M1 | Code and continuous decoder learn from display pairs; lambda=.1 | Candidate mechanism |
| F: frozen code | Same initial code, decoder, states, pair stream, latent pretraining; block all code updates in the display stage | Whether display-aware code adaptation is necessary |
| S: static direct residual | Same code/activation/cap and direct relation objective, no state-conditioned features; external s interpolation | Whether ordinary residual geometry explains any continuous-decoder benefit |
| R: source-input residual | Parameter/work-matched leaky MLP with the same display states/targets/cap; display bypasses its auxiliary 32D head | Whether direct source supervision and extra head capacity explain the result |

Concrete d=3 controls: R uses `768→278`, one modulated `278→278` residual block, and `278→3` display readout. A separate `278→32` auxiliary head gets the same latent relation loss, but display computation does not pass through that 32D head. Its state generator is `5→64→556`. This has 337,633 trainable parameters, within 0.21% of J's 338,339; disclose the small arithmetic difference and measure equal-event and matched-time profiles rather than claiming exact work equality. S keeps J's encoder/readout and replaces the state generator by a state-independent `256→64→256` residual feature block, giving 337,763 trainable parameters. These avoid inert dummy parameters as a capacity match. F has the same resident model as J but fewer updated parameters; report its smaller backward cost.

For J/F/S, create one common training-only latent warm start using the same 1M support and L_latent alone, count it once as shared production and in each arm's inherited information. R needs its own equal-event latent warm start because its parameterization differs; charge that extra producer. Branch before any display outcomes. F removes subsequent latent updates as well, so the J−F contrast identifies **joint adaptation versus a fixed pretrained representation**, not the display gradient alone. To isolate that path more tightly if J wins, the deeper stage adds a code-updating control with display gradients stopped but the same continuing latent objective. Do not overstate the initial contrast.

A total successful-update horizon of 161,551 for each screen arm, with checkpoints around 80,000 and 161,551, is a planning target. Allocate a fixed total number of pair events per update across states, instead of multiplying supervision by the number of states. J/F/S/R share event identities where the intervention allows, and adaptive negatives are frozen/replayed for the causal screen; all replacement policies need explicit identities. Account for forward endpoints, backward endpoints, unique rows, latent events, and context generation. Prefixes keep the parent campaign's long-schedule interpretation; they are not declared converged.

**Screen budget:** up to .25 h for the shared J/F/S warm-start, R's separate warm-start, and qualification; 4×.40 h arm fit/projection bounds; .45 h exact profiles and invariance checks; .20 h failure allowance = **2.50 GPU-stage h**. The actual adapter is much smaller than the parent, but on-the-fly frozen-parent forwards and source reads still dominate. A short cost-only calibration must confirm these bounds before a scientific run. If the pair-complete roster does not fit, reduce optional scoring tiers or omit a declared control with an unresolved attribution; do not quietly replace the 1M support with a tiny codebook. CPU graph/score work is separately capped prospectively, initially 12 core hours; a full density ladder will require a larger shared CPU forecast.

**Mechanism criteria, prospectively finalized.** Joint versus fixed code is assessed by source-display relational validation and displayed source15 recovery on the same population, with a planning useful B15 margin of .5 pp and a 10% relation-error reduction. Lower latent error alone fails the intended mechanism. For scale conditioning, require improvement beyond S at the detailed endpoint or a better detail/transition tradeoff at equal endpoint quality, with all intermediate states shown. This is not a promotion gate.

**Deeper stage, cap 5 h:** choose one explanation from the screen, not a full factorial sweep. The preferred positive-result route is a common 323,102-or-650,874-update comparison of J, the display-gradient-stopped continuing-code control, and R on the other existing source/dimension, with a 2M or 4M support target if its measured complete cost fits. Plan 3×1.15 h fit/projection, .65 h qualification/exact scoring, .40 h transition/window controls, .50 h failure/diagnostic allowance = 5.00 h. If new source reads or M2 require more, admit fewer complete contrasts and mark the omitted questions unresolved. A 4M full-horizon M2 pair may instead consume the whole deeper allocation; it is an alternative, not an added promise.

The alternate negative-result route is one bounded 65,536-row auxiliary-coordinate diagnostic plus matched R: does direct free geometry contain useful source relationships that the network cannot realize, or is the objective itself unhelpful? It is training-panel evidence with a different optimization contract. Never call a cheap negative screen a rejection of all multiscale decoders.

**Required controls not all promised inside the screen.** The deeper branch selects among lambda=0, the continuing-latent/display-gradient-stop control, independent per-scale heads at equal total decoder capacity, and M2's independent source encoder. An activation-only residual and unchanged-coordinate filtering are retained whenever the related branch is interpreted. A d−1 output-kernel comparison is separately registered and paired to the same architecture if shared portfolio work makes it affordable. Report missing controls as remaining alternative explanations.

## Evaluation and decision rules

Validity comes before mechanism: canonical preprocessing and IDs, family exclusions, graph/event identity, finite outputs, checkpoint reload, exact canonical-batch placement parity, state hashes, successful/attempted updates, and complete cost accounting. New failures receive new identities; no gate is relaxed to admit a result.

For every scored state retain B15/B250/B2000 and .01%/.1%/1% budgets with exact integer sizes and complete source/map cutoff ties. Show zero fractions, inverse-budget tails including unreachable targets, source-distance excess, natural and equal-region results, support-distance/boundary cohorts, collision counts for distinct inputs, density/occupancy, and native movement. RNX, trustworthiness, and continuity retain the fixed small panel and cannot stand in for full-corpus fidelity. Query-family uncertainty conditions on the fitted model; one support stream and fit seed are not robustness evidence.

For A, compare whole parent, unchanged-coordinate filtering, shared-decoder global residual within that same window, and conditioned local residual with exactly the same membership. Report C, 1−C, R, C−R, undefined R/C at C=0, payload mean/p95, cross-boundary edges, and transition movement at fixed parent/child paths. No oracle source-selected window is a serving router. Since our placement has no anchor lookup, the batch-2 restricted-anchor control is a contextual comparator rather than a component of this architecture.

For density, freeze the same model and score the common clean1M→4M→16M→eligible MONET ladder only as shared portfolio cost permits. Recompute truth by tier while also following original1M targets. Preserve clean/serving eligibility and the distinct CPU-density versus primary precision paths. Native d=3 and d=2 scores must be kept separate; there is no high-D reranking in the display result.

A valid result can be a useful tradeoff if fine views improve and broad relationships weaken, provided the frozen overview remains available and the actual view/cost contract is explicit. Promotion is not assessed. Stop an unchanged recipe if both planned checkpoints exclude its useful effect with adequate exposure and valid controls, or if it is dominated on the registered quality/cost axes. If gradients or learning curves remain active but intervals are wide, report inconclusive or resource limited; a 48-hour portfolio cannot settle universal approximation, rare-region sufficiency, fit-seed robustness, and full-density utility simultaneously.

## Adversarial case and the next observation

The strongest case against P4 is straightforward. A 32D intermediate is another bottleneck placed in front of the same 2D/3D crowding problem; FiLM and hypernetworks merely parameterize multiple poor maps more compactly. The fixed parent and movement cap can prevent needed rearrangement. Direct source pair losses can improve themselves without improving full-population ranks. A source-input residual MLP trained longer on a million distinct rows may achieve everything this proposal does. Smooth chart transitions can even pass through a collapsed map, and a frozen bad router remains bad.

The next discriminating observation is therefore **J versus F versus R under the same direct display objective and full-source evaluation**. If J improves hidden geometry but neither displayed validation nor unseen source recovery, the central claim fails at this tested depth. If R matches it, retain the simpler residual map. If J wins but only on fitted rows, investigate support and generalization before spending on hypernetworks. Only a demonstrated residual geometry that survives unseen insertion and matched filtering justifies the named-window extension.
