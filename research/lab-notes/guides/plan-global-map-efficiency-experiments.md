# The next investment in efficient global maps

**Review: 2026-09-08, GSV. Status: research recommendations, not an authorized GPU queue.**

> **Superseded investment priorities (2026-09-11):** The [corrected tranche](../logs/process/2026-09-08_efficiency-tranche2-corrected.md) subsequently promoted grouped endpoint reuse and PCA768; corrected alternating optimization and the local residual pilots did not earn further investment. Cards006/007 replay also completed. Use the [September 11 literature reassessment](plan-parametric-umap-sharpening-20260911.md) for new experiments. The proposal below remains historical.

> **Results audit (2026-09-08):** All four pilots subsequently ran. The
> [follow-up review](../logs/process/2026-09-08_efficiency-followup-review.md)
> corrects their interpretation: A's alternating optimizer owned the wrong
> tensor; C's production grouping lacks the endpoint reuse behind its speed
> claim; B's all-cohort guard compared minima instead of matched cohort losses.
> D showed no useful gain. A small corrected tranche is recommended before
> spending the conditional scale budget. The proposal below remains the
> original decision contract.

The strongest opportunity is to change how we train a reusable map, while retaining the projection pipeline that already works. My highest-upside experiment is **alternating cheap coordinate optimization with neural fitting**. My highest-confidence diagnostic is **compressing the network inputs while preserving the original graph and evaluation truth**. A smaller engineering experiment can reduce repeated neural computation. For practical visualization, I would also test **local improvements inside a frozen global frame**.

These are hypotheses with spending limits. None has demonstrated a speedup on our champion. The research opportunity is an effective combination for our workloads; the underlying ideas have substantial prior art.

## What was reviewed

This review covered the basemap scale, training-recipe, teacher-distillation, capacity, sampling, stable-growth, encoder, multimodal, and image-demo threads; the SAE validation ledger and its implications for map interpretation; the existing literature index; and additional primary literature. An inventory indexed **318 saved summary files across 84 dataset families**. That is an index of available metadata, not a claim to have independently reproduced 318 experiments. Decisive receipts and the active sampler/loss were examined directly.

The reproducible [evidence record](../logs/process/2026-09-08_global-map-research-evidence.json) records receipt hashes, the run inventory, and a new CPU graph-agreement diagnostic. The [process log](../logs/process/2026-09-08_global-map-research-investment.md) describes scope and limitations. The September 6 [claims review](../logs/process/2026-09-06_claims-review.md) remains the correction of record for earlier mechanism and generalization claims.

## What the program has established

| Evidence | What it supports | What it does not establish |
| --- | --- | --- |
| Both 6M DINO heads projected 103,816,750 rows together in **633.8 seconds**, with **318 MiB peak PyTorch CUDA reservation** | Training a subset and streaming the corpus is already operationally useful | Total process VRAM is not just the PyTorch allocator; projection alone does not measure map quality |
| DINO 6M full / PCA768: own-truth v2 FFR **0.87323 / 0.87608**, held-out reception **0.8485 / 0.8512** | Both produce strong maps under their respective protocols | The PCA arm has not demonstrated superior preservation of original DINO geometry |
| Training wall: full **5.324 h**, PCA768 **4.924 h** | This PCA configuration saves about **7.5%** of recorded training time | Halving dimensions did not halve wall time |
| Full substrate is fp16; saved PCA768 substrate is fp32; each is **18.432 GB** | Precision/storage choices materially affect the residency argument | Current PCA storage does not halve input memory |
| Four scheduled text updates ended with mean original-point movement **1.664% of a fixed map radius** | A useful stable-update procedure exists for the tested chain | Arbitrary streams remain stable indefinitely; the final code gain gate also failed |
| A1 uses a common 250K MiniLM probe excluded from every audited training set | The program already has machinery for a meaningful cross-scale operational comparison | Its heads span recipe generations, so it is not a controlled law of training-set size |
| A 12M PCA DINO rung was actively training at the final inspection | Another scale result is already being purchased | There is no completed 12M quality result in this review |

The product case for parametric maps is **amortization, a reusable coordinate function, and controllable updates**. Fast cuVS/cuML layouts do not invalidate that case. They do require us to count graph construction, training, projection, storage, updates, and retrieval quality separately. A fast nonparametric layout followed by a reliable mapping is a serious competitor—and potentially a component of our own pipeline.

The completed cuML 4M fit took 418.7 seconds versus 12,479 seconds for the compared neural fit. Its evaluated transform was much less attractive operationally. That comparison motivates studying the mapping step; it does not identify how much error came from the original layout versus the out-of-sample transform.

## Corrections that change the next experiments

**PCA needs common truth.** A new CPU comparison sampled 20,000 identical rows from the two saved 6M training graphs. Mean overlap of their 15-neighbor lists was **89.2827%**; the 5th percentile was 73.33%. These are saved graph lists, so differences can include approximate-neighbor construction effects as well as compression. This is not a map score or an exact-search audit. Nevertheless, the two current arms are plainly not being judged against identical neighborhood targets.

**Teacher fitting has already been tried extensively.** At 2M, the short Huber teacher fit reached legacy FFR 0.3846 in 88.8 seconds; twice the fitting reached 0.4328 in 177.9 seconds. The corresponding stored v2 scores use a fuzzy-weight fallback, not the newer exact-neighbor instrument. Several graph fine-tunes then lost teacher quality. The width grid shows increasing capacity helps, but its largest 6.25M width, 6144, is still improving over 4096. Calling the largest tested width a saturation point, or extrapolating a universal width law from three rungs, overstates this evidence. Fixed update counts also do not cleanly isolate capacity from convergence.

**A familiar loss name is insufficient.** The live image pipeline uses binary, uniformly sampled positive edges. It does not train proportionally to the stored fuzzy weights. The active loss also includes rank-window correction, a capped negative loss, detached batch geometry for fog weighting, and normalization by total batch weight. A new optimizer must preserve these choices initially if it is intended to test computation rather than a different objective.

**Generic hard-negative and diversity proposals repeat old work.** Narrow rank windows collapsed a prior run; the default ParamRepulsor trial was poor. Inverse-density curation did not predict the best held-out registers. Existing plans already proposed grouped negatives and coarsening, and a coarsening prototype exists. Its coarse edges sum collapsed weights; that is not automatically a fuzzy probabilistic union. These branches need specific new controls, not another broad sweep.

**Recent mixture evidence is narrower than its verdict.** The MiniLM pilot records small changes on three base-register reception measures (absolute maximum 0.0041), alongside weak social reception and concentrated cells. Its two arms use their own reference populations; identical query IDs must also be checked. This does not yet prove absence of displacement under a fixed comparison. High concentration alone is not proof of pathological collapse.

## The common decision instrument

FFR is our local name for a neighborhood-retrieval measure, not a widely standardized metric name. In this program, v2 asks: **what fraction of a query's high-dimensional neighbors can be recovered by inspecting a budget of nearby map points?** For query q, source neighbors H_k(q), and the B nearest map candidates M_B(q):

`recall(k, B) = mean_q |H_k(q) ∩ M_B(q)| / k`.

The familiar 0.1%-budget score changes B when the reference population changes. A rising score across training rungs can therefore reflect a larger inspection allowance, different membership, or different truth. Neither FFR nor visual separation alone establishes semantic correctness or faithful global distances. Neighborhood preservation, trustworthiness/continuity, and inter-cluster reliability have a broader literature; see our [review](../research/markdowns/0216-lowdim-embeddings-review.md), [steadiness/cohesiveness](../research/markdowns/0217-steadiness-cohesiveness.md), and [ZADU](../research/markdowns/0218-zadu.md) notes.

Before the pilots, seal one training subset, a shared reference subset, and disjoint validation/test queries by provenance. Use **original full-D encoder truth** for every compression arm. Fit preprocessing only on training rows. Start with a 250K common reference and 5K validation queries, and measure recall at k=15 with fixed B=250 and B=2000; keep the old 0.1% score as a secondary continuity metric. Reuse existing exact truths where they match this contract. Otherwise construct truth in bounded blocks and time that work explicitly. Query self-matches must be excluded.

Report held-out query recall, worst preregistered cohort, trustworthiness/continuity on a fixed diagnostic sample, and cluster-level false joins/splits with a small thumbnail audit. Track occupancy as a diagnostic rather than an objective to maximize: real distributions need not be uniform. For updates, report mean, p95 and p99 movement against one fixed original radius, both before and after alignment; deployment cares about actual screen movement. Record time-to-quality curves, peak host/CUDA memory, preprocessing/graph cost, and projection throughput.

Set thresholds on validation and inspect the final test once per promoted candidate. Bootstrap query-level differences as a cheap uncertainty check; do not present correlated queries as independent training replicates. A second dataset or a different update sequence is more valuable initially than another seed of the same showcase run.

## Experiment A — let coordinates and the neural map learn together

**Conviction:** strongest high-upside research bet; medium confidence in a practical win. **Initial cap: 4 GPU hours**, including all pilot arms and scoring.

The 2015 [Method of Auxiliary Coordinates paper](https://proceedings.neurips.cc/paper_files/paper/2015/file/02522a2b2726fb0a03bb19f2d8d9524d-Paper.pdf) is direct prior art absent from the collected library. It reformulates parametric embedding using auxiliary coordinates and alternates embedding optimization with fitting the mapping. Its results concern other embedding objectives and much smaller datasets; they are not a speed guarantee for our sampled UMAP variant.

Our proposed adaptation is:

`minimize L_graph(Z), subject to Z_i = f_theta(x_i)`.

Use an initial penalty objective `L_graph(Z) + rho/(2N) * sum_i ||Z_i - f_theta(x_i)||²`. Alternate a few cheap coordinate updates with regression of the same neural head toward Z; progressively enforce agreement. Initialize Z from the head. Keep graph, pair sampler, kernel and weighting semantics fixed. Freeze any batch-derived weights within each gradient evaluation just as the current loss does. Calibrate rho against measured loss/gradient scales, not an arbitrary numerical constant.

The constrained objective is the formal motivation for fixed loss weights. Our live stop-gradient, geometry-dependent reweighting is an operational update rule; the pilot must not claim that the 2015 objective/convergence analysis applies unchanged to it. Start by reproducing the direct trainer's update semantics, then label any frozen-weight ablation explicitly.

The proposed benefit is fewer expensive neural endpoint evaluations per useful layout correction. The 6M full run's recorded horizon and pair counts imply about **33.8 billion endpoint instances** through the current forward pattern. That is an accounting observation, not measured redundant FLOPs: batching and hardware utilization still determine wall time.

At 6M, one float32 2D coordinate array is only 48 MB; several coordinate/gradient/target buffers remain hundreds of MB. This does not remove the feature and graph memory costs. Start at 250K–500K, reuse existing inputs, and stream row batches for fitting. No 100M feature cache is needed.

Compare three arms under the shared evaluator: current direct training; a fixed teacher followed by regression; and alternating targets with a proximal penalty. Give all arms the same initial head and comparable starting coordinates. Include teacher creation, refreshes, regression, and evaluation in the time budget. Permit at most two short rho schedules within the cap; this is not a parameter grid.

**Crucial distinction:** score and deploy `f_theta(x)`, never the unconstrained Z array. Record both scores and their coordinate discrepancy. If only Z improves, we have found a layout the head cannot yet deliver. Old fixed-teacher distillation never allowed its target to adjust to what the network could represent; that is the new experimental distinction.

**Promote** if the actual head reaches the control's held-out quality in at most half the measured time (within 0.005 recall, no cohort losing over 0.01), or improves held-out recall by at least 0.02 at matched wall time. Confirm the winner on 2M within a further 6-hour cap. **Stop** if target/head discrepancy stays large, regression dominates, or matching the head erases the quality gain. Nonconvex, inexact alternating optimization carries no practical convergence guarantee here.

## Experiment B — compress the input, preserve the problem

**Conviction:** high that this resolves an important confound; medium-high that it can improve the cost/quality frontier. **Initial cap: 3 GPU hours.**

Use one 500K DINO training draw and its full-D graph. Compare full input, PCA768 input, and one more aggressive PCA384 input, all trained against that **same original graph**. Include a PCA768-graph control if its graph can be reused within the cap. This separates information discarded by the network input from a changed neighborhood objective. Keep output size, hidden architecture, recipe and shared truth fixed; changing input size necessarily changes first-layer parameter count.

Start with identical storage precision across arms. Then test fp16 storage of the winning compressed input as an engineering follow-up, with saved centering, PCA and normalization checked against training. Count PCA fitting and transform cost. Do not create a 103.8M compressed embedding file: training needs a subset, and corpus projection can transform each batch.

**Promote** at least a 20% reduction in end-to-end time-to-quality, or a useful measured residency threshold crossing, with global recall within 0.005 and no cohort loss over 0.01. **Stop** if the apparent advantage exists only against PCA's own truth. If only 768 passes, stop there; there is no need to search every dimension.

The current 30M argument needs a memory qualification: 768-dimensional int8 features are about 23 GB by themselves. Graphs, optimizer state, staging buffers, allocations and CUDA context must also fit. This arithmetic is not admission to a 32 GB GPU.

## Experiment C — reuse neural endpoint computation

**Conviction:** high on the computational identity under fixed pairs; medium on useful throughput. **Initial cap: 2 GPU hours.**

This was already proposed in the [August 26 plan](plan-30m-program.md); no active implementation was found in the inspected sampler. First expose row IDs and forward each unique endpoint once, gathering its coordinates back into the original pair order. With deterministic pointwise layers, identical pairs, identical weights and the original reduction, this preserves the gradient. Batch normalization, dropout, or changed batch geometry invalidate that simple identity. Verify on CPU before benchmarking.

Next group four negative tails per uniformly drawn negative source. Preserve the current conditional rank-window tail distribution, positive sampling, and total pair count. At 10% positive pairs, an idealized endpoint count falls from 2B to approximately 1.325B: a **1.51× bound on that part of neural work**, before deduplication overhead. It is not a prediction of total speedup.

Grouping preserves individual pair marginals, but changes within-batch correlations. Our batch radius and weight normalization mean it does **not** automatically preserve the expected gradient of the complete stochastic loss. Compare the exact-pair reuse control separately from the grouped sampler.

A [CPU-only fixture](../logs/process/2026-09-08_endpoint-gradient-diagnostic.py) checked a deterministic pointwise MLP on 512 rows and 4,096 fixed pairs, including detached radius-based weights. Unique-row and cached-gradient variants matched direct parameter gradients to maximum absolute error below 8e-18 in float64. This validates the mathematical construction on the fixture, not the production CUDA implementation or its speed.

[GradCache](https://arxiv.org/abs/2101.06983) supplies a related way to separate coordinate-loss gradients from encoder backpropagation. It enables larger effective batches through recomputation; it does not promise free speed. A large cached-coordinate step also changes optimizer update frequency, so report matched time and quality rather than counting edges alone.

**Promote** a measured 1.25× improvement in time-to-quality with the shared quality guards. **Stop** if unique/gather overhead consumes the saving, or grouped sampling harms tails. Spend at most 30 minutes of the cap on a profiler/microbenchmark before a quality run.

## Experiment D — improve a region without retraining the world

**Conviction:** medium; strongest product-oriented quality bet. **Initial cap: 3 GPU hours.**

Our stable text chain and image adaptation suggest local repair deserves a direct test. Freeze an existing global head f0. Train a small residual `f(x) = f0(x) + g(f0(x)) r_phi(x)`, where g is a fixed, compactly supported smooth gate for one region. Outside its support, the coordinates are unchanged by construction. Taper the correction at the boundary and penalize displacement of a boundary halo. Start with one dense region, one rare cohort, and one region spanning a semantic boundary, 50K–200K training rows each; preselect regions from diagnostics rather than final test failures.

Compare no update, an equally capped whole-head anchored update, and the residual. Keep held-out regional queries and cross-boundary neighbors. Inspect seams and false separation: a patch can improve internal recall simply by tearing itself away from its neighbors. Keep the first experiment to a single modified 2D map; zoom-dependent views would be a separate product with separately interpreted distances.

**Promote** a local recall gain of 0.03, or 20% fewer inspected candidates for fixed recall, with global loss at most 0.005, unchanged coordinates outside support, and p99 halo movement at most 0.005 of the original global radius. Require cross-boundary recall loss at most 0.01. **Stop** if the gain needs visible seams, large halo movement, or repairs only training members.

The conceptual family is well established: [UMATO](https://arxiv.org/abs/2205.00420) separates global skeleton and local refinement; [h-NNE](https://arxiv.org/abs/2203.12997) uses a hierarchy of nearest-neighbor groups; [tree projection mappings](https://proceedings.mlr.press/v151/zharmagambetov22a.html) explore conditional mapping capacity. None directly validates this proposed frozen-head residual. Existing coarsening code makes a subsequent hierarchy experiment cheaper, but should not be mistaken for a completed quality result.

## Reserve ideas and work I would defer

**Error-directed training, not generic diversity sampling.** [LocalMAP](https://arxiv.org/abs/2412.15426) adjusts neighborhood relationships during layout optimization. Our adaptation would add a small 5–10% budget of false map-neighbors verified distant in the original encoder space, retaining at least 50% ordinary background replay and explicit rare-cohort guards. This differs from static inverse-density curation. It is lower priority because our current fog weighting already targets output geometry, and a feedback loop can erase legitimate bridges. Cap a later pilot at 2 hours, funded from an unspent failed arm rather than added automatically.

**A graph neural network as a local teacher.** The 2026 [GNN-DR workshop paper](https://webspace.science.uu.nl/~telea001/uploads/PAPERS/GDxDR26/paper.pdf) learns iterative layouts on UMAP graphs and evaluates transfer across datasets. Its graph-dependent, multi-step inference is a different deployment contract from our pointwise head. It is worth a small regional comparison if Experiment A needs a better coordinate optimizer. It is not evidence to replace the full-corpus projector or fund a 100M GNN run.

**Eliminating most negatives.** [Dimension regularization for SGNS](https://arxiv.org/abs/2405.00172) is a provocative efficiency result. Its dot-product graph-embedding setting does not establish equivalence for our 2D radial kernel and fog-weighted loss. Covariance regularization can prevent a trivial collapse without preserving neighborhoods. Keep this as a small future canary, not a default training change.

**Spectral structure and hierarchy.** The already-collected [NUMAP note](../research/markdowns/0172-generalizable-spectral-umap.md) offers spectral regularization; [AlignedUMAP](../research/markdowns/0222-aligned-umap.md) and the stable chain offer update baselines. These are relevant controls for residual/global-structure work. Worst-case [compressibility barriers](../research/markdowns/0179-compressibility-barriers-visualization.md) are not a proof that MONET needs a particular architecture.

**More giant heads, encoder replacement, and multimodal quotas.** Let the current 12M rung finish before buying another scale rung. CLIP's free embeddings and existing image/text retrieval remain a compelling product asset; higher DINO own-space FFR is not a cross-encoder semantic ranking. Do not restart corpus-wide SigLIP embedding to improve a metric defined separately in each encoder. The joint-map quota experiments did not pass every quality gate, and edge recovery is not unseen-text projection. Ranking text against image embeddings and landing on existing image coordinates is already a useful, testable navigation contract.

**SAEs.** Their strongest role here is labeling, diagnostic cohorts and faceted discovery. The [validation ledger](sae-validation-findings.md) does not justify treating a feature taxonomy as geometric ground truth. New SAE training should compete on measured search/interpretation benefit, rather than consume this map-training budget indirectly.

## How I would spend the next several days

The first tranche is **12 incremental GPU hours**, after CPU implementation and evaluator preparation. These are spending caps, not wall-clock forecasts or a promise that all arms reach convergence. Existing training and evaluation jobs are separate commitments.

| Experiment | Initial total GPU cap | Decision value |
| --- | ---: | --- |
| A: alternating coordinates and head | 4 h | Can we remove much of the repeated neural work while retaining a deployable map? |
| B: original-graph compression | 3 h | Can smaller inputs preserve original geometry and reduce total cost? |
| C: endpoint reuse and grouped negatives | 2 h | Can a bounded engineering change improve every future run? |
| D: local residual repair | 3 h | Can local map quality improve without paying for global retraining and movement? |

Prepare the common evaluation first. Run C's microbenchmark early because it is cheap; run A as the main research pilot, then B and D. Reuse one sealed direct-training control where contracts match, recording its cost once. If implementation is not ready, keep the GPU budget unspent rather than substitute a larger blind sweep. Failed or inconclusive pilots stop at their cap.

Only winners earn the next **up to 24 hours**: up to 6 hours for A at 2M, up to 6 for B at 2M/6M, up to 4 for D on a second region/update sequence, and up to 8 for one combined production candidate including evaluation and corpus projection. C can be incorporated only after its own isolated gate passes. Do not combine A/B/C first: that would hide which change works. Release unused time; do not automatically fill it with seed replication. Extend to a larger rung only if its measured time-to-quality and held-out gains justify that specific cost.

GPU work must use the repository's shared lock and current coordination protocol, one training pilot at a time. Preflight actual feature, graph, optimizer and staging allocation; cap host and device memory; use bounded thread pools and streaming. Record both GPU reservation and total process memory. Save resumable checkpoints and inspect early quality/time curves. The already-running 12M job was not modified by this review, and **none of the proposed GPU experiments was launched**.

My preferred outcome is a pipeline in which global structure is learned once, expensive neural work is amortized over many cheap coordinate constraints, and additional capacity or updates are spent where users actually need detail. The existing results make this worth testing. They do not yet establish that the combination works.
