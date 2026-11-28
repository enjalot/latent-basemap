# OpenAlex local fidelity: literature and experiment decisions

Reviewed 2026-10-17. This connects primary literature to the ongoing OpenAlex campaign; it is not a claim that our adaptations reproduce the papers. Current results and changes of plan belong in the [process log](../../logs/process/2026-10-14_openalex-denseon-preflight.md). The user requested continued literature updates as relevant papers are found.

## What the literature changes

The plan should distinguish optimization dose, learning-rate schedule, objective, anchor coverage and placement. A longer run of the existing loss addresses only the first question. Large-scale t-SNE is computationally plausible through [FIt-SNE](../markdowns/0272-fit-sne.md), while [parametric t-SNE](../markdowns/0273-parametric-tsne.md) establishes a separate neural approach. Neither implies that a particular map preserves every neighborhood scale.

| Question | Relevant literature | OpenAlex action and limitation |
| --- | --- | --- |
| Can we fit a stronger coordinate baseline? | [FIt-SNE, 0272](../markdowns/0272-fit-sne.md); [openTSNE, 0033](../markdowns/0033-openTSNE.md) | Completed2M-anchor2D and separately continued3D2250 results are audited.3D tight recall is20.2627% /17.5219% on original/dense panels, while widest recovery trails direct inference by5.8307 /4.0200points. Retention fails. The original six-hour attempt remains incomplete and preserved.2D usesFFT;3D usesBarnes–Hut. |
| Can new points be placed without a neural head? | [openTSNE, 0033](../markdowns/0033-openTSNE.md) | Compared weighted/mode placement with fixed-reference partial optimization. The tested partial refinement reduced tight recall relative to its mode initialization. |
| Can bounded placement preserve broader recovery? | [openTSNE, 0033](../markdowns/0033-openTSNE.md), for fixed-reference placement context | Our local movement-cap adaptation is separately registered and audited. The3D1×/2× caps pass the development screen on both reference panels;2D gains miss the practical threshold. The audited learned-logit plus cap2 combination passes in3D against both direct controls and original-cap2, reaching12.0227%/6.6240%tight recall and68.8973%/77.0187%widest recall on original/dense panels. The2D candidate fails its practical screen. A separately registered2D cap4 follow-up also fails in both branches: dense tight recall improves, but original-panel gains miss the threshold and learned B250 recovery loses too much. No further cap sweep is admitted. This cap is our experiment, not a claimed paper recipe. |
| Is the effective objective the problem? | [True UMAP loss, 0199](../markdowns/0199-umap-true-loss.md); [contrastive NE, 0209](../markdowns/0209-tsne-to-umap-contrastive.md); [NCVis, 0221](../markdowns/0221-ncvis.md) | All six300K endpoints and both families are independently audited. Learned tight recall is5.9053%/10.1773% on the original panel and1.5307%/3.4667% on the dense panel. Neither dimension passes the practical screen; the next attraction comparison retains the original objective. Comparison with the practical control changes more than normalization. |
| Does optimization need a finishing schedule? | [Contrastive NE, 0209](../markdowns/0209-tsne-to-umap-contrastive.md) | The schedule comparison is complete: at200K, tight gains are0.9000/0.7467 percentage points in2D/3D. Broad/cohort guards pass, but the one-point practical threshold fails. All results are audited. |
| Are affinities or support responsible? | [Contrastive NE, 0209](../markdowns/0209-tsne-to-umap-contrastive.md); [local support factorial](../../logs/process/2026-09-14_card094-negative-support.md) | All eight common-graph15/300 × uniform/weighted fits and sixteen milestones are complete and audited. No candidate passes the126-contrast screen against both controls. Weighting partly offsets the wider-support loss; the positive width-by-weight interaction does not yield an overall winner. Earlier negative-policy interactions remain relevant. |
| Does low-dimensional kernel shape matter separately? | [Heavy-tailed kernels, 0200](../markdowns/0200-heavy-tailed-tsne-kernels.md) | Native b=0.7905 already gives heavier asymptotic tails than the current t-SNE baseline. That calculation supplies no causal quality conclusion. The global-p100 NCE factorial is complete and independently audited. Higher noise weight improves tight recall in all four matched comparisons but loses broader recovery. Kernel effects depend on dimension and noise weight. None of eight candidates passes against both native300K and4M affine;3D Student/high passes the native control alone. |
| Can a learned starting layout help coordinate optimization? | [Initialization, 0003](../markdowns/0003-initialization-tsne-umap.md); [local follow-up and Card065 counterevidence, 0267](../markdowns/0267-informative-initialization.md) | Tiny-scale native initialization plus early exaggeration fails at all three snapshots. A separate established-scale normal-only2D refinement at50steps gains2.4027 /0.8827points of tight recall with retention guards passing; it misses the dense one-point practical threshold.200steps lose retention. Both experiments are audited. The3D analogue is complete and audited through a separate pathname-only scoring recovery. Uncapped10/50/200steps improve direct inference; all six candidates fail the combined stronger-control screen. |
| Can a local linear field transfer anchor motion better? | [Moving Least Squares, 0276](../markdowns/0276-moving-least-squares-deformation.md) | Fixed50-step2D ridge0.1 with a separately tested linear-only bound passes direct/translation gain and unbounded-retention screens: tight recall9.6707% /3.2480%, with broad/cohort retention. Maximum movement falls52.55→3.30units. The 3D 50-step counterpart misses the stronger-control dense gain. A separate 200-step refinement with a final five-unit movement cap passes all five controls and geometry: tight recall 15.2933% / 7.2813%, widest recall 69.4240% / 77.3933%. The cap changes eight reference positions with unchanged registered recall. A separate2D200 affine result reaches9.8333% /3.3787% but misses incremental gain over50steps; retain50. No125M projection or independent confirmation is claimed. The separate2D100/3D500 continuation also misses incremental gains over50/200; the 50/200 dose remains selected. A later4M-support comparison passes in both dimensions, reaching10.2160% /3.8520% and15.9627% /8.2360%tight recall. The4M maps replace2M as development leaders; support, graph and numeric auto learning rate change together. |
| Can combining affinity scales improve the tradeoff? | [Multiscale similarities0280](../markdowns/0280-multiscale-sne-similarities.md) | Earlier small-support multiscale results were mixed. The four p30/equal-p30-p100 fits on common2M k300 support are complete and independently audited. None passes the original2M p100 affine comparison or the separately registered4M support comparison. Both negative families are retained. |
| Can local windows improve the map? | [HSNE0278](../markdowns/0278-hierarchical-sne.md); [HUMAP0279](../markdowns/0279-humap.md) | Training-only scaled windows cover over99.8% of anchors. Default local graphs fail the fixed recall gate; replacement CAGRA graphs and supplied-graph pilots pass independent audits. The separate128-window-per-dimension study completes and is audited. Tight recall7.7773% /2.3800% in2D and12.0013% /4.9000% in3D trails prior2M affine; both primary screens and fixed boundary guards fail. Close this recipe; boundary losses do not establish a causal stitching failure. |
| Can source-space reconstruction improve displacement transfer? | [LLE, 0037](../markdowns/0037-lle.md); [out-of-sample extensions, 0277](../markdowns/0277-out-of-sample-spectral-extensions.md) | The fixed source-reconstruction adaptation is complete and audited: tight recall 6.7973% / 1.8120% in 2D and 10.9427% / 4.3027% in 3D. All six screens fail; both translation and bounded affine outperform it. Geometry passes and the final cap is inactive. This rule is not extended. |
| Is the neural map itself restrictive? | [Parametric t-SNE, 0273](../markdowns/0273-parametric-tsne.md); [auxiliary coordinates, 0233](../markdowns/0233-auxiliary-coordinates-parametric-embedding.md) | Native-loss free-coordinate fits are complete at 10K/50K/100K. All six candidates and 18 control screens fail the audited 162-contrast family. At 100K, actual-anchor tight recall also falls in both dimensions, so transfer alone does not explain the loss. Fresh optimizer units/state, zero weight decay and FP32 outputs prevent pure capacity attribution. No unchanged extension is admitted. |
| Does a sparse evaluation panel hide failures? | [Rank-based quality, 0263](../markdowns/0263-coranking-neighborhood-quality.md); [distance-aware quality, 0269](../markdowns/0269-distance-aware-neighbor-quality.md) | The audited2M-reference panel changes some rankings relative to250K references. All six final normalization models have received the same audited density stress. It remains reused development data, with a separate joint comparison and no full-corpus claim. |

## Source-specific qualifications

The contrastive paper uses a binary symmetric k15 graph and distinguishes NCE, NEG and InfoNCE. Its larger-noise comparisons and annealing discussion motivate controlled tests; they do not identify the cause of our measured gap. Our directed graph, ordered noise law, kernel and inherited optimizer state differ. See [§§3.2, 6–7 and Appendix K](https://arxiv.org/html/2206.01816v2).

For the normalization experiment, the actual noise/positive slot ratio is 14,746/1,638, not exactly nine. Noise is uniform over ordered nonself pairs. With kernel q̂ and learned scalar β, the classifier logit is log(q̂)−β, where β=log Z+log m−log[N(N−1)]. Fixed and learned logit arms start at identical logits; plain BCE is a separate control. Loss caps and geometry-dependent extra weights are absent in these three arms. These are local definitions, not a claim of an unchanged NCVis implementation.

Our earlier Card024 learned-normalization gain failed a continuity guard; Card034 grouped InfoNCE did not improve retrieval. Those counterexamples remain relevant when reading favorable paper results. [Card024 result](../../logs/process/2026-09-12_card024-result.md), [current process log](../../logs/process/2026-10-14_openalex-denseon-preflight.md).

## Evidence available at this review

Both 2M constant-LR models reached 300K successful updates. Development recall at map inspection budgets 15/250/2,000 is 6.0253%/40.6453%/67.2053% in 2D and 9.7240%/46.0133%/67.9693% in 3D. These remain development measurements against 250K references, not performance on the full 125M corpus.

Three initialization seeds confirm a t-SNE scale tradeoff at 750 iterations: p100 improves broader recovery over p30; its tight-recall change is negative in 2D and unresolved in 3D. Longer optimization and partial placement do not uniformly improve all budgets. This argues for evaluating the whole quality curve, not choosing a method by its tightest-neighbor score alone.

The bounded300K→400K continuation is complete and audited. No tight marginal gain is resolved;3D broad/cohort retention fails. Unchanged training toward one million updates is not admitted. The 12M matched-dose comparison is complete through 300K and fails both practical tight-neighbor screens against 2M. Graph construction and per-point exposure still differ; no further unchanged 12M dose is admitted. A successful new arm must preserve broader recovery and the declared cohort/continuity guards. The final 5K queries remain sealed.

Machine-specific artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/priority-v1/matched300k-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-replication/result-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/`.

## October 17, 03:42 UTC: first annealing result and affinity diagnostics

The 2D cosine-LR branch reached 150K updates in 808.63 seconds of additional fitting. Against the same-dose constant-LR control, tight recall rises from 5.3787% to 5.7280%; the paired family-adjusted interval for the difference is +0.0467 to +0.6629 percentage points. Recovery within 250/2,000 increases by 0.9853/0.1920 points. The registered broader/cohort guards pass, but the tight gain is below the one-point practical threshold. The 3D branch and later 200K checkpoints are still pending. This supports continuing the registered schedule comparison, not declaring that annealing closes the gap.

A training-only audit reconstructs the conditional probabilities for all 291,556 existing t-SNE anchors, then checks their joint row exposure and support mass against the saved affinity matrices. At p30/p100, the first 15 neighbors receive 70.63%/46.94% of conditional mass; the single closest receives 21.46%/11.96%, versus 6.67% for a uniform-15 illustration. After symmetrization, 26.11%/49.30% of joint probability lies outside the symmetric k15 support on these same anchors. Thus weighting and support breadth both differ. This is not a comparison with the native 2M graph, whose neighbors come from a different population. It motivates separating those factors if a later experiment is admitted, rather than treating “more neighbors” as an isolated explanation.

The audit also finds a numerical corner case in the installed openTSNE 1.0.4 affinity solver: 44 p30 rows miss target perplexity by more than 1%; none do so at p100. Its entropy calculation includes machine epsilon in the unnormalized sum. For a worst-case row, that epsilon is 1.16% of the sum, and the actual perplexity is 45.74 despite a target of 30. An independent scalar calculation reproduces the discrepancy. Subtracting each row's minimum squared distance before exponentiation preserves the exact normalized Gaussian at fixed precision and resolves it in a separate diagnostic. [Inspected versioned implementation](https://raw.githubusercontent.com/pavlin-policar/openTSNE/v1.0.4/openTSNE/_tsne.pyx).

Across all rows, the mean conditional total variation is 4.526e-6 at p30 and 6.400e-10 at p100; these bound the corresponding symmetrized joint-distribution change. They do **not** bound the resulting coordinate or retrieval change. The affected overall probability mass is small, so this finding does not justify replacing the main objective/coverage experiments. Completed fits and the queued large-fit implementation remain unchanged. All 93 p30 and 20 p100 independent numerical witnesses pass, and saved probability/summary replays pass.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/interim-audit-2d-150k.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-diagnostic-v1/`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-numerics-v1/`. The CPU diagnostics took 8.40 and 6.96 seconds and retained about 84.75 MiB combined.

## October 17, 04:01 UTC: training points also have weak tight recall

A bounded CPU diagnostic compares 512 uniformly sampled training queries with 512 uniformly sampled development queries against the same 1,999,488 references. References are the original 2M training set with all 512 training probes removed. Both models are the fixed 300K checkpoints. This is a different reference population from the main 250K panel and the queued 2M panel of unseen references; scores should not be compared across those panels as changes in model quality.

| Native map | Training recall within 15 | Unseen recall within 15 | Training / unseen recall within 2,000 |
| --- | --- | --- | --- |
| 2D | 1.6276% | 1.2891% | 53.1901% / 53.5156% |
| 3D | 3.8542% | 3.6849% | 60.6120% / 60.1823% |

All eight family-adjusted intervals for unseen-minus-training recall include zero. For tight recall, the intervals are −1.0515 to +0.3385 percentage points in 2D and −1.3542 to +1.0417 points in 3D. These are not equivalence tests. The original training graph recovers 99.8698% of exact source neighbors on these training probes; removing all query rows excludes only three of 7,680 original positive edges. Thus the model already has weak tight recall on training points with an accurate source graph. Generalization alone is insufficient to explain the observed weakness, but this diagnostic does not distinguish objective, finite optimization, or model capacity.

The run took 344.17 CPU seconds, used no CUDA context, peaked at 15.97 GiB process RSS and retained 53.99 MiB. Source and map witnesses, identity joins, artifact hashes, means and a separate bootstrap replay pass. The larger-anchor and normalization comparisons remain the next admitted tests. No final queries were used.

The 3D cosine-LR branch at 150K updates raises tight recall from 8.9373% to 9.3747%, a +0.4373-point difference with adjusted interval [+0.0935, +0.7813]. Recall within 250 rises 0.8453 points and within 2,000 falls 0.0960 points. The declared retention guards pass, but the one-point tight-gain threshold fails. Both 200K endpoints are pending at this update.

Before considering an auxiliary-coordinate follow-up, the [corrected September experiment](../../logs/process/2026-09-08_efficiency-tranche2-corrected.md) must be retained as counterevidence: its deployed alternating head scored 0.4391 at B2000 versus 0.8596 for the direct control. That result concerns a different dataset, initialization, penalty and budget. It does not independently measure the free-coordinate layout, and it does not justify repeating the same distillation recipe here.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/training-generalization-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/training-generalization-v1/training-graph-recovery-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/interim-audit-3d-150k.json`.

## October 17, 04:08 UTC: finishing schedule and an offline-placement control

The completed 2D cosine schedule reaches 6.3960% tight recall at 200K, versus 5.4960% at constant learning rate. The +0.9000-point difference has adjusted interval [+0.5700, +1.2300]. Recovery within 250/2,000 improves by 1.8067/0.2827 points. The cohort and broader point guards pass, but the predeclared one-point tight threshold still fails. This is useful evidence for a finishing schedule without a claim that it closes the gap. The 3D endpoint remains pending.

A new fixed-layout control is registered before the larger lookup is available: use the saved 300K neural coordinates of all 2M anchors with the same source lookup and mode placement as the large t-SNE fits. Its small and dense panels compare with the same direct neural checkpoints. The control requires no new GPU training and distinguishes a larger offline lookup from a changed anchor layout. Preflight passed scalar, order, chunk and tie checks; the 437-second forecast includes headroom, with a 1,800-second active CPU cap. No full-panel result exists yet.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/interim-audit-2d-200k.json` and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-anchor-placement-2m-v1/`.

## October 17, 04:22 UTC: schedule comparison complete

At 200K updates, cosine annealing gives 6.3960% tight recall in 2D and 10.2240% in 3D. Gains over the matched constant-rate controls are 0.9000 and 0.7467 percentage points; adjusted intervals are [+0.5700, +1.2300] and [+0.3878, +1.1082]. Both broader budgets improve in both dimensions. All four 150K/200K checkpoints pass the original broader/cohort point guards, but none meets the predeclared one-point practical gain. The schedule helps; it does not close the t-SNE tight-recall gap.

Supplementary continuity improves at 2D200K by 0.0016361, with family-adjusted interval [+0.0002840, +0.0030473]. The 3D200K difference is +0.0005429 with interval spanning zero. These are added diagnostics after recall inspection, not retroactive changes to the original screen. All four metrics and the separate family12/family4 resampling calculations pass independent replay. Annealing takes 54.22 minutes of fitting; continuity adds 4.68 active CPU seconds.

The priority queue has moved to denser evaluation. Its exact 2M-reference truth passes independent source witnesses and all 5K nested-prefix checks. Only 12.53% of true-neighbor mass is in the original 250K prefix, so scores across these panels address different neighborhood populations. This reinforces the need for fixed-budget and fixed-fraction reporting before deciding on further constant training toward one million.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/schedule-comparison.png`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-2m-v1/source-truth/result-audit.json`.

## October 17, 04:36 UTC: denser evaluation and a fixed-geometry placement control

The denser panel changes the practical comparison: within250 map candidates, the supplied atlas recovers35.064% of true source neighbors, versus17.153% for native2D and26.329% for native3D at300K updates. On the original250K-reference panel, both native scores exceeded the supplied map at that budget. At16K candidates on the dense panel, native recovery is74.884%/75.883% versus64.465% supplied. Fresh291K-anchor t-SNE still has better tight recall than the provider at all12 saved snapshots. All15 completed maps pass independent artifact, mean/cohort and exhaustive-distance checks. These are the same reused development queries with recomputed source truth; reference density must be reported alongside candidate budget. The original19-endpoint plan is not complete because some native projections remain deferred.

The2M-anchor graph and lookup qualify in7.87minutes with13.87GB peak GPU use. Both graph and placement quality gates pass, and the CPU2D fit starts while GPU normalization restart checks proceed. The larger lookup also enables a fixed-native-geometry control: mode placement lifts dense tight recall from1.52% to7.39% in2D and3.34% to9.91% in3D, but sacrifices5.01/3.65percentage points at16K candidates. Thus offline placement explains a substantial local gain without removing the broad-recovery tradeoff. The106.71-second CPU result and all14 paired contrasts pass a separate audit.

A bounded follow-up registers25%/50%/75% movement toward the placed coordinates in both dimensions, before scoring those intermediate maps. It tests both reference panels, all original cohort budgets and original continuity, with a fixed48-contrast family. This is a six-candidate adaptive development experiment on saved coordinates, not a new confirmation dataset or a new GPU training objective. Historical local blend failures remain counterevidence; the targeted September activation-repair success concerned a different intervention.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-result-audit-v1/figure/reference-density.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-anchor-placement-2m-v1/result-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-mode-blend-v1/contract.json`.

## October 17, 04:44 UTC: partial placement does not resolve the tradeoff

The fixed25%/50%/75% movement grid completes in44CPU seconds. Allsix candidates gain tight recall on both panels but fail broader/cohort retention; at quarter strength, original B2000 falls4.14points in2D and2.15in3D. Continuity nevertheless improves, illustrating why it cannot substitute for practical candidate-budget recovery. All coordinates, metrics and the48-contrast resampling calculation pass separate replay. No finer alpha search follows this negative result.

Normalization passes allsix exact restart checks but its short timing forecast exceeds the remaining4h window. A single longer timing-only probe per arm will test admission while retaining the original08:29:51UTC deadline, every100K dose and the same safety margin. No normalization quality result exists yet, and the initial admission failure is retained. The2M-anchor2D t-SNE fit remains active.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-mode-blend-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-mode-blend-v1/figure-v2/placement-strength.png`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-runtime-recovery-v1/contract.json`.

## October 17, 04:50 UTC: larger t-SNE support helps, with a remaining wide gap

The first2M-anchor2D p100 snapshot at750iterations improves every measured budget over the matched291K-anchor fit. On the dense panel, tight recall rises11.33%→13.06%, recall within250 rises35.77%→41.96%, and recall within16K rises66.76%→69.24%. Original-panel tight recovery reaches17.57%, versus15.62% for smaller support. The direct native2D model still leads wider recovery by7.48points on the original panel and5.64points on the dense panel. Thus larger anchor support narrows part of the tradeoff without eliminating it.

The audited fixed-native-mode control shares the2M lookup, which helps distinguish a changed anchor layout from lookup alone. This remains a descriptive single-seed comparison: support size also changes source-neighborhood scale, PCA initialization and compute. No new causal capacity claim or promotion follows. The independent audit verifies all roles, complete-tie scores and scalar placement witnesses; later2D/3D snapshots are pending.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/audits/p100-2d-s0-i00750.json` and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/figures/p100-2d-s0-i00750-v2/support-comparison.png`.

## October 17, 04:53 UTC: normalization runtime qualification complete

The six longer probes run at57.11–58.15updates/s, enough to admit the full registered comparison inside the original four-hour window. The forecast, including15% margin and600seconds overhead, is12,588.85seconds versus13,165.63remaining. An independent audit confirms unchanged parents, objective code, sampler advancement and deadline, with no validation projection in the timing probes. Production now runs from the original200K states; the first250K scores are still pending. The initial short-probe admission failure remains recorded.

Artifact: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-runtime-recovery-v1/admission-audit.json`.

## October 17, 05:04 UTC: larger support continues to improve tight recall

The audited 1,250-iteration 2M-anchor 2D t-SNE gives 18.4127% tight recall on the original panel and 14.1467% on the dense panel. Its dense 16K-candidate recall is 69.3520%, versus 74.8840% for native direct 2D. All point estimates exceed the matched 291K t-SNE control, but the broad-recovery gap remains. The gain from 750 to 1,250 iterations is concentrated in tight recall; original B250 decreases slightly. This remains one fitted seed on development queries.

The new `affinity-native2m-v1` diagnostic compares p100's attraction distribution with the actual native k15 graph on identical 2M training rows. It measures directed/symmetric support mass, rank concentration and exposure without reading live t-SNE state or changing a fit. This is the matched-data extension of the earlier small-anchor affinity inspection, not a causal weighting ablation. The normalization study is still needed to separate weight support from repulsion and normalization choices. No new paper was added solely for this diagnostic; the existing openTSNE, contrastive-NE and true-UMAP-objective entries remain its relevant sources.

## October 17, 05:11 UTC: actual native support and first objective control

The audited matched-2M diagnostic places **49.6811% of p100 joint attraction probability outside the native k15 symmetric graph**. Its first stored neighbor receives11.9057% conditional mass on average, the first15 receive46.7758%, and90% mass needs162.61 neighbors on average. The actual native directed edges receive46.7571%. This makes attraction weighting/support a plausible additional axis; it does not demonstrate that a broader graph or Gaussian weighting improves the neural map. Prior local weighted-graph failures remain counterevidence against assuming a gain.

The larger graph contains99.99729% of native directed edges, with813 missing edges across558 rows, including12 complete misses. Five rows have >1% perplexity error, maximum147.8527. The raw solver and support witnesses reproduce these cases; no existing fit is changed. An independent audit checks all-column summaries,164 scalar witnesses, all native row exposures, and five t-SNE incoming exposures by scanning the full graph. The earlier small-graph numerical perturbation bound does not automatically apply here.

Plain-BCE2D at250K has5.2853% tight recall versus5.4960% at its200K practical parent. B250 falls0.8653 points while B2000 rises0.0813 points and continuity rises0.0007954. This is a descriptive interim control, changing the objective/noise policy as well as dose; it says nothing yet about learned versus fixed normalization. Final300K contrasts remain unchanged.

The [openTSNE entry](../markdowns/0033-openTSNE.md) now separates these local observations from the paper. Its unsupported universal speed ratios were replaced with the versioned [official benchmark](https://opentsne.readthedocs.io/en/stable/benchmarks.html): the FFT comparators scale better than default Barnes–Hut comparators there, while openTSNE and FIt-SNE have comparable runtime. Those historical results do not establish present OpenAlex/3D/full-corpus costs. No new entry was needed; the library remains275 summaries.

## October 17, 05:28 UTC: large2D completes and attraction controls are prepared

The audited2M-anchor 2D fit finishes2,250 iterations in46.81 minutes. Tight recall reaches18.9080% on the original panel and14.9120% on the dense panel. Dense B16000 is69.3333%, leaving a5.5507-point gap to native direct2D. The last1,000 iterations improve tight recall while wider budgets are mixed or nearly flat. All matched291K-support point estimates remain lower. This is still one seed, and3D is running within the shared six-hour window.

The stable completed2D checkpoint now directly confirms the attraction diagnostic: its924.8M-entry joint matrix puts49.6811% of mass outside native symmetric support; all2M row exposures match within2.04e-14. This supplements the earlier algebraic reconstruction without reading live3D state. It does not establish a causal quality effect.

A reusable4.8GB FP64 conditional CDF and four CPU-qualified samplers are ready for a possible breadth-by-weight experiment: first15/300, each equal-weight or p100-relative-weight. A boundary-rounding failure was retained and repaired in a successor inside the original time cap; all-row probability-TV error remains below7e-15. All variants preserve identical source/noise draws. The new first15 overlaps99.89365% of historical native directed edges, so its matched control must be explicit. No GPU fit is registered yet; current normalization outcomes will inform objective and compute allocation.

The prior record is more specific than “weighting failed.” [Card086](../../logs/process/2026-09-13_directed-membership-result.md) did not establish an existing-membership weighting gain; [Card088](../../logs/process/2026-09-13_broader-positive-support-result.md) found broader-support secondary gains but failed its primary; [Card094](../../logs/process/2026-09-14_card094-negative-support.md) found a negative-policy interaction. Card079 changed **negative** base weight, and Card081 degree noise failed its primary tests. July fuzzy-weight work included both collapse and gains after repulsion rebalance on older instruments. These findings argue for a bounded matched comparison, not a presumption that either binary or weighted attraction is generally superior.

At250K, fixed-logit2D has4.4693% tight recall versus5.2853% for plain BCE, losing4.5120 points at B250 while gaining0.0022204 continuity. Learned normalization is still in progress. The final300K family remains the selection point; a good beta trajectory or lower training loss is not a quality result.

## October 17, 05:52 UTC: learned normalization improves the interim controls

At the matched250K checkpoint, learned-logit2D reaches5.7960% tight recall, versus5.2853% plain BCE and4.4693% fixed logit. It improves B250/B2000 over both controls. Continuity is0.9467593: above plain0.9455125 and below fixed0.9477329. All three snapshots are audited. The+0.5107-point tight gain over plain is modest; this interim result neither passes nor fails the final300K selection rule. The3D arms and final endpoints are still running.

The registered dense supplement is now CPU-qualified and queued. It will evaluate all six final models against2M references, preserving the original250K coordinates and five thousand query placements byte-for-byte. A joint54-contrast family covers both panels' recall and continuity using50K shared query bootstraps. It is another development stress, cannot reverse an original normalization-screen failure, and does not imply full125M quality. Its600/900-second projection/scoring caps and1GiB storage allowance are separate from the unchanged training deadline.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/figures/interim2d250k-v2/normalization-interim.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-density-v1/execution.json`. Existing [contrastive-NE](../markdowns/0209-tsne-to-umap-contrastive.md) and [NCVis](../markdowns/0221-ncvis.md) entries supply context; these local adaptations are not paper reproductions.

The first3D plain-BCE250K control is also audited: tight/B250/B2000 recall is9.6373%/46.2333%/68.8787%, continuity0.9541117. Fixed and learned3D remain pending, so this does not establish a normalization contrast.

## October 17, 06:10 UTC: attraction qualification and another objective control

The four common-graph positive samplers now have a frozen GPU qualification queued behind normalization and its density supplement. It checks16 actual-training restarts, full2M residency and four longer timing probes under a single900-second cap. The existing native and learned-logit steps are reused unchanged. CPU preflight and static bindings pass; CUDA qualification and a production study remain pending. This preserves an explicit common-graph control rather than treating the newer first15 as identical to historical native15.

Fixed-logit3D250K gives7.5600% tight recall versus9.6373% plain BCE, with lower broad recall and continuity. Both are audited; learned3D is in progress. Interim controls do not replace the original300K family.

The [heavy-tail entry](../markdowns/0200-heavy-tailed-tsne-kernels.md) now separates visual resolution from neighborhood recovery and corrects its earlier metric overclaim. Our native r^-1.581 versus current t-SNE r^-2 asymptote is a local calculation; it neither establishes a cause of the gap nor rules out kernel effects. Kernel shape remains separate from the prepared attraction comparison. The library remains275 entries.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v1/execution.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v1/binding-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/fixed_logit-3d-u0250000.json`.

## October 17, 06:34 UTC: a bounded placement step passes the3D development screen

The earlier constant-fraction blends failed broader recovery. A separately registered local rule limits movement toward the existing mode placement by0.5,1 or2 times the distance to the15th nearest fixed training anchor in the direct map. Its radius uses only the2M training anchors, so adding evaluation references does not change a point's placement. Both dimensions and all three caps were declared before scoring, with54 joint paired contrasts across recall and continuity on both reference panels.

The3D1× and2× caps pass the full development screen. With2×, tight recall rises9.7240%→11.4640% on the original panel and3.3440%→6.1320% on the2M-reference panel. Family-adjusted intervals for the differences are[+1.2897,+2.1785] and[+2.3789,+3.1998] percentage points. Original B2000 falls0.0987 points; dense B16000 rises0.1187 points. Both continuity measures rise, and the worst cohort-macro difference is−0.3549 points, within the registered one-point allowance. All six candidates retain the broader/cohort/continuity guards; only those two3D variants meet the one-point tight-gain requirement on both panels.

The additional CPU study takes133.73seconds and retains180.71MB before summaries; independent replay adds30.22seconds. Auditing verifies every coordinate's capped arithmetic, sampled radii with exhaustive anchor witnesses, all metric/cohort means, and the50K shared-query bootstrap by a different calculation. This reuses the earlier mode lookup and placement; its elapsed time is not the complete end-to-end method cost. The reviewed figure preserves the first rendering and corrects only overlapping axis labels in a successor.

This narrows the gap without closing it. It is an adaptive result on reused development queries, not an independent confirmation or a deployment decision. The final5K remain sealed; no full125M projection or finer cap sweep is registered.

All six normalization250K checkpoints are now audited. Learned-logit3D reaches9.8733%/46.3733%/68.9627% at B15/B250/B2000, with continuity0.9544527. Against matched plain BCE, these are gains of0.2360/0.1400/0.0840 points and0.0003410 continuity. The modest interim gain leaves the original300K selection family unchanged. Final fitting, the denser normalization evaluation and attraction GPU qualification continue in the existing order.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-local-cap-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-local-cap-v1/figures-v2/local-cap-recall.png`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/learned_logit-3d-u0250000.json`. The library remains275 entries; this local geometric rule does not warrant a new paper entry.

## October 17, 06:48 UTC: first final objective endpoint and an initialization test

Plain-BCE2D at300K is independently audited: tight/B250/B2000 recall is5.3053%/38.8240%/67.0533%, continuity0.9455705. Its last50K updates take906.02seconds and change tight recall by only+0.0200points from250K; B250/B2000 fall0.0773/0.1027points. It remains below the original native300K control's6.0253% tight and40.6453% B250 scores. This is one completed control, not the final learned-normalization comparison. The changed objective/noise policy prevents attributing the difference solely to normalization.

The new initialization study is registered, frozen, qualified and queued. It starts2D t-SNE from the fixed300K native coordinates of the exact same2M training anchors, centered and rescaled to first-coordinate standard deviation1e-4 with the existing1% seed0 jitter convention. It reuses the completed2D control's saved joint affinity matrix, discards that fit's coordinates and optimizer, and uses a fresh optimizer with identical gradient settings. The250 early/2000 normal steps and750/1250/2250 checkpoints match the PCA control. Source lookup and mode placement stay fixed.

All three milestones are compared with both same-iteration PCA and direct300K on both reference panels. The54-contrast family includes both continuities. Success requires useful tight gains and broad/cohort/continuity retention against direct inference, plus retained tight recovery and at least one-point widest-budget gains against PCA. No alternate initialization scale or no-exaggeration arm is silently substituted if this fails.

Preparation takes13.78seconds; a separate13.14-second audit verifies the full2M state and parameter bindings, fresh optimizer, and exact50+pickle+50 coordinate/optimizer replay on512 training-only rows using the actual16 threads, for early and normal phases. This is not a full-scale optimization qualification. Controller2943921 is confirmed live, waiting for the existing CPU controller, fitter and scorer to exit. The new fit/scoring caps are90/15minutes, within a separate two-hour program window, with25GiB additional storage allowance. Earlier neural training/projection and graph costs are reused and remain part of the method's total cost.

The [existing primary-paper note](../markdowns/0003-initialization-tsne-umap.md) now limits its findings to the studied comparisons and corrects the unconditional PCA-determinism claim. [Card065's failure](../../logs/process/2026-09-13_card065-card066-closeout.md) remains recorded: it initialized a neural projector from PCA, whereas this test initializes a coordinate optimizer from an already trained neural map. Neither establishes the other's outcome. The library remains275 entries.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/binding-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/plain_bce-2d-u0300000.json`. Final tests remain sealed; the campaign stays active.

## October 17, 06:57 UTC: another final control and deferred density baselines

Fixed-logit2D300K is audited: B15/B250/B2000 recall is4.2907%/33.6453%/65.6933%, continuity0.9468075. Relative to plain BCE at the same dose, it loses1.0147/5.1787/1.3600percentage points while gaining0.0012370continuity. Its last50K updates take901.58seconds and lower tight recall by0.1787points. Learned2D300K is running; the registered learned-versus-controls family is still incomplete.

The original density-panel queue still had unfilled4M/12M neural slots because its projection stage also expected the now-conditional1M endpoints. A separate execution now completes those four already registered baselines after the queued attraction qualification exits. It retains their original30K/90K training doses, copies the old250K references and5K queries exactly, and projects only the added1.75M references with the original FP32-on-normalized-half inference convention. These support sizes therefore remain confounded with dose; the results will be descriptive.

Preparation verifies model/runtime identities, original coordinate/score bindings and training/evaluation disjointness in29.41seconds. Controller2957587 is queued with a600-second projection cap and1200-second total window, including existing-scorer completion and an independent audit. The80.2MB output fits inside the earlier3GiB density allocation; the campaign allocation plan stays160.5GiB. The provider's already verified coordinates were copied into its original slot, and the original scorer reproduced every per-query recall value and cohort macro exactly. This adds no new provider measurement.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/deferred-native-density-v1/contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-2m-v1/maps/provider/import-score-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/fixed_logit-2d-u0300000.json`. At06:56, disk free is424.17GiB and whole-device use5129MiB. No final queries or full125M projection are used.

## October 17, 07:17 UTC: learned normalization reaches the 2D endpoint

All three new 2D arms have reached 300K successful updates and passed the independent state, identity and metric audit. On the original 5K-query / 250K-reference development panel:

| Recipe at 300K | Recall within 15 | Within 250 | Within 2,000 | Continuity |
| --- | ---: | ---: | ---: | ---: |
| Original capped/fog-weighted | 6.0253% | 40.6453% | 67.2053% | 0.9447422 |
| Plain BCE | 5.3053% | 38.8240% | 67.0533% | 0.9455705 |
| Fixed logit | 4.2907% | 33.6453% | 65.6933% | 0.9468075 |
| Learned logit | 5.9053% | 40.2773% | 67.6627% | 0.9463417 |

Learning the scalar improves tight recall by 1.6147 percentage points over the matched fixed-logit control. Its gain over plain BCE is 0.6000 points; it remains 0.1200 points below the original recipe. Those last two point estimates miss the registered one-point improvement requirement. This is sufficient to rule out a 2D pass under the unchanged criterion, but the full joint-family intervals and 3D decisions have not been calculated. The dense-reference supplement also remains pending. A lower training loss or a moving scalar does not override the quality threshold.

The learned arm's last 50K updates take 904.55 seconds; tight recall rises 0.1093 points from 250K. Its final scalar is −5.9303603. The original recipe differs in loss capping, geometry weights and noise policy, so learned-versus-original is a practical comparison rather than a scalar-only causal test. These results do not justify giving this 2D variant a million-update budget. The reviewed figure is stored at `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/figures/final2d300k-v1/normalization-final-2d.png`.

Separately, an implementation check confirms that openTSNE 1.0.4 calls its callback before updating coordinates: interruption at callback 20 contains 19 successful updates. Four training-only fixtures cover FFT2D / Barnes–Hut3D and early / normal phases, with exact saved-state continuation, in 4.65 seconds. The native-initialized queued controller was replaced before any fit or time window began; successor 2966794 has a frozen correction and unchanged scientific settings, milestones and budgets. The original controller and code remain preserved. The live 3D worker is unchanged; ordinary completed milestones are unaffected, and any future continuation from an interrupted state must first audit its successful-update count after exit. The [existing openTSNE note](../markdowns/0033-openTSNE.md) records this API detail separately from the paper.

A separately frozen result auditor is queued behind the native-initialized fit and scorer. It will verify placement, source/query roles, both panels' metrics and cohort macros, and the 50K paired bootstrap by explicit indexed means rather than the production frequency-matrix calculation. Its 300-second limit stays inside the original two-hour program window. The audit does not independently rerun the two-million-point optimization and adds no fit budget. No quality output exists for that fit yet.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/learned_logit-2d-u0300000.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-interruption-accounting-v1/complete.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/supersession-v1.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/audit-execution.json`. Final queries remain sealed; library count remains 275.

## October 17, 07:22 UTC: the first large 3D t-SNE checkpoint is audited

At 750 iterations, the 2M-anchor 3D fit reaches 20.3120% / 46.1907% / 62.4187% recall within 15 / 250 / 2,000 map candidates on the original panel. On the denser panel, recall within 15 / 250 / 2,000 / 16,000 candidates is 16.6047% / 45.9160% / 59.8253% / 71.9907%. Every measured budget is above the matched 291K-anchor, p100, seed0, 750-iteration control. The tight improvements over that smaller support are 2.6493 and 3.8190 percentage points on the two panels.

The remaining tradeoff is substantial. Direct neural 3D at 300K gives 67.9693% original B2000 and 75.8827% dense B16000; t-SNE trails by 5.5507 and 3.8920 points. Thus the larger coordinate fit provides a much stronger tight-neighbor baseline, but it does not yet preserve the direct model's broad recovery. These are descriptive point estimates from one fitted seed on reused development queries. Increasing support at fixed perplexity also changes the physical neighborhood scale; it is not an isolated capacity intervention.

The snapshot takes 7,350.61 seconds (122.51 minutes) from the 3D fit process start, including setup and checkpoint overhead; placement adds 54.26 seconds. It uses Barnes–Hut, so the completed FFT2D runtime is not a forecast for this 3D fit. Later milestones continue inside the unchanged shared window ending 10:29:44 UTC. The audit rechecks full-anchor median spacing, scalar placement, query offsets, both panels' per-query means, cohort macros and exhaustive distance witnesses in 1.65 seconds. The PNG/SVG comparison has been visually reviewed. This does not involve the live rolling pickle or final-test queries.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/audits/p100-3d-s0-i00750.json` and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/figures/p100-3d-s0-i00750-v2/support-comparison.png`. These measurements extend the local evidence linked from the existing openTSNE/FIt-SNE notes; they are not new paper findings.

## October 17, 07:47 UTC: two final 3D controls and attraction runtime preparation

Plain-BCE3D at 300K is audited at 10.0240% / 46.6813% / 69.0520% recall within 15 / 250 / 2,000 candidates, with continuity 0.9539434. Relative to original native3D300K, the recall gains are 0.3000 / 0.6680 / 1.0827 percentage points, while continuity falls 0.0011242. This modest tight gain comes from the combined objective/noise change; it does not isolate normalization. The last 50K updates take 898.67 seconds.

Fixed-logit3D300K is also audited: 7.5027% / 40.3720% / 67.6840%, continuity 0.9533948. Its last 50K updates take 895.08 seconds and lower tight recall by 0.0573 points. The learned3D endpoint remains in progress. A separately frozen auditor is ready to replay the final 24-contrast comparison using frequency-count bootstraps, independently of the production explicit-index calculation. It has not run because that family is not yet complete.

The next attraction test now has prepared training, inference and scoring components. The proposed comparison crosses first15/300 common-graph neighbors with uniform/p100-relative weighting in both dimensions, using the same immutable200K parents and250K/300K milestones. The sampler, optimizer and successful-update loop come from the separately frozen GPU qualification. The common uniform15 control is necessary: its graph and random-draw cadence differ slightly from the historical original control. Both controls remain in the proposed evaluation.

CPU qualification checks all training/evaluation row roles, exact original-panel reassembly, and the actual inference wrapper against saved GPU200K coordinates in 23.43 seconds. Maximum CPU-versus-GPU differences are 1.91e-6 in2D and 2.86e-6 in3D, within the established1e-5 tolerance. Model weights and training mode are preserved. This does not qualify the production GPU wrapper or provide an attraction quality result; actual CUDA restart/residency/timing qualification remains queued.

The prospective analysis includes12 candidate/control contrasts and two width-by-weight interactions, each across nine recall/continuity measurements:126 scalar contrasts with100K paired bootstrap draws. Its arithmetic is checked on existing audited cap outputs assigned to dummy factorial cells, using an independent coefficient matrix and53 explicit bootstrap draws, plus12 screen-boundary checks. That takes0.054 seconds. These fixture values are not attraction results. The intended primary decision remains at300K, requiring useful tight gains on both panels and retention of broader recovery, cohort macros and continuity.

No production attraction contract, objective choice, compute window or launch is registered yet. The supervisor is prepared but not frozen or started; final normalization evidence and successful CUDA qualification are prerequisites to admission. Existing queued work continues. At07:47, disk free is423.55GiB and whole-device use5129MiB. Final queries remain sealed; the library stays at275 entries, with the [contrastive-NE](../markdowns/0209-tsne-to-umap-contrastive.md) and [true-UMAP-loss](../markdowns/0199-umap-true-loss.md) notes providing context for this local adaptation.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/plain_bce-3d-u0300000.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/fixed_logit-3d-u0300000.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-runtime-v1/complete.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-comparison-runtime-v1/complete.json`.

## October 17, 08:13 UTC: normalization comparison complete; training qualification repaired

All six final300K normalization endpoints and both comparison families are independently audited. Learned3D finishes at10.1773% tight recall,46.5973% at250 candidates and68.9613% at2000, with continuity0.9538487294 and beta−6.38415. Its last50K updates take902.06seconds. Relative to original3D300K, tight recall gains0.4533percentage points on the original panel, below the one-point requirement; the original-family interval is[+0.0771,+0.8493]points. The learned-versus-plain3D tight difference remains unresolved.

On the2M-reference panel, learned2D/3D tight recall is1.5307%/3.4667%, versus original1.5173%/3.3440%. Gains are+0.0133/+0.1227points, with54-family intervals[−0.1960,+0.2187]/[−0.1929,+0.4347]. Neither dimension passes either full screen. Wider-budget,cohort and continuity point guards pass, but this does not supply the missing practical tight gain. The separate original24-family replay differs by at most9.72e-16; the50K-draw dense54-family replay differs by1.64e-15 and takes34.34seconds. The next positive-affinity comparison retains the original objective; no production attraction fit has started.

The first CUDA qualification fails before production training: loading an optimizer from a reused CPU checkpoint aliases its step tensors. The saved split64 checkpoint reports200064successful updates but optimizer step200192; the immutable disk parent still reports200000. A versioned successor deep-clones incoming checkpoint state and explicitly verifies both caller-parent and caller-resume hashes after training. It reruns all16 exact128-versus64+64 cases and four2048-update timings within the original07:59:10–08:14:10window. The failed attempt and151MB checkpoint remain. CPU production-wrapper qualifications are also reissued against the successor binding; prior receipts remain historical evidence.

The deferred4M/12M density projection separately fails on a missing repository import path before any endpoint output is created. Its successor corrects the path and waits for actual CUDA-qualification exit. It retains the original07:59:57–08:19:57overall deadline, with an explicit repartition of remaining phase budgets; this is not a fresh20-minute window. Neither repair changes map-quality criteria. The2M-anchor3D t-SNE has1050completed iterations at08:09and continues under its existing10:29CPU deadline.

The [NCVis note](../markdowns/0221-ncvis.md) now includes the final local result and its limitations; the library remains275entries. Final5Kqueries remain sealed and no125Mprojection has run.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/comparison-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-density-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v1/terminal.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v2/contract.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/deferred-native-density-v2/contract.json`.

## October 17, 08:21 UTC: attraction factorial admitted; older dense maps complete

The corrected CUDA qualification passes all16 exact128-versus64+64 restart cases, all caller-input immutability checks and all four2048-update timing probes. It finishes at08:13:49, within the original08:14:10deadline, taking294.96seconds and12.46GB peak device memory. A separate CPU audit verifies all16midpoint optimizer counters, including the fresh64-step scalar optimizer for learned-logit cases, and both unchanged200K parent files. Failed and successful qualification attempts together retain2.957GiB inside the existing4GiB allocation. Native weighted300 rates are53.7384/53.6281updates per second for2D/3D.

The eight-fit attraction comparison is now registered and running. It crosses common-graph15/300 support with uniform/p100-conditional weights in both dimensions, retaining the original native objective because learned normalization fails both audited screens. Every fit starts from its unchanged200K parent and adds100K successful updates, with250K/300K evaluation milestones. The new common-uniform15 control and historical original300K control are both required; they are not numerically interchangeable. The final126-contrast family uses100K paired bootstrap draws, with both-panel tight gains of at least one percentage point and broad/cohort/continuity retention. This is adaptive development with one inherited trajectory per dimension.

Measured-rate fitting forecast is4.140hours;20%headroom plus600seconds of setup/checkpoint allowance gives5.134hours, within the5.5-hour fit cap. The single window starts08:15:23, ends fitting at13:45:23and ends the program at14:45:23UTC. It includes input verification and will not reset. The first2Duniform15fit reports216,400total updates at55.31updates/second as of2026-10-17T08:21:27.361979+00:00. No attraction-quality checkpoint exists yet. The100K-per-fit choice distributes800Knew updates across causal contrasts; it does not replace the separately conditional constant trajectory toward1M.

An independent audit is frozen and watching for actual controller/worker/scorer exit. It will inspect all16checkpoint/model pairs and optimizer counters, independently infer eight rows per checkpoint on CPU, check both panels' metric/cohort witnesses, and replay all100K bootstrap draws by explicit query indexing plus an independent coefficient matrix. Its600-second cap stays inside the existing6.5-hour program window and adds no fit budget. Arithmetic preflight passes53fixture draws and12screen boundaries in0.056seconds; these fixture values are not attraction results.

The repaired4M/12M dense projections and independent audit are complete, inside the original08:19:57program deadline. Projection takes37.58seconds; audit1.88seconds. At budgets15/250/2000/16000,the descriptive recalls are:

| Original fit | Dense recall (%) |
| --- | --- |
| 4M2D,30Kupdates | 0.9053 /11.3747 /42.8400 /73.2947 |
| 4M3D,30Kupdates | 2.3213 /20.6573 /53.2013 /75.8253 |
| 12M2D,90Kupdates | 1.1480 /14.2747 /47.9000 /74.3480 |
| 12M3D,90Kupdates | 3.0133 /24.3960 /56.7493 /76.2520 |

These are different training sizes and doses, so this is not a controlled sample-size effect. The original density scorer now has all17currently available endpoints; its two1Mslots remain conditional. The first import failure remains recorded, and original250Kreference/query coordinates are byte-exact.

The final normalization figure shows all four recipes, both dimensions/reference panels and the54-family tight-recall intervals. Numerical and visual checks pass. The PNG is stored at `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/figures/final-both-panels-v1/normalization-final-panels.png`; the adjacentSVG is available for export.

Storage plan is168.5GiB after the new8GiB reservation; free disk420.19GiB and whole-device memory11881MiB at08:21. The library remains275entries, with the updated [NCVis note](../markdowns/0221-ncvis.md). Final5Kqueries remain sealed; no125Mprojection.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/contract.json` (SHA256`a648523804949fc44eeadb668a4a34a1c07f226c606cfb5b21355a5d6751d701`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/admission.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/audit-execution.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v2/optimizer-dose-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/deferred-native-density-v2/result-audit.json`.

## October 17, 08:24 UTC: optimizer-counter scope check

All12saved normalization checkpoints at250K/300K pass an additional optimizer-dose audit after the separate attraction qualification exposed caller-state aliasing. Model optimizer counters match each declared total; learned-scalar counters match50K/100Kupdates from their fresh initialization. Existing production workers load each checkpoint afresh in a new process, so they do not reuse the mutated caller object from the failed qualification. The audit takes1.28seconds and changes no scientific output. Artifact: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/optimizer-dose-audit-v1.json`.

## October 17, 08:41 UTC: measured marginal dose returns and the first attraction checkpoint

A new post-observation analysis compares100K→200K,200K→300K,and the difference between those gains in both dimensions, using the same5Kqueries and250Kreferences. Its54-scalar family covers all eight recall budgets plus continuity, with50Kpaired bootstrap draws. A separate coefficient contraction and explicit-query replay reproduce all draws within2.50e-16; all cohort macros are rebuilt. The21.56-second CPU analysis preserves the old trajectories and introduces no checkpoint-selection rule. The renderedPNG/SVG pass visual review.

| Original trajectory | Tight gain,100K→200K | Tight gain,200K→300K | Adjusted interval for latest gain |
| --- | --- | --- | --- |
| 2D | +0.4600pp | +0.5293pp | [+0.1589,+0.8933]pp |
| 3D | +0.9253pp | +0.2467pp | [−0.1865,+0.6798]pp |

The2Dlate gain remains positive; the3Dlate gain is unresolved under this family adjustment. The intervals for the change in tight gain include zero in both dimensions, so this does not establish a plateau or a reliable rate of future quality improvement. Gains at250candidates are smaller in the later segment in both dimensions; widest-budget point recall is still slightly higher. Latest continuity changes are+0.0000251/−0.0003286in2D/3D,and the worst original-recall cohort-macro change is+0.0001596/−0.0041783. These point changes satisfy the earlier retention tolerances but do not measure training-seed uncertainty.

The latest matched100Ksegments imply0.952hours of fitting for another100Kperhead,1.904hours for200Kperhead,and6.663hours for700Kperhead to reach1M. Adding20%plus600seconds gives1.309,2.451,and8.163hours respectively. These are compute forecasts, not quality extrapolations or new runtime admissions. Full1Mremains conditional; a bounded continuation is still informative after the active support/weight comparison and objective review. Any continuation must start from the immutable300Ksnapshots, including the2Dsnapshot rather than its later301620rolling file.

A separate analytic calculation connects this budget to the actual uniform sampler:300Kupdates draw491.4Mpositive pairs over30Mdirected edge slots, or16.38draws peredge on average. Under the statedIIDlaw, only2.31edge slots remain unseen in expectation. At1M,the mean is54.6draws peredge. Thus extra optimization is mostly repeated positive-edge exposure and additional noise sampling; it is not principally first-time coverage of that graph. This is calculated expectation, not measured trace coverage. Uniform noise also sparsely encounters any particular15-neighbor set; that arithmetic alone cannot predict the benefit of changing negative policy. The [earlier support/negative-policy factorial](../../logs/process/2026-09-14_card094-negative-support.md) remains counterevidence against assuming a ranked-negative change will help. The calculation passes an independent70-digit Decimal check against the pinned sampler source.

The first attraction milestone—common-graphuniform15,2D,250Ktotal updates—is now scored and independently audited. Tight recall is5.8227%on the original panel and1.4627%on the dense panel. OriginalB250/B2000are40.5320%/67.0773%;denseB250/B2000/B16000are16.9800%/51.3880%/74.6573%. Continuity is0.9444220734/0.9572306695. The50Kfit segment takes905.23seconds and both-panel projection10.24seconds. The30.29-second audit checks the exact250Koptimizer counter, checkpoint/export equality,eightCPUinference witnesses(maxerror3.81e-6),both panels' exhaustive metric witnesses and all cohort means. This is an interim control, not a winning candidate or final-family contrast. Training continues to300Kand the other seven cells.

At08:41,storage plan168.55GiB includes the0.05GiB marginal-analysis reservation; free disk419.92GiB. Original3Dt-SNE remains live near its1250milestone; native-init still waits for actualCPUqueue exit. Final queries remain sealed. No new paper was discovered in this turn; existing library275entries and the review remain current.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-marginal-v1/complete.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-marginal-v1/marginal-dose.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-marginal-v1/sampling-exposure-calculation-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k15-uniform-u0250000.json`.

## October 17, 08:48 UTC: larger3D t-SNE reaches1250iterations

The2M-anchor3D,p100,seed0,Barnes–Hut1250snapshot is scored and independently audited. Original-panel recall at15/250/2000candidates is20.4013%/45.9000%/62.3307%. Dense-panel recall at15/250/2000/16000is17.1000%/45.7667%/59.6000%/71.9853%. All12point estimates exceed the matched291K-anchor1250fit. This extends the support-size comparison; it is one seed on reused development queries, not a population-of-seeds claim.

Relative to its750snapshot, tight recall changes+0.0893percentage points on the original panel and+0.4953on the dense panel. Widest-budget recall changes−0.0880/−0.0053points. These descriptive point changes do not establish improvement or equivalence. The widest-budget gaps to native3D300Kremain5.6387/3.8973points. More t-SNEiterations have not yet resolved the broader-recovery tradeoff.

The fit-process clock is12246.60seconds(204.11minutes), including setup/checkpointing, versus7350.61seconds at750. Placement takes53.56seconds; dense scoring7.79seconds; independent audit1.99seconds. Audit replays full2Mmedian spacing,sixscalar mode-placement witnesses,all means/cohort macros and exhaustive-distance metric witnesses. Original/dense references have249759/1985848unique positions; complete map-tie handling is retained. PNG/SVGare rendered and visually checked. The live optimizer continues under its unchanged10:29:44CPUdeadline; its rollingpickle is not read.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/audits/p100-3d-s0-i01250.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/fits/p100-3d-s0/i01250/anchors.f32.npy` (SHA256`98c16148b4fdabeda0c940f141dd8e6d21cc37db9c74b0a279b201a93adb7b79`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/fits/p100-3d-s0/i01250/placed/evaluation-density.f32.npy` (SHA256`ecd9be3587ec3986c0cab29b74ee745555f3c52ba9430a9101b5f6898b63ea93`), and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/figures/p100-3d-s0-i01250-v2/support-comparison.png`.

## October 17, 08:52 UTC: first complete attraction control audited

The common-graphuniform15,2Dcontrol completes300Kupdates and passes its independent snapshot audit. OriginalB15/B250/B2000are5.9453%/40.8027%/67.1133%; denseB15/B250/B2000/B16000are1.4013%/17.2880%/51.8320%/74.6547%. Continuity is0.9445731926/0.9576834106. All optimizer counters equal300000, exported model weights match the checkpoint, and both-panel metric/cohort andCPUinference witnesses pass. Audit takes28.26seconds.

The historical original300K2Dcontrol has6.0253%/1.5173%tight recall, so the new control differs by−0.0800/−0.1160percentage points. This is a descriptive comparison: the first15neighbors of the common300graph and its random-draw cadence differ from the historical sampler. It confirms why both controls remain in the final126-family evaluation, without making a significance or equivalence claim. The100Kcontinuation occupies1884.84seconds including verification,loading,checkpointing and projection; the final50Kfit segment is907.94seconds.

The controller has advanced to3Duniform15(workerPID3099398); the scorer and full-family audit watcher remain live. Two of16milestones are scored and independently snapshot-audited; seven of eight fits remain. No weighting/support effect can yet be selected. Final queries stay sealed.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k15-uniform-u0300000.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/fits/2d-k15-uniform/complete.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/controller-progress.json`.

## October 17, 09:14 UTC: bounded combination study and LAMP literature review

The 3D common-graph uniform15 control reaches 250K updates and passes its independent checkpoint/inference/metric audit. Original B15/B250/B2000 are 9.4440%/45.7147%/67.6680%; dense B15/B250/B2000/B16000 are 3.2373%/25.8267%/57.3773%/75.6480%. Continuity is 0.9557074722/0.9676706931. The audit takes 29.47 seconds. This is the third of16 milestones, with no final support/weight comparison yet; the original eight-fit GPU queue continues.

A separate CPU study registers the learned-logit300K models with the previously tested 2× local movement cap, in both dimensions. It projects their same2M training anchors, reuses the existing source-neighbor lookup and mode rule, and measures both reference panels. Controls are learned direct, original direct, and original plus the same cap. Three comparisons and a factorial interaction per dimension give72 scalar contrasts over nine metrics, with100K shared paired-query resamples. Both direct-control comparisons retain the existing one-percentage-point tight-gain screen and broad/cohort/continuity guards. A separate complementarity screen requires at least0.5 points of widest-budget gain over original-cap2 on both panels, positive family-adjusted lower bounds, and retained tight/broad/cohort/continuity scores. The combined candidate must pass all three comparisons; no automatic promotion follows.

The factor represents the whole learned-logit training branch, including its noise law and removal of native fog/tanh caps. An interaction here does not isolate the learned scalar. This is an adaptive development follow-up, registered after observing the previous two studies; final queries remain sealed. Unbounded learned-mode maps are intermediates and are not scored as additional candidates.

Preparation initially failed to import the repository package before creating any study or frozen code. Adding the repository root to the new source fixed script entry; the single frozen scientific run starts09:10:29 with an unchanged30-minute window. Its numerical and resource preflight passes: projected CPU costs155.47/146.06 seconds for the two anchor sets, forecast1052.29 seconds including headroom and scoring/audit allowance. Eight CPU/GPU witnesses per model pass the existing1e-5 absolute/relative tolerance. Storage plan increases from168.55 to169.55GiB; actual free disk was419.49GiB at09:09. No GPU allocation is added.

The library adds [0275, LAMP](../markdowns/0275-lamp-local-affine-projection.md), bringing the count to276. The paper's control-based affine mapping is relevant to an alternative placement method, but its author Python implementation at commit79dc3e1 uses dense point-by-control distances, inverse rather than inverse-squared distance weights, and fixed2D operations despite a dimension argument. Source inspection is recorded in a [pinned audit](./2026-10-17-lamp-source-audit.json); it is not installed or executed. No LAMP experiment is registered. The dense-matrix memory estimate in the note is an explicit calculation, not a measured allocation. The library distinguishes LAMP from our local-cap rule.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/preflight.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k15-uniform-u0250000.json`, `gsv:/home/enjalot/code/latent-labs/research/markdowns/0275-lamp-local-affine-projection.md`.

## October 17, 09:21 UTC: both attraction controls complete and audited

The common-graph uniform15 3D control completes300K updates and passes its independent audit in31.96 seconds. Original B15/B250/B2000 are9.8000%/46.0653%/67.8293%; dense B15/B250/B2000/B16000 are3.2373%/26.3573%/57.8493%/75.8080%. Continuity is0.9553498834/0.9670383716. The last50K fit segment takes917.91 seconds; cumulative100K fitting1823.14 seconds, with12.54 seconds for the last both-panel projection.

Against the historical original300K 3D model, tight point estimates differ+0.0760 percentage points on the original panel and−0.1067 on the dense panel. This is descriptive, with no significance or equivalence claim. Both controls remain required in the eventual126-contrast family. Four of16 milestones are now independently audited, and both common-uniform15 fits are complete. The GPU queue has advanced to2D weighted15, around52 successful updates per second initially. The remaining six fits and final-family audit are pending. The separate CPU combination is calculating its comparisons; no combined result is declared yet.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k15-uniform-u0300000.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/fits/3d-k15-uniform/u0300000/complete.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/controller-progress.json`.

## October 17, 09:24 UTC: learned-logit plus bounded placement passes in3D

The fixed cap2 combination completes and passes its independent audit. The3D candidate passes all three registered comparisons; the2D candidate fails. This is a development result from the existing5K queries and one pair of fitted trajectories, not held-out confirmation.

| Model and placement | Original B15 | Original B2000 | Dense B15 | Dense B16000 |
| --- | --- | --- | --- | --- |
| 2D original-direct | 6.0253% | 67.2053% | 1.5173% | 74.8840% |
| 2D original-cap2 | 6.4467% | 67.2293% | 2.1120% | 74.9707% |
| 2D learned-direct | 5.9053% | 67.6627% | 1.5307% | 75.6360% |
| 2D learned-cap2 | 6.5920% | 67.7307% | 2.2147% | 75.7120% |
| 3D original-direct | 9.7240% | 67.9693% | 3.3440% | 75.8827% |
| 3D original-cap2 | 11.4640% | 67.8707% | 6.1320% | 76.0013% |
| 3D learned-direct | 10.1773% | 68.9613% | 3.4667% | 76.8627% |
| 3D learned-cap2 | 12.0227% | 68.8973% | 6.6240% | 77.0187% |

For3D, the combined model improves tight recall over original direct by2.2987 percentage points on the original panel and3.2800 on the dense panel. The72-family adjusted intervals are[1.7846,2.8164] and[2.8200,3.7573] points. Against learned direct, tight gains are1.8453/3.1573 points and both family lower bounds are positive. All wider-budget, cohort-macro and continuity point guards pass against both direct controls.

Against original-cap2, widest-budget recovery improves1.0267/1.0173 points, with adjusted intervals[0.4907,1.5550]/[0.4326,1.6107]. This clears the new0.5-point practical complementarity threshold and positive-lower-bound requirement. Tight recall also rises0.5587/0.4920 points, while retention guards pass. The tight interaction intervals include zero on both panels: the result supports combining these two existing benefits, without establishing an additional interaction benefit. The training factor includes the entire learned-logit branch; it does not isolate the scalar or reverse the failed standalone-normalization comparison.

For2D, tight gains over original direct are0.5667/0.6973 points, below the one-point threshold. Against original-cap2, the original widest-budget gain interval includes zero. All point retention guards pass, but no2D candidate is accepted by this screen. No further cap grid is admitted by this contract.

The3D combination still trails the same-anchor3D t-SNE1250 snapshot in tight recall:12.0227%/6.6240% versus20.4013%/17.1000%. It retains higher widest-budget recovery:68.8973%/77.0187% versus62.3307%/71.9853%. This narrows the local gap while preserving broad recovery; it does not eliminate the tradeoff or establish full125M behavior.

Total CPU time is669.19 seconds(11.15 minutes), including61.09 seconds of audit. Peak RSS is1.326GiB, and retained study data before the figure is205.13MiB. The cost excludes prior model fitting and source-neighbor lookup construction. The audit replays all capped coordinates, full-anchor bandwidths, scalar mode and exhaustive radius witnesses, model inference, both-panel metric/cohort witnesses, all72 contrasts,100K explicit-query bootstrap draws and decisions. Maximum bootstrap discrepancy is3.12e-16. The worker exits, and the PNG/SVG pass visual review. Frozen scientific outputs are preserved.

The existing [NCVis note](../markdowns/0221-ncvis.md) is updated with this local follow-up and its limitations. The new [LAMP note](../markdowns/0275-lamp-local-affine-projection.md) remains a source-reviewed future alternative, with no implementation run. Library count276. The GPU attraction family continues; the final5K queries remain sealed and no125M projection has started.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/summary.json` (SHA256`8a4e2d44e09a47cbf16dd2afd7515bbef5760daab1277c7c496323a8e08185b4`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/result-audit.json` (SHA256`422d0e081e0f25e5bdccee326f2080ddd01d360bdde02e91f2485b63937cfb2b`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/figures-v1/combination-recall.png`.

## October 17, 09:41 UTC: next dose segment prepared; first weighted checkpoint audited

A complete runtime package is prepared for an unchanged-objective300K→400K continuation in both dimensions, with both reference panels, independent state/metric/bootstrap checks and updated dose curves. It delegates training to the exact frozen worker used before the pause; no sampling, loss, optimizer, scaler or RNG logic changes. New branch directories will start from byte-identical immutable300K checkpoints, including the2D snapshot rather than its301620 rolling race. The existing writer's atomic replacement is tested on this filesystem to preserve the source inode after a hardlink is seeded.

The CPU preparation passes in24.84 seconds. Both checkpoint/export pairs agree, all optimizer counters equal300K, states are finite, serialized RNG states are present, and eight CPU/GPU inference witnesses per dimension pass. Maximum absolute differences are2.86e-6/9.54e-7. This is a state and execution-preparation check, not a newly run GPU restart or400K quality result. A real invocation of the frozen controller without its required review decision refuses admission before creating any branch, window or terminal result; the current GPU compute PID3149055 remains unchanged.

The prospective comparison is400K minus its matching300K baseline in each dimension:18 scalar contrasts covering original B15/B250/B2000/continuity and dense B15/B250/B2000/B16000/continuity, with50K paired resamples. It reports the existing one-point tight-gain screen and broader/cohort/continuity guards, without using that screen as an automatic further-dose decision. All100K–400K original-panel points and available dense300K/400K points will appear in the curves; no quality extrapolation is plotted.

The measured previous100K segments predict3426.85 seconds of fitting for both heads.20% headroom plus600 seconds gives4712.22 seconds(78.54 minutes). The prepared limits are90 minutes for GPU work and two hours including scoring/audit/rendering, with the original campaign deadline still binding. No GPU admission, new window or continuation branch exists yet. A recorded review of the final attraction comparison—or its documented terminal failure—and actual exit of that queue, scorer and audit watcher are required before launch.1M remains conditional; this package authorizes no automatic extension beyond400K. The3GiB storage reservation increases the conservative plan to172.55GiB; free disk is about418.87GiB.

The first weighted15 checkpoint,2D at250K, is independently audited in28.80 seconds. Original B15/B250/B2000 are5.9373%/40.4333%/66.8160%; dense B15/B250/B2000/B16000 are1.4440%/16.9867%/51.6000%/74.5920%. Continuity is0.9437888324/0.9573581796. Against common-uniform15 at the same dose, tight point changes are+0.1147/−0.0187 percentage points. These are interim descriptive differences, not the registered final126-contrast comparison or a selected weighting result. Five of16 milestones are audited; the weighted2D fit continues to300K and the remaining cells remain queued.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/contract.json` (SHA256`8eab03ccff63155acb8c33823bfe19eb2ff5e729be9f7b3ad8eb4e0863932bd1`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/preparation.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/admission-refusal-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k15-weighted-u0250000.json`. No new literature entry is needed for this execution preparation; the library remains276 summaries. Final queries remain sealed.

## October 17, 10:00 UTC: weighted2D endpoint audited; one2D movement-dose follow-up

The weighted15 2D branch reaches300K and passes its28.67-second independent checkpoint/state/metric audit. Original B15/B250/B2000 are5.9693%/41.0187%/66.6880%; dense B15/B250/B2000/B16000 are1.4747%/17.2680%/51.8493%/74.3107%. Relative to the matching common-uniform15 control, tight changes are+0.0240/+0.0733 percentage points, and widest-budget changes are−0.4253/−0.3440 points. These descriptive changes do not establish a winning weighting rule; the registered126-contrast family is still pending. Six of16 milestones are independently audited. The3D weighted fit is active, with300-neighbor branches still queued.

A separate prospective2D movement-dose study is now registered and running on CPU. It tests exactly one new multiplier,4× the distance to the15th fixed training-anchor coordinate, in both the original and whole learned-logit branches. Direct and2× maps remain fixed controls. Both primary tight gains must reach one percentage point with positive family-adjusted lower bounds; incremental gains over each branch's2× control must have positive lower bounds. Broader recall, continuity and all12-budget cohort-macro guards remain in force. Seven nine-metric contrasts, including a descriptive incremental interaction, share100K paired resamples. This adaptive follow-up does not change the earlier combination's separate complementarity screen or authorize a further cap grid. No new source search or neural training is needed.

The frozen plan allows600CPU seconds including audit, four threads,4GiB RSS and0.25GiB additional storage. The conservative campaign plan is172.80GiB, with about418.6GiB free. Training-anchor, evaluation-role, prior geometry, truth and control-score hashes are bound before generating new maps; scalar cap cases, contrast coefficients, bootstrap equivalence and screen boundaries pass preparation. The current3D t-SNE fit remains under its original10:29:44UTC deadline. Native400K continuation remains prepared but unadmitted pending the attraction-family review. No new paper was discovered in this step; the library remains276 entries, final queries remain sealed, and no125M projection has started.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/contract.json` (SHA256`eb018b5232bebafdc2b9df488d73f90c7980860fb0d2439e0756acce369af934`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/execution.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k15-weighted-u0300000.json` (SHA256`e3ee2e25727870310dbfb440108c49a22c0aa77e960746d78984ec7b133351b3`).

## October 17, 10:02 UTC: larger 2D cap fails the cross-panel screen

The single 2D cap4 follow-up is complete and independently audited. Neither the original nor learned-logit branch passes its registered screen. The larger allowance raises dense-panel tight recall but does not deliver the required one-point gain on the original panel.

| 2D model and allowance | Original B15 | Original B2000 | Dense B15 | Dense B16000 |
| --- | ---: | ---: | ---: | ---: |
| Original direct | 6.0253% | 67.2053% | 1.5173% | 74.8840% |
| Original cap2 | 6.4467% | 67.2293% | 2.1120% | 74.9707% |
| Original cap4 | 6.4980% | 67.1600% | 2.9436% | 74.9373% |
| Learned direct | 5.9053% | 67.6627% | 1.5307% | 75.6360% |
| Learned cap2 | 6.5920% | 67.7307% | 2.2147% | 75.7120% |
| Learned cap4 | 6.4373% | 67.6387% | 2.9253% | 75.6187% |

Original cap4 versus direct gains 0.4727 / 1.4262 percentage points in tight recall on original / dense panels. The 63-family intervals are [0.1071, 0.8444] / [1.1356, 1.7221] points. All point retention guards pass, but the original-panel practical threshold fails. Compared with cap2, original-panel tight gain is only 0.0513 points, with interval [−0.2191, 0.3155], so the incremental screen also fails. Its original B250 and dense B2000 point losses versus cap2 remain just inside the half-point retention limit; their intervals are negative. Passing the point guard does not establish no loss.

Learned cap4 versus its own direct model gains 0.5320 / 1.3947 points in tight recall and passes point retention, again missing the original-panel practical threshold. Compared with its cap2 control, original tight recall falls 0.1547 points and original B250 falls 0.5587 points, exceeding the allowed half-point loss. Original B250 also falls 0.5647 points versus original direct. The incremental interaction intervals include zero on both tight metrics. The whole training branch remains the factor; this does not isolate normalization.

The result supports keeping the earlier 3D cap2 combination as the stronger development candidate and does not justify a further 2D cap sweep. No earlier contract or result is rewritten, no candidate is automatically promoted, and final queries remain sealed. The original 250K and dense 2M panels are both needed: selecting only the dense tight metric would conceal the failed cross-panel screen.

The CPU run takes 76.90 seconds, including 49.15 seconds of independent audit. Peak RSS is 617.24 MiB; retained study data before figures is 82.19 MiB. This excludes earlier model fitting, anchor inference and source lookup. All new coordinates are reproduced exactly, six exhaustive radius witnesses per branch pass, all six cells' metric/cohort witnesses pass, and all 63 contrasts, 100K paired resamples and decisions replay. Maximum bootstrap discrepancy is 2.08e-16. The process has exited, and the PNG/SVG pass visual review. Conservative storage plan stays 172.80 GiB, with about 418.6 GiB free.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/summary.json` (SHA256 `619c4621486c71b7fcef5876a0c3b5c886eb69d9fba55b3b07bd569ca2447866`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/result-audit.json` (SHA256 `3e9fea2c649db36080b22da94c134ec480ec946e57def8af5c3f4175336220be`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/figures-v1/movement-dose.png`.

## October 17, 10:13 UTC: seventh checkpoint audited; terminal t-SNE accounting qualified

The 3D weighted15 branch's 250K checkpoint passes its 29.65-second independent audit. Original B15/B250/B2000 are 9.3280% / 45.6560% / 67.4200%; dense B15/B250/B2000/B16000 are 3.0533% / 25.4560% / 57.2747% / 75.5867%. Continuity is 0.9548678258 / 0.9675200296. Against the common-uniform15 control at the same dose, tight point changes are −0.1160 / −0.1840 percentage points. These are interim descriptive results; the final 126-contrast comparison remains pending. Seven of 16 milestones are now independently audited, and the fit continues toward 300K.

The current 3D t-SNE fit is unlikely to finish 2,250 iterations within its unchanged 10:29:44 UTC deadline. A small training-only diagnostic now qualifies a way to distinguish its legacy worker's saved iteration count from actual completed updates. Installed openTSNE prints each 50-step completion after applying the 50th update, whereas its interruption callback runs before the numbered update. Ordered call-start/completion lines therefore distinguish a saved completed block from an interruption at exactly step 50, where the old worker's reported count is one too high.

Four 512-anchor Barnes–Hut cases cover ordinary 50 updates and interruption at callbacks 5, 20 and 50. Coordinates, optimizer gains/update and affinity arrays match explicit runs of 50, 4, 19 and 49 updates respectively; after serialization, each continues exactly to 100. Combined-block, older atomic-checkpoint and malformed-log checks also pass. The diagnostic uses four CPU threads and takes 6.91 seconds; it reads no live checkpoint and computes no quality scores. The 0.05 GiB reservation brings the storage plan to 172.85 GiB.

This qualifies the decoder, not the current production checkpoint. Any later continuation must first wait for actual process exit, hash and inspect the stable checkpoint, validate the complete single-attempt log and original fit binding, and record a separate bounded continuation decision. No continuation is registered or launched by this diagnostic. The queued native-initialized experiment keeps its place after the existing CPU queue. The GPU family, original t-SNE deadline and native400K preparation are unchanged. Final queries stay sealed; literature count remains 276, with this implementation detail appended to the existing openTSNE note.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-terminal-accounting-v1/complete.json` (SHA256 `1f58c5999ef316e60a64351a06d5ce5899bb4facbfd72ae90e8f681b9b076b8a`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-terminal-accounting-code-v1/manifest.json` (SHA256 `9744350e6cc404247fad2d2d217ab8b8a4860b3fa58ad57077b61f0af3b5b19a`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k15-weighted-u0250000.json` (SHA256 `64849fd0205fa8ca8593d9e003e6d3e7926c51783a79f66ca808e7ea640df4dd`).

## October 17, 10:27 UTC: weighted15 endpoints complete; bounded 3D t-SNE completion prepared

Both weighted15 branches now have independently audited 300K endpoints. The 3D endpoint gives original B15/B250/B2000 of 9.5800% / 45.6640% / 67.2907%, and dense B15/B250/B2000/B16000 of 3.0733% / 25.7787% / 57.4680% / 75.5080%. Continuity is 0.9546544729 / 0.9669160057. Relative to common-uniform15 at 300K, tight point changes are −0.2200 / −0.1640 percentage points; original widest recovery falls 0.5387 points. Its checkpoint, inference and metric audit takes 29.33 seconds. Eight of 16 milestones are audited. The 2D uniform300-neighbor branch is now running; the complete 126-contrast support/weight comparison remains pending.

A complete successor runtime is prepared to finish the original 3D p100/PCA t-SNE trajectory at 2,250 actual updates if the current shared six-hour window ends first. The original run, deadline and result remain separate. The new runtime preserves the existing coordinates, joint affinity matrix, optimizer gains and momentum. Before any continuation fitting, it requires a recorded review of the original terminal result and stable checkpoint/log hashes, actual exit of all baseline processes, and then actual exit of the queued native-initialized experiment and its audit watcher. That queued experiment keeps priority.

The package qualifies the parent count using the tested ordered-log decoder, checks bindings and affinity witnesses, and runs a full 2M-state exact restart canary: two updates versus one update, serialization, and one more update. Canary updates are discarded. Only after that passes can a fresh load of the unchanged parent continue. The runtime allows 300 seconds for qualification within a two-hour fit window, then an independent final-checkpoint audit, both-panel scoring and a separate metric/bootstrap audit. The total window is 2.5 hours, still bounded by the original campaign deadline; no retry renews it. Admission also requires a forecast based on the slowest of the most recent five complete 50-step blocks, with 35% headroom and 180 seconds.

The registered endpoint comparison is against the existing 1,250-step map, native300K inference, and learned-logit plus cap2. All 12 recall budgets, cohort macros and continuity are measured. Three nine-metric contrasts share 50K paired resamples in a family of 27. The earlier-dose comparison is descriptive; the native-reference screens report the existing one-point tight-gain and broader/cohort/continuity criteria. No automatic promotion or further extension is included. Original and dense recall curves will be exported as PNG/SVG after audit.

Both interpreter import checks, syntax validation, hand-calculated contrast coefficients and explicit-versus-frequency resampling checks pass. A real invocation without the required terminal review refuses before writing any execution window, fit directory or terminal result. No live checkpoint has been opened, no production restart canary has run yet, and no new fit is admitted. The 25 GiB reservation covers new checkpoint writes and increases the conservative storage plan to 197.85 GiB; free disk is about 418.4 GiB. Native400K continuation remains separately prepared and awaits the final GPU attraction-family review. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/contract.json` (SHA256 `42f67bbf31564ad335bb355ae8f88e020399d15210631be2bb5437db651bd6fe`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-code-v1/manifest.json` (SHA256 `6ce0d0c392316af8baf06c4647ca9395485e56b7407c2ca030f37aad2a3ba80b`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/preparation-checks.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k15-weighted-u0300000.json` (SHA256 `ad14c13b0063e39fe86d11823c636d76b2b16884615464bd5d40a71b63b41e8f`).

## October 17, 10:36 UTC: original t-SNE window ends; initialization starts and 3D completion queues

The original shared t-SNE window has ended. Its 3D worker checkpoints cleanly and exits with code0; the fit remains incomplete because the 2,250-step snapshot was not reached. The scorer and controller also exit, preserving five audited/scored snapshots out of the six planned. The original summary is left incomplete. The checkpoint save finishes 19.63 seconds after the fit deadline, within the controller's existing 45-second termination grace; this is recorded explicitly rather than extending or resetting the six-hour window.

A separate inspection runs only after all original processes exit. The stable pickle reports1,895 iterations, while the ordered log shows37 completed50-step blocks and an interrupted callback45 in the next block. The actual state therefore contains1,894 completed updates. Binding, NumPy/openTSNE versions, finite coordinates/optimizer arrays, the joint-matrix shape and mass, and unchanged file hashes/inode/mtime all pass. The inspection takes17.62 seconds and peaks at10.61GiB RSS. It reads the terminal checkpoint; it does not run optimization or compute quality scores.

There are356 actual updates left to reach2,250. Their forecast is4,935.69 seconds(82.26 minutes), including35% headroom and180 seconds, which fits the separately prepared two-hour fit window. A recorded review admits that bounded completion subject to the full-state restart canary and queue/resource checks. Controller3250707 is confirmed live and waiting for actual native-init controller, fit/scorer and audit-watcher exit. No new fit window exists yet, and the full2M restart canary has not run. The original checkpoint remains unchanged.

The native-initialized2D t-SNE fit starts at10:30:09UTC after the original queue exits. Its fit deadline is12:00:09 and whole-program deadline12:30:09. Worker3246722 is confirmed optimizing. GPU worker3236546 continues the2D uniform300-neighbor branch. Thus the initialization test retains its place and the3D completion follows it; GPU attraction and the pending native400K review stay independent. The conservative storage plan remains197.85GiB. Free disk is about408GiB after the new initialization checkpoint is written, within its existing reservation. Final queries remain sealed and no125M projection is started.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/terminal-parent-review.json` (SHA256 `bc27233d688502a7aa9e0227021f89e9dadfd7504c1b93ecb7f8966e5cf89930`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/decision.json` (SHA256 `8445e811528616f5066db8757f89209b4580a25a14ca453fdc71b28cca73a672`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/window.json`.

## October 17, 10:40 UTC: first uniform300 checkpoint loses local and broader recovery

The first broad-support checkpoint, 2D uniform300 at 250K total updates, passes its independent 31.33-second state/inference/metric audit. Original B15/B250/B2000 are 4.4827% / 36.3827% / 66.5920%; dense B15/B250/B2000/B16000 are 0.9480% / 12.9987% / 45.4400% / 73.2013%. Continuity is 0.9461418183 / 0.9563085644.

Against the common-uniform15 control at the same dose, tight point changes are −1.3400 / −0.5147 percentage points on original / dense panels. Original B250 falls 4.1493 points, and dense B250/B2000/B16000 fall 3.9813 / 5.9480 / 1.4560 points. This interim result supplies no evidence that simply widening uniform attraction fixes the gap. It is only 50K updates after the inherited200K parent; the registered300K endpoint and weighted300 branches are still pending. No early stopping or final-family conclusion is introduced. Nine of16 milestones are audited.

**Machine:** GSV
**Asset:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k300-uniform-u0250000.json`. The native-initialized2D t-SNE fit remains active, with the reviewed3D completion queued behind it. Final queries remain sealed; storage plan197.85GiB and literature count276 are unchanged.

## October 17, 10:52 UTC: LargeVis source review separates attraction, noise and dose

The existing LargeVis entry0032 is corrected against the primary paper and author code at commit `feb8121e8eb9652477f7f564903d189ee663796f`. The paper reports fitted2D layouts and label-neighbor classification, not held-out OpenAlex neighbor recovery or a learned transform. The previous note's incomplete authorship and unsupported benchmark/scalability claims are removed. The source audit records file hashes, weighted-degree noise, the stabilized/clipped coordinate updates and the code's20-billion-positive-edge default at2M vertices. Those are individual coordinate-edge samples, not neural minibatch updates.

The sampling review rules out a spurious missing-symmetrization proposal. For row-normalized conditionals C and symmetric attraction loss L, `sum(C/N * L) = sum((C+C.T)/(2N) * L)`. Our weighted300 arm therefore already has the corresponding expected symmetric attraction, up to its independently bounded CDF rounding. An exact rational asymmetric-conditional witness passes. Ordered source marginals and coupled negatives can differ; complete losses, neural versus free-coordinate optimization and trajectories are not equivalent. No new GPU arm is introduced by this observation.

A separate analytic calculation qualifies the dose comparison:100K added updates supply163.8M positive draws. Under independent uniform sampling, expected directed-edge coverage is99.5746% for2M×15 versus23.8907% for2M×300. At50K it is93.4781% versus12.7594%. These expectations concern only the new segment, not inherited exposure or actual draw traces. Coverage is neither a convergence requirement nor a prediction that more updates will improve quality. The fixed-pair-budget factorial remains useful, and its weighted300 endpoints remain pending. No1M extension follows from the paper's sample count.

The [LargeVis note](../markdowns/0032-largevis.md) and [source audit](./2026-10-17-largevis-source-audit.json) preserve these distinctions. Literature count276 is unchanged. At10:52, the2D uniform300 fit is finishing its300K endpoint; native-initialized t-SNE has passed1,250 iterations, with3D completion still waiting for its actual exit and audit. Roughly407.5GiB remains free. The final5K queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-labs/research/markdowns/0032-largevis.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-largevis-source-audit.json` (SHA256 `6ba7af8e85ec83b06045cff879c4fa7047a1bf63e08eb32c9812bb5c998638da`).

## October 17, 10:54 UTC: uniform300 2D endpoint remains below its matched control

The 2D uniform300 branch finishes at300K total updates and passes its independent state, inference and metric audit in27.81 seconds. Its100K added fit takes1,752.87 seconds(29.21 minutes), with163.8M successful positive draws. Original B15/B250/B2000 are4.4347% /36.4560% /66.9800%; dense B15/B250/B2000/B16000 are0.9453% /13.0200% /45.6307% /73.5413%. Continuity is0.9470295547 /0.9573167257.

Against common-uniform15 at the same300K endpoint, tight point changes are−1.5107 /−0.4560 percentage points on the original/dense panels. Original B250 falls4.3467 points; dense B250/B2000/B16000 fall4.2680 /6.2013 /1.1133 points. The extra50K segment from250K increases widest-budget recall by0.3880 /0.3400 points but does not recover tight recall. These are descriptive checkpoint comparisons; the registered126-contrast family and weighted300 endpoints are still pending. No final-family inference, early stopping or automatic dose extension is introduced.

Ten of16 milestones are now independently audited. The controller observes actual exit of the completed2D worker and starts3D uniform300, worker3274477. The native-initialized2D t-SNE fit remains active beyond1,300 iterations; reviewed3D completion is still queued behind its fit, scoring and audit. Native400K remains prepared and unadmitted pending the attraction-family review. Final queries remain sealed.

**Machine:** GSV
**Asset:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k300-uniform-u0300000.json` (SHA256 `f12afa25f9c0c0b48f948e41d2167677d6ced3ebc7b8ac358808316707eda6c6`).

## October 17, 11:01 UTC: final attraction figures prepared behind the complete-family audit

A separate frozen renderer is ready for the attraction study's final300K endpoints. It will plot all12 recall budgets on both panels in2D/3D, with the historical recipe and common-uniform15 controls alongside the three candidate laws. A second figure will show tight-recall differences against both controls using the existing100K paired-query resamples and126-contrast family intervals. All126 contrasts will also export to CSV, with the plotted means and gate outcomes in JSON. No new scores, resamples, contrasts or selection rules are introduced.

The renderer requires the complete terminal result, passing independent result audit, passing audit-watcher terminal receipt and actual exit of captured controller/scorer/audit processes. It binds the comparison, audit, score receipts and per-query arrays by hash, recomputes only displayed means, and checks those means against the audited contrasts. It has a120-second CPU allowance inside the existing study deadline, a2GiB RSS cap, the150GiB disk floor and16GiB available-host floor. Its25MiB output allowance is covered by the existing8GiB study reservation; the overall197.85GiB storage plan is unchanged. Existing figures cannot be overwritten.

Syntax/import checks, repository-to-frozen byte identity and all four historical-control panel loads pass. An actual invocation refuses because the complete family is absent, before creating an output directory. Preparation takes0.59seconds. The final render and manual PNG inspection remain pending; no render watcher or new fit is launched. GPU3D uniform300 and native-initialized2D t-SNE remain live. At11:00UTC they are near226K updates and1,650 completed iterations respectively; free disk is407.29GiB. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-final-figure-code-v1/manifest.json` (SHA256 `4541c2a5c1e461424f8a0e9f4dba90636dc40e17c691d82d13403093b078f2cc`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/final-figure-execution.json` (SHA256 `571c4fc2d4e045f5db043b73d232838bdae228f29071747ae55c50084aedd298`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/final-figure-preparation.json` (SHA256 `bf5e5689e2748acd439cf872d1a8469b58182c8b82069e8a1320038e7a3b8ddc`).

## October 17, 11:10 UTC: 3D uniform300 trades tight recovery for widest-budget recovery

The3D uniform300 checkpoint at250K total updates passes its independent state/inference/metric audit in27.29seconds. Original B15/B250/B2000 are8.1040% /44.0987% /69.4813%; dense B15/B250/B2000/B16000 are2.4480% /22.1760% /54.1720% /75.8653%. Continuity is0.9592903411 /0.9677983322.

Against the common-uniform15 checkpoint at the same250K dose, tight point changes are−1.3400 /−0.7893 percentage points. Original B250 falls1.6160 points and dense B250/B2000 fall3.6507 /3.2053 points. The widest original/dense budgets rise1.8133 /0.2173 points. Thus uniform broad support does not give an across-budget improvement at this interim checkpoint. These are descriptive changes after50K adaptation; the300K endpoint, weighted300 arms and final126-contrast comparison remain pending. No early stop or final-family conclusion is introduced.

Eleven of16 milestones are independently audited. GPU worker3274477 continues the3D uniform300 fit toward300K. Native-initialized2D t-SNE remains live beyond2,000 iterations, with the reviewed3D continuation still queued. The prepared final-family figure renderer and native400K continuation remain unlaunched. Final queries remain sealed.

**Machine:** GSV
**Asset:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k300-uniform-u0250000.json` (SHA256 `2710d9e444e04b05c56d5b12ff595365ce5e64bb0653277c042a6bc4da212232`).

## October 17, 11:16 UTC: saved12M parents support a possible matched-update comparison

A CPU-only inspection confirms that both original12M models retain valid90K model, optimizer, scaler and RNG states. Their model exports agree exactly with checkpoints, all optimizer counters are90K, model-state hashes match the original receipts, and tensors are finite. The original native recipe and source-code hashes match the2M recipe. The12M training IDs contain the2M/4M prefixes exactly and are disjoint from both fixed reference panels and the5K development queries. Final-test IDs are excluded. Existing qualified-selection receipts supply the vector-family exclusion evidence; this inspection rechecks IDs, not vector families, and does not rehash the full source-vector store or read evaluation coordinates.

Continuing both12M heads from90K to300K would add210K updates per head. Extrapolating the October15 measured rates gives6824.05seconds(1.896hours) for both fits, or8788.86seconds(2.441hours) with20% headroom and600seconds. The historical whole-device peak is21.254GB, below30GB. These are a historical-rate forecast and historical memory observation, not a fresh GPU qualification or quality prediction.

This could compare larger training support with the existing2M300K models at the same successful-update budget. It would still compare existing pipelines: the12M spill graph has99.388% audited strict recall, versus about99.844% for the2M graph, and graph construction and per-point exposure differ. It is not an isolated causal estimate of sample count. Earlier2M/4M30K comparisons were close and do not establish that more support will help.

The inspection passes in1.38seconds with1224.8MiB peak RSS. No GPU is used, no quality scores are computed, no new storage is reserved and no training runtime or fit is admitted. Fresh GPU restart qualification, a concrete comparison contract and a recorded post-attraction-family resource/priority review would still be required before launch. The2M400K package remains the already-prepared dose continuation;1M remains conditional.

Meanwhile, native-initialized2D t-SNE completes2,250 iterations at11:13:41UTC after2,611.77seconds(43.53minutes). Its fit worker exits and scorer3301687 is confirmed live. The3D t-SNE completion keeps waiting for scoring and audit exit. GPU3D uniform300 continues toward300K. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/size-dose-feasibility-v1/complete.json` (SHA256 `807dcb9134119d3b8457c43c92b4eacbc8edf65d20a1b69fd5357c755eb27deb`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/size-dose-feasibility-code-v1/manifest.json` (SHA256 `1ced0b0a6be316e582dd5c90c155847a45fb76abb6fe3673470f1a08ca31b446`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/fit/progress.json`.

## October 17, 11:23 UTC: neural initialization fails the recovery screen;3D restart passes

Native-initialized2D t-SNE completes all three registered snapshots. Fitting takes2,611.77seconds(43.53minutes), scoring167.85seconds and independent audit24.26seconds. The audit checks the full training-anchor median spacing, scalar placement witnesses, both panels' recall/continuity witnesses and cohort means, and explicitly replays the50K paired-query bootstrap with the54-contrast correction. Maximum bootstrap floating-order difference is4.33e−15. All three candidates fail the registered screen.

| Iterations | Original B15 | Original B250 | Original B2000 | Dense B15 | Dense B250 | Dense B2000 | Dense B16000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|750|17.4027%|44.7333%|59.8480%|13.0727%|42.0093%|57.8493%|69.4400%|
|1,250|18.3496%|44.4040%|59.7933%|14.0587%|43.2301%|57.8333%|69.4467%|
|2,250|18.8611%|44.0840%|59.7240%|14.9613%|43.6640%|57.6453%|69.5013%|

At2,250, tight gains over direct native300K are+12.8358 /+13.4440 percentage points, but widest-budget changes are−7.4813 /−5.3827 points. The worst cohort-macro change is−8.4588 points. Both continuity point-retention guards pass, which does not erase the recall/cohort failures. Original/dense continuity is0.9405137957 /0.9552708914.

Against PCA at the same2,250 iterations, original/dense tight changes are−0.0469 /+0.0493 points, with family95 intervals[−0.3577,+0.2638] /[−0.2999,+0.3990]. Widest changes are−0.0427 /+0.1680 points, intervals[−0.6358,+0.5587] /[−0.4289,+0.7659]. These unresolved differences are not equivalence. The test uses neural coordinates rescaled to first-axis standard deviation1e−4 with matched jitter,250 early-exaggeration and2,000 normal updates. It does not test normal-phase-only refinement from an established coordinate scale, other schedules, or training-seed variation. No further initialization fit is registered.

The six-panel PNG/SVG and all54 contrasts asCSV are exported. Manual PNG inspection passes: labels and captions are legible, all budgets are visible and the near-overlap of PCA/native curves is accurately represented. The existing initialization library notes0003/0267 now include this result; library count276 is unchanged. Final test queries remain sealed.

After verified native-init controller/scorer/audit exit, the3D continuation opens its window at11:17:10UTC: fit deadline13:17:10, whole-program deadline13:47:10. The full2M two-update versus one-update/pickle/one-update restart canary passes exactly, with unchanged parent state and affinity fingerprints. Qualification takes101.44seconds and peaks at21.25GiB RSS; its updates are discarded. Worker3309162 is confirmed live continuing from1,894 actual updates toward2,250. The original six-hour t-SNE result remains incomplete and unchanged.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/summary.json` (SHA256 `c7372cf14078c9ef84f0a098f9def3b979478d938a1b0abcf7677dbc06c06290`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/result-audit.json` (SHA256 `57133b7256dbbd085c3c97f56cb3e8cde9db6d0c1dc1fd445544609421cfbb02`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/figures-v1/native-initialization-recall.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/figures-v1/visual-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/parent-qualification.json` (SHA256 `6f8ecb2f398858f5f17500261283d90c69b14aa29da8f2548ccf4a424be10efa`).

## October 17, 11:26 UTC: both uniform300 endpoints audited; weighted300 begins

The3D uniform300 endpoint at300K passes its independent state/inference/metric audit in29.61seconds. Original B15/B250/B2000 are8.1467% /44.1547% /69.5013%; dense B15/B250/B2000/B16000 are2.5627% /22.4173% /54.2120% /76.0027%. Continuity is0.9595479521 /0.9682325885.

Against the matched uniform15 endpoint, tight point changes are−1.6533 /−0.6747 percentage points. Original B250 falls1.9107 points; dense B250/B2000 fall3.9400 /3.6373 points. The widest original/dense budgets rise1.6720 /0.1947 points. The extra50K segment raises tight recall only0.0427 /0.1147 points and widest recall0.0200 /0.1373 points. These descriptive results show a retained tradeoff at the endpoint; final126-contrast inference and the weighted300 cells are still pending.

Six of eight fits and12 of16 milestones are complete and independently audited. Controller3058930 observes the3D worker's exit and starts2D weighted300, worker3313701;3D weighted300 follows. The3D t-SNE continuation, worker3309162, remains live. The400K native package is still prepared but unadmitted, and12M matched-dose work remains a feasibility result only. Storage plan197.85GiB is unchanged; roughly406.9GiB is free. No final-test queries or125M projection are used.

**Machine:** GSV
**Asset:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k300-uniform-u0300000.json` (SHA256 `1469f388e72268c4b675404af31f9136b70fee66d505ca32eea77e4073e2853d`).

## October 17, 11:56 UTC: weighted300 2D loses recall with more updates; size comparison prepared

The 2D weighted300 endpoint passes independent audit. Original/dense B15 at 300K is 5.3027% / 1.2013%, down 0.3200 / 0.1933 percentage points from 250K. Weighting improves tight recall over uniform300 by 0.8680 / 0.2560 points, but trails the common uniform15 control by 0.6427 / 0.2000 points. Original B250 and dense B250/B2000 also trail that control. These are descriptive completed-branch results; the 3D weighted300 fit and final 126-contrast inference remain pending. Seven fits and fourteen milestones are complete and independently audited.

The next sample-size comparison is concrete but unadmitted: continue immutable 12M90K parents to 100K/200K/300K, compare against 2M models at the same successful-update counts, and score both panels with the broader-recovery and cohort guards. A registered 90-contrast family includes matched-size differences, within-12M improvement and changes in the size gap. The final300K comparisons alone have a primary screen. Existing graph builders/accuracy and per-point exposure differ, so the result will compare pipelines at matched update budgets rather than isolate sample count causally.

CPU preparation passes in 27.41 seconds, including complete input hashes, parent states, nested/disjoint IDs, contrast signs, deep optimizer/RNG clone isolation, frozen imports and a real missing-admission refusal. Fresh full-resident GPU restart qualification and a measured-speed gate remain mandatory after final attraction and400K evidence review. Historical rates forecast1.896 hours of fitting or2.441 hours with headroom; these are not measured continuation costs. Six GiB is reserved, making the campaign plan203.85 GiB with roughly396 GiB currently free. The400K run is still unadmitted;1M remains conditional. Final queries stay sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k300-weighted-u0300000.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/preparation.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/contract.json`. Detailed values and preparation correction are in the [process log](../../logs/process/2026-10-14_openalex-denseon-preflight.md).

## October 17, 12:36 UTC: weighting does not close the gap; short refinement and 400K follow-up

All eight attraction fits and sixteen milestones pass the final independent audit. None of the six alternatives passes the practical screen against both controls. The width-by-weight interaction is positive for original tight recall in both dimensions and dense tight recall in 3D, but weighted300 still trails common uniform15. A positive interaction is not a winning configuration. The final 126-contrast family and both inspected figures are retained; this is local evidence about our native objective, not a LargeVis implementation result.

The 3D t-SNE continuation reaches 2,250 actual updates in 58.57 minutes of added fitting. Original/dense B15 is 20.2627% / 17.5219%. Against native300K, those are gains of 10.5387 / 14.1779 percentage points, while widest-budget recovery loses 5.8307 / 4.0200 points; cohort retention fails too. Extra iterations from 1,250 improve dense tight recall by 0.4219 points with a positive family interval, while several broader budgets decline. State/metric/bootstrap audits and visual review pass. The original six-hour incomplete attempt is preserved separately.

A new fixed 10/50/200-step experiment tests normal-phase refinement at an established coordinate scale, without early exaggeration. A training-only RMS match sets the scale. Source-neighbor-weighted anchor displacements are added to direct neural positions, with uncapped and cap2 variants; zero-step output is bit-identical across all evaluation rows. It is not LAMP's affine solver. The full 2M compact-state restart qualification passes with exact optimizer arrays and a separately bounded scalar-KL reduction tolerance. The 200-step fit takes 483.96 seconds; its registered 81-contrast quality analysis is still running. Prior small-scale initialization failures remain valid.

The native2M300K→400K continuation is now admitted after the completed attraction review. It forecasts 57.11 minutes of fitting across both dimensions and has a bounded 90-minute fit window. The 12M matched-dose package remains prepared pending post400K review;1M has no automatic admission. The storage plan is205.89 GiB with about394.8 GiB free. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/summary.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/decision.json`. Exact figures, timings and qualification limits are in the [process log](../../logs/process/2026-10-14_openalex-denseon-preflight.md).

## October 17, 12:45 UTC: short refinement finds a useful 2D tradeoff

The completed50-step uncapped refinement improves original/dense tight recall from6.0253% /1.5173% to8.4280% /2.4000%. Gains of2.4027 /0.8827percentage points have positive81-family intervals[1.9596,2.8507] /[0.6318,1.1442]. Broad recovery, continuity and cohort guards pass; original/dense widest recall is67.2027% /75.1160%. The dense gain misses the registered one-point practical threshold, so the formal screen remains failed. At200steps, original widest recovery and cohort retention fail. Cap2 suppresses most of the gains. This supports short established-scale refinement as a direction, without promoting a model or revising the threshold.

The independent audit passes all81contrasts, six decisions, state and metric witnesses; the figure is manually inspected. Total program time is10.97minutes, including8.07minutes of fitting. A separately registered3D analogue now tests10/50/200normal steps against both directnative300K and the stronger learned-logit-plus-cap2 control. Its135-contrast family and60-minute fit/80-minute program limits are fixed before fitting. Small3D restart and all-row zero-step identity checks pass; full2M restart and speed checks remain mandatory. The library's initialization notes now distinguish this positive partial result from the earlier small-scale/early-exaggeration failure. These are adaptive development measurements, with final queries sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/summary.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/figures-v1/refinement-transport.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v1/contract.json`. See the [process record](../../logs/process/2026-10-14_openalex-denseon-preflight.md) for exact intervals, timings and hashes.

## October 17, 12:53 UTC: 3D refinement begins after timing review; MLS added to library

The initial3D full-size restart check passes but rejects its one-hour fit window on measured runtime, before any production update. A separatev2 preserves all scientific settings and repeats qualification within a90-minute fit/110-minute program. That check passes in121.05seconds, with a67.89-minute forecast including margin; the fixed10/50/200-step production fit is now active. The refused attempt remains preserved and accounted. Native400K continues onGPU;12Mmatched-dose and1M remain conditional. The storage plan is211.89GiB with394.3GiB free.

New [entry0276, Moving Least Squares deformation](../markdowns/0276-moving-least-squares-deformation.md), supplies a primary reference for a possible local affine displacement-transfer test. The completed OpenAlex method currently transfers weighted translations. Source-cosine weighting, finite neighbor selection and regularization would make the proposed affine version an adaptation, with separate numerical and quality checks required. No MLS experiment is registered. This adds one paper, bringing the library to277summaries.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v2/full-restart-qualification.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v1/timing-refusal-review.json`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-mls-source-audit.json`.

## October 17, 13:20 UTC: affine transfer passes, with a concrete extrapolation limitation

The fixed-50-step 2D local linear displacement adaptation passes the registered gain-and-retention screens at ridge 0.1. Original/dense B15 is 9.7093% / 3.2413%, versus 6.0253% / 1.5173% direct and 8.4280% / 2.4000% weighted translation. Against direct, gains of 3.6840 / 1.7240 percentage points have simultaneous 36-family intervals [3.2093,4.1621] / [1.4307,2.0413]. Against translation, gains of 1.2813 / 0.8413 points have intervals [0.9733,1.5973] / [0.5960,1.0947]. Widest recovery is 67.3147% / 75.1933%; all broad, continuity and twelve cohort-macro guards pass. Ridge 1 passes against direct but misses the half-point incremental dense gain against translation. All scalar, metric, bootstrap and decision audits pass; the figure is manually reviewed.

A separate geometry diagnosis prevents premature promotion: 129 of 2,005,000 rows move more than five map units, 44 exceed ten and ten exceed twenty. Maximum movement is 52.55; the largest case moves from [3.04,−6.46] to [45.58,−37.31] while its weighted control center is [−6.80,−10.89]. These are rare off-support extrapolations, despite aggregate quality success. A separate fixed bound on the linear correction, relative to weighted control-movement variation, is the next test. No completed map or worker is changed. The MLS note now links this measured outcome and its limitation; the original source audit remains a proposal-time record.

The 2D400K continuation finishes its additional100K successful updates in 1,730.98 seconds. An independent interim audit validates state, inference and both panels. Original/dense B15 becomes 6.1707% / 1.5187%, only +0.1453 / +0.00133 points over300K. These are descriptive interim differences: the registered joint18-contrast analysis awaits3D completion, and no plateau or equivalence claim is made. The3D400K and normal-phase coordinate-refinement runs remain active. One million updates is not admitted. The storage plan is212.89GiB; about393GiB is free. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-transfer-v1/summary.json` (SHA256`b281acbd92ea08b7833acd7023616e4db8035b1f5477e7d5a164dd715cfc2ba6`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-transfer-v1/result-audit.json` (SHA256`ea0c4eb512a0f3c441d4227a3b5be2f0477c56b70e13442636c46067824a71e0`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-transfer-v1/geometry-diagnostic-v1/complete.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/interim-2d-v1/complete.json` (SHA256`afe22beb09fe7006c060f4772145665f2e8545dc6ad8b123e3708d7413399315`).

## October17, 13:28 UTC: bounded affine transfer passes in2D

The separately registered linear-only bound passes all three control screens and the geometry screen. Original/dense tight recall is **9.6707% / 3.2480%**, versus6.0253% /1.5173% direct. Gains of3.6453 /1.7307percentage points have simultaneous27-family intervals[3.1875,4.1059] /[1.4413,2.0293]. Against weighted translation, gains are1.2427 /0.8480points with positive intervals. Widest recovery is67.2933% /75.1747%; broad, continuity and cohort guards pass.

The bound clips only the local linear correction to twice the weighted RMS centered anchor movement, preserving mean translation. It affects9,666of2,005,000positions(0.4821%), reducing maximum total movement from52.5511to3.2999map units and removing all129movements above five. Original tight recall falls0.0387points versus unbounded affine, with a negative interval; this small loss is within the prespecified retention tolerance, not equivalence. The worst cohort-macro change versus unbounded is−0.1505points, also within its0.2point guard. The independent audit checks every persisted position's geometric bound, scalar witnesses including the previous20extremes, all27contrasts and three decisions. Mapping takes11.57seconds and the full score/audit/render program54.03seconds. The figure is manually reviewed.

A3D counterpart is prospectively registered at13:24:54UTC, before any3D-refinement quality score. It fixes50normal steps, ridge0.1, the same linear cap, and three controls: direct native300K,50-step translation and the existing learned-logit-plus-cap2 winner. It requires a one-point tight gain versus direct and half-point gains versus both stronger controls, positive27-family intervals, broad/continuity/cohort retention and the geometric bound. The extra1GiB reservation brings the campaign plan to214.89GiB. This is a registered next test, not an observed3D improvement.

The3D coordinate fit completes, but its scoring check references nonexistent `fit_refinement.py` instead of the frozen `fit_refinement_3d.py`. The original attempt remains marked incomplete at13:26:07UTC, with no maps or scores produced. A separate scoring-only successor verifies the unchanged fit states and corrects that path while preserving the135contrasts and all thresholds. Its output uses the unused original scoring reservation; no retraining is needed. The GPU400K continuation remains active. Final queries remain sealed; no125M projection or independent-confirmation claim is made.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-v1/summary.json` (SHA256`6586b6ae936fcb04d73f693efe46619b2a924d94f4dc6309270d576cfffb9681`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-v1/result-audit.json` (SHA256`1d942e60e0258b1dc38f0815a3b3279a5eebf11b1ac8455ee62d397e8ac844d5`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-3d-intent-v1/intent.json` (SHA256`d9a0f3d46138ec56668093ce75f13e05efc440f88d68ca93e7b7150bb9feb901`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v2/terminal.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-score-v3/`.

## October17, 13:35 UTC:3D affine transfer gives a useful but incomplete improvement

The separate3D scoring recovery completes and independently audits all135contrasts. The coordinate fit required2,054.05seconds(34.23minutes), with200actual normal-phase updates and unchanged affinities. Fifty-step translation reaches14.0387% /6.0307%original/dense B15, gaining4.3147 /2.6867points over direct inference with retention. Against learned-logit-cap2, its dense tight recall loses0.5933points with a negative family interval. At200steps, dense recall is6.2547%; its difference from that stronger control is unresolved and still below the practical target. All six candidates fail the combined two-control screen. The pathname failure remains preserved; recovery takes166.09seconds with no new fitting, and the figure is reviewed.

The prospectively fixed3D bounded affine transfer then reaches **15.1320% /6.8907%** original/dense tight recall. Gains versus direct are5.4080 /3.5467points, with27-family intervals[4.9293,5.8925] /[3.1581,3.9493]. Versus50-step translation, gains are1.0933 /0.8600points with positive intervals. Against the stronger learned-cap2 control, original tight gain is3.1093points, but dense gain0.2667points has interval[−0.1760,0.7173]; it misses the required half-point gain and positive lower bound. The overall screen therefore fails. Broad/continuity/cohort retention passes against all three controls. Widest recall is68.7547% /76.6680%, with small permitted losses versus learned-cap2. This is a useful tradeoff, not an established overall winner.

The geometric bound passes on all2,005,000positions;9,923(0.4949%)linear corrections are clipped and maximum total movement is2.8682map units. Mapping takes10.24seconds and the score/audit/render program44.01seconds. The independent scalar, all-row bound, metric and27-contrast audits pass; its figure is reviewed. Its science was fixed before the3Drefinement scores, but all quality measurements still reuse development queries. The MLS note is updated with both dimensions' outcomes. Final queries remain sealed.

Both native models have now reached400K; the3D fit's last100K completes and its projection/joint audit are finishing. Further training and the prepared12M matched-dose comparison remain subject to the completed evidence review. No automatic1M continuation. The campaign storage plan remains214.89GiB.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-score-v3/summary.json` (SHA256`af0647e3306c9e9084b0d7b72d3a29a9670b43ee39c9dbf7d765c68565ae7ff5`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-score-v3/result-audit.json` (SHA256`631ded3d43dc81a4c314591afba37785322ca0cfabf862c3e879572cade3e16c`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-3d-v1/summary.json` (SHA256`d77aa5d4ac2dd489dc5433f58a4ace889cab430d2648dbb3ed418398fb677299`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-3d-v1/result-audit.json` (SHA256`f1a1bc8f88d4a9333b6d8ddb933a06fbe8f69605cfc448f84fd5d6ca116e8d75`).

## October17, 13:38 UTC:400K evidence redirects the remaining compute

Both native2M models complete400K, with full state/export/inference, metric and18-contrast audits passing. The last100K adds **0.1453 /0.00133percentage points** of original/dense tight recall in2D, and **0.0587 /−0.0267points** in3D. All four tight family intervals include zero. Neither dimension passes the one-point practical screen.2D retains broader recovery.3D loses0.5013points at the original widest budget, interval[−0.9668,−0.0419]points, and its worst recall-cohort macro falls1.0737points. Its registered broad/cohort retention screen fails. This is evidence against spending the remaining budget on the unchanged dose branch, not proof of convergence or equivalence.

The extra100K takes1,730.98seconds2D and1,764.80seconds3D; the whole paired extension takes3,638.02seconds(60.63minutes), including projection and audited analysis. Continuing400K→1M would cost about5.83hours of fitting at those measured rates, or7.16hours with20% headroom andtenminutes. No quality extrapolation is made. The evidence review closes this unchanged constant-LR branch at400K and does not admit1M. Prior checkpoints remain preserved; geometry follow-ups continue.

The prepared12M matched-successful-update study is now admitted for fresh full-resident CUDA restart and timing qualification. Only after that passes within its measured timing gate may production resume the immutable90K parents toward100K/200K/300K in both dimensions. This tests the existing larger-support pipeline under comparable update budgets; graph construction and per-point exposure remain confounds. All90contrasts and guards were frozen before fitting. The controller starts13:36:27UTC, with fit deadline16:36:27 and program deadline17:06:27. SixGiB was already reserved; total campaign storage plan remains214.89GiB, with roughly393GiBfree. Previous GPU owners have exited; the new worker uses the shared lease and device-memory watchdog. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/summary.json` (SHA256`c093996d32f1c95f84dbdce324c00194c84aebf828f81aea0eef6a816606f46c`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/result-audit.json` (SHA256`084e907cc4148e7f5d080eb02816217d525d0c854c731c876c4db732a0c4f4c2`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/post400-review-v1.json` (SHA256`9493c1f0df9933e55116eb9dd121451298e1993860b478b16aa467b92e6c5de8`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/decision.json` (SHA256`8cb7a3d75bcf526f6158289199145f41caa50346d99c428104edde386d5d04a7`).

## October17, 13:39 UTC:12M production qualifies

Fresh full12M GPU qualification passes in96.26seconds. For both dimensions,128continuous updates exactly match64updates plus serialization/reload plus64updates, including model, optimizer, AMP scaler and private/global RNG. Caller states remain unchanged; all qualification updates are discarded. Measured rates are61.96 /62.12successful updates/second; the paired210K-additional-update forecast is6,770.15seconds(1.88hours), or8,724.17seconds(2.42hours)with20%margin andtenminutes. This fits the remaining registered three-hour fit window. Peak device use is21.35GB, below the30GBwatchdog limit.

Production fitting is admitted. The controller first projects the100K/200K2Mcontrols on the dense reference panel, then runs12M100K/200K/300Kmilestones in both dimensions. No additional storage reservation or deadline change is made. The90-contrast score/audit follows the complete fit sequence. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/cuda-qualification.json` (SHA256`99361f685b38e354fa7574b9c206ba3ae0b4e835edfe3641fb5bde0bfd3fdaa5`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/fit-admission.json`.

## October 17, 14:03 UTC: bounded 3D refinement passes; source-space transfer proposed

The separate 200-step bounded-affine test passes all four quality screens. Original/dense tight recall is **15.2933% / 7.2813%**, with widest recovery **69.4240% / 77.3933%**. Against the stronger learned-logit-cap2 control, tight gains are 3.2707 / 0.6573 percentage points with positive simultaneous 36-contrast intervals. Broad, continuity and cohort retention pass. Its overall result nevertheless fails geometry: eight of 2,005,000 reference/query positions move more than five units, with a maximum of 6.9632. All eight are reference points. The original result remains unchanged.

A separately frozen final-cap test radially limits total displacement to five units. It preserves every other position byte for byte and uses inward FP32 rounding to enforce the actual stored-coordinate bound. All five quality comparisons and geometry pass under 45 simultaneous contrasts. Registered recall metrics are unchanged from the raw 200-step map; continuity differences are below 4e-9 in magnitude. Gains against direct inference are **5.5693 / 3.9373 points**, intervals **[5.0341,6.1067] / [3.4927,4.3892]**. Gains against learned-cap2 have intervals **[2.7373,3.8059] / [0.1707,1.1453]**. The maximum final movement is 4.9999999831. This is a staged bound: the parent bounds its linear correction, then the final stage bounds total movement; no unchanged linear-only bound is claimed after that stage.

The final-cap program takes 44.02 seconds, including mapping, scoring, independent metric/bootstrap replay and rendering. All unaffected positions and all affected scalar witnesses pass; the figure is inspected. Two new one-GiB reservations bring the campaign plan to **216.89 GiB**, with about **392 GiB free**. The 12M models have both reached 100K successful updates and the 2D 200K continuation is active. The unchanged 2M dose branch remains closed at 400K. Final queries remain sealed; no full-corpus result is claimed.

The library now has **278 summaries**. New [entry 0277](../markdowns/0277-out-of-sample-spectral-extensions.md) covers Bengio et al.'s out-of-sample framework. Revised [entry 0037](../markdowns/0037-lle.md) uses Saul and Roweis's expanded primary treatment to qualify reconstruction weights, regularization and extension limits, correcting earlier blanket stability/scalability claims. A distinct proposed experiment would fit reconstruction weights in the 768-dimensional source vectors and transfer saved anchor displacements, testing information discarded by the current low-dimensional affine fit. Using t-SNE displacements, a neural base and movement caps is our adaptation. Source access and timing need qualification before a full-panel test; no result is claimed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-3d200-v1/summary.json` (SHA256 `7bfd62046f740eda614ee00d60868a080c1b97d3d5ce91b76f158171dc8b438d`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-3d200-v1/summary.json` (SHA256 `d01f95e49a05fe3324f2e32f868b6ae9bce1e84b357af9201fa53d4fb70324fe`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-3d200-v1/result-audit.json` (SHA256 `8c0176a9bea5e8f610aff8e8c957d47d0432cb54f6fa2e148fc49fa6e44adeaf`), `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-lle-oos-source-audit.json`.

## October 17, 14:18 UTC: source-space reconstruction fails its matched transfer comparison

The fixed source-reconstruction adaptation is complete and independently audited. It reuses the same thirty source neighbors and saved 2D 50-step / 3D 200-step anchor trajectories, with a trace-scaled regularized LLE solve, a correction bound and a final movement cap. Original/dense tight recall is **6.7973% / 1.8120% in 2D** and **10.9427% / 4.3027% in 3D**. These improve over direct inference, but all six gain/retention screens fail. Relative to the bounded affine leaders, tight changes are **−2.8733 / −1.4360 points in 2D** and **−4.3507 / −2.9787 points in 3D**; all four simultaneous 54-contrast intervals are strictly negative. Both dimensions also lose to weighted translation.

Geometry passes. The final five-unit cap is inactive in both dimensions, so that stage cannot account for the loss. The earlier correction bound affects 5,871 / 7,712 positions (2D / 3D). Maximum final movements are 2.8334 / 4.9170 units. There are 17,243,530 negative weights among 60,150,000 weights, and the maximum row L1 norm is 7.3746. All rows sum to one within 1.12e-15; independent constrained-solve witnesses differ by at most 1.25e-15. Full coordinate replay, zero-motion identity, metric witnesses and all 54 contrasts pass. Both figures are manually reviewed.

Computing shared weights and both maps takes **160.69 seconds**; the complete mapping/scoring/audit/render program takes **262.09 seconds**, with **10.01 GiB** peak process RSS and no GPU use. One additional GiB was reserved before execution, bringing the campaign plan to **217.89 GiB**; roughly **391.5 GiB** remains free. The 12M 2D model has reached 200K and 3D is continuing from 100K toward 200K. Final queries remain sealed.

The source-space test is not extended into a regularizer, neighbor-count or cap sweep. It rejects this fixed displacement rule, not LLE or all source-space methods. The bounded affine 2D 50-step and capped 3D 200-step maps remain the current leaders under their registered development screens. Literature notes [0037](../markdowns/0037-lle.md) and [0277](../markdowns/0277-out-of-sample-spectral-extensions.md) now retain this local counterexample beside the published methods. The original source audit remains a historical proposal record.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/source-lle-transfer-v1/contract.json` (SHA256 `39828463a12d25bfb5fef3c2ca12cb940e981304380d5addd07d21c36aae9da5`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/source-lle-transfer-v1/summary.json` (SHA256 `0c7396e56e211314baeeee560032f2cf89e8477ff9d9aef8844d6e107aff4a97`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/source-lle-transfer-v1/result-audit.json` (SHA256 `2d33d2f427297b20066c5832662e03e062ff94899198f7d6d4905bf102034659`).

## October 17, 14:41 UTC: coordinate-dose follow-up preserves its science after a timing refusal

The next fixed comparison resumes the complete saved optimizer states at **2D 50→100** and **3D 200→500** normal-phase coordinate updates. It retains the same 2M anchors, p100 affinities, initialization scales and bounded affine transfer. Controls are direct inference, the previous bounded affine leader, and weighted translation at the new coordinate endpoint; translation also receives the final five-unit cap. All 54 contrasts, bootstrap seed and gain/retention thresholds are fixed before new production updates or scores. This tests an intermediate 2D dose before the known 200-step retention loss, and a later 3D dose after the useful 200-step result.

Preparation exactly reproduces all 2,005,000 incumbent positions and zero-motion positions in both dimensions. Independent scalar checks and warm 512-anchor optimizer restarts pass. The original window's full 2M four-versus-two-plus-disk-plus-two checks also pass, preserving optimizer arrays, caller states and affinities. Measured four-step times are 21.40 seconds in 2D and 61.21 seconds in 3D. The resulting fit forecast is 80.97 minutes, or **125.45 minutes with 50% headroom and four minutes**. That exceeds the remaining 96.68 minutes of the original 100-minute fit allocation, so the run refuses production. Its 16 qualification updates are discarded; no new quality scores exist.

A separate v2 now uses a **150-minute fit / 170-minute program window**. A byte comparison verifies unchanged fit, scoring, rendering and small-qualification workers; the common module changes only its output roots. All scientific settings and predecessor input hashes match. The already-passed small checks are reused with their exact provenance, while fresh full-size restart and timing checks must pass before either production branch. The original refused attempt remains intact. Combined artifacts fit within the original three-GiB reservation, so no second reservation is added. Total campaign storage plan is **220.89 GiB**, with about **391 GiB free**.

The 12M neural run continues independently. A separate six-endpoint interim readout is prepared to show completed 100K and 2D 200K results, with checkpoint/export/inference and metric audits. It is descriptive only and changes neither the registered final 90-contrast analysis nor the 300K targets. It will run after the coordinate timing checks to avoid contaminating that benchmark. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-intent-v1/intent.json` (SHA256 `45c6343c35af6f0d6287c1c63fd2f963c087fde077a0998889f6e63028f3f0d8`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v1/timing-refusal-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/contract.json` (SHA256 `3dac47f6d54a877bf0272e9ce73e0f07c6daa00f3f398fe0ad4016e1e09efbbf`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-interim-v1/contract.json`.

## October 17, 14:53 UTC: 12M interim scores audited; coordinate continuation admitted

The separate six-endpoint interim readout completes in **107.01 seconds**, with checkpoint/update/export, CPU-versus-GPU inference and independent metric audits passing. At 200K successful updates, **12M-trained 2D has 5.4853% / 1.4000% original/dense tight recall**, versus **5.4960% / 1.3240%** for 2M training. The differences are −0.0107 / +0.0760 percentage points. At 100K, 12M versus 2M 2D gives 4.8093% / 1.2053% versus 5.0360% / 1.2053%; 3D gives 8.6747% / 3.0493% versus 8.5520% / 2.7787%.

These are descriptive means, not equivalence tests or significance claims. The 2D 200K continuity differences are −0.003350 / −0.003190, so the small dense tight increase is not the whole comparison. The fixed interim includes only the six checkpoints available when it was registered; later 3D 200K completion is not represented in its plot. The original final 300K targets, 90 contrasts and retention rules remain unchanged. Both 12M models have now completed 200K, and 2D is continuing to 300K. The interim plot is manually reviewed and stored separately from the final analysis.

The coordinate-dose successor passes fresh full-size restart and timing checks. Its new fit forecast is **4,630.40 seconds (77.17 minutes)**, or **7,185.61 seconds (119.76 minutes)** with margin, inside the remaining 146.89-minute fit window. Production is admitted at 14:43:26 UTC. The **2D 50→100 continuation finishes in 185.67 seconds**; the saved optimizer and coordinates remain available for the registered joint score after the 3D 200→500 branch finishes. No new coordinate-map quality result is yet claimed. The previous timing-refused attempt remains preserved; the storage plan stays **220.89 GiB**, with approximately **390 GiB free**. Final queries remain sealed.

A planning receipt records three unregistered directions: applying bounded affine transfer to the already-completed 2D 200-step snapshot; testing free anchor coordinates under the native pair loss to separate that loss from the current neural parameterization; and assessing a larger refined anchor support. None has a new fit admission or selected hyperparameters. The active studies continue, and unchanged neural training toward 1M remains closed. Any direct-coordinate comparison must disclose optimizer and regularization differences; it would not by itself prove a capacity limit.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-interim-v1/summary.json` (SHA256 `9ab614c1f30d9e517d8406cbc58f3b800d7eab767033ab0e014244ecce0c1c93`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-interim-v1/result-audit.json` (SHA256 `72c2d95cd6f30cf239d06daa2726984b856d3d144a38c9a278207914317e94e6`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/full-restart-qualification.json` (SHA256 `2a1bede9d779ad88b2c1d11e17c2776dd7261aaa5392bbc31e5d20810f5d0c43`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/next-directions-postinterim-v1.json`.

## October 17, 15:07 UTC: later 2D affine transfer misses incremental gain

The existing 200-step 2D t-SNE snapshot is now scored with the same bounded affine transfer as the 50-step incumbent. No additional coordinate training is used. Original/dense tight recall is **9.8333% / 3.3787%**, versus **9.6707% / 3.2480%** at 50 steps. The incremental gains are **0.1627 / 0.1307 percentage points**, with family intervals **[−0.0685, 0.3987] / [−0.0453, 0.3013]**. Both miss the prespecified half-point gain, and neither interval excludes zero. This is not an equivalence result.

The direct-inference and contemporaneous-translation comparisons pass. All broader/continuity/cohort retention guards and staged movement bounds pass; seven affine positions require the final five-unit cap. Maximum stored movement is 4.99999984 units. Against the 50-step incumbent, original B250/B2000 and dense B2000 decrease by 0.4613/0.3547/0.4707 points, with their family intervals below zero, though within the prespecified mean tolerances. The 50-step incumbent remains selected. The separate 100/500-step study is unchanged.

Preparation binds the completed snapshot and qualified unchanged math; fresh independent state, all-row geometry, scalar, metric and 27-contrast bootstrap audits pass. CPU execution plus rendering takes **70.03 seconds**; the new map computation takes **16.22 seconds**. Both figures are manually reviewed. The storage plan is **221.89 GiB**, with about **390 GiB free**. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-2d200-v1/summary.json` (SHA256 `e08a948530878ed04981091149677a383ba873bcff25f9eae86ffe6078caf573`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-2d200-v1/result-audit.json` (SHA256 `8f5b48bdd0d9562d050738264c88617f802fbb3a3acde9e600a42b9062197493`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-2d200-v1/poststudy-review.json`.

## October 17, 15:30 UTC: native-loss coordinate test prepared; 12M admission failure recovered

A separate experiment now tests independent coordinates for the same **2M anchors**, initialized from the saved native 300K coordinates. It calls the pinned native sampler and loss unchanged: directed k15 positives, global uniform negatives including self-pairs, the existing kernel, capped negative BCE and detached geometry weights. A fresh dense FP32 coordinate table uses AdamW at **0.01**, zero weight decay and gradient clipping at one. Fixed snapshots are **10K, 50K and 100K additional successful minibatches in each dimension**. The last dose draws 163.8M positive pairs, or 81.9 expected positive-source selections per anchor.

This changes parameterization, optimizer units/state, weight decay and output precision. It is **not a pure capacity test**. A separate descriptive diagnostic scores actual anchor coordinates on the existing 512 training queries against 1,999,488 training references. Unseen-map scoring applies the qualified bounded affine transfer and compares with direct inference, the registered 2D50/3D200 t-SNE-affine incumbents, and contemporaneous translation. The fixed **162-contrast** family retains the practical tight-gain, broad/continuity/cohort and movement rules. Later stronger incumbents require a separate comparison. No head regression, new source-vector storage or quality result is claimed.

Independent CPU checks pass for the loss, coordinate gradients, repeated endpoint accumulation, self-pairs, clipping and detached fog membership. Maximum absolute loss/gradient discrepancies are **1.97e−7 / 1.10e−8**. Continuous32 versus16+disk16 coordinate/optimizer/RNG state is exact in both dimensions, including the next three sampled batches. These small checks took **2.84 seconds**. Before production, actual 2M GPU state replay and throughput must pass for both heads; qualification updates are discarded. The GPU window is90minutes and total program window120minutes, with a timing admission rule of 50% headroom plus240seconds. The library's [auxiliary-coordinate note](../markdowns/0233-auxiliary-coordinates-parametric-embedding.md) retains the earlier failed deployed-head result and distinguishes this free-coordinate/transfer test from alternating training.

The 12M 2D model completes300K; its last100K fit takes **1,907.15 seconds**. The original controller then refuses the 3D300K segment at strict GPU admission because another compute process is reported. The failed segment directory is empty: **zero new 3D300K updates** occurred. Later observations show transient headless-browser GPU contexts; the initial rejected process was not captured, so its identity is not established. No external process is stopped and the GPU admission checks are not weakened.

A separate `matched-size-dose-recovery-v2` preserves all five completed12M milestones and resumes only **3D200K→300K**. The original14 endpoints,90 contrasts, seeds and quality rules stay unchanged. The complete model/optimizer/scaler/private-and-global-RNG state is checked before metadata rebinding. Fresh128 versus64+disk64 replay passes exactly; all1,280 qualification updates are discarded. Measured throughput is **52.606 updates/second**, forecasting **1,900.94 seconds** of remaining training, or **2,881.12 seconds** with the registered margin. Production is admitted; the new runtime waits on strict resource refusals while retaining locks, coordination and device checks.

The free-coordinate v1 controller correctly stops before opening a window when its predecessor fails. The separate v2 execution rebinds that predecessor to the recovered12M study; numerical workers and scientific settings stay unchanged. A preparation-only import probe initially loads a helper before its path-setting common module; that failed probe is preserved and a separate ordered-import check completes preparation without changing frozen workers. V2 is queued without a GPU claim. The original invalid witness-index preflight is also retained; its bounded-index correction precedes freezing and no quality scores were involved.

The free-coordinate attempts share a3GiB reservation, and the12M recovery uses its existing6GiB reservation. The total storage plan is **224.89GiB**, with about **390GiB free** against the150GiB floor. The independent3D coordinate continuation remains active toward500steps. The unchanged neural1M branch remains closed, final queries remain sealed, and no125M projection has begun.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-intent-v1/intent.json` (SHA256 `1be94e0baeb588828f19ebd8fdf25c2c3be4fc5e874a1de3ce5ee7d37a600769`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/contract.json` (SHA256 `6eeecd352f7286d589d9980b6ff35ab3ef0b2459a077fb7667bb47f0ebb9b933`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/preparation.json` (SHA256 `a896b14fbd480b98c7ec2693090d8a744cd83fed7016ce7577af81f9a3c2121a`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/admission-failure-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/contract.json` (SHA256 `f6fe6b0286d6208ec854f5db21e11d86de212b742a3d4ade44521ea299e59ae7`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/cuda-qualification.json` (SHA256 `47b7c7ee411c1d95947e6417a30182542612a29beab1020c82ce8889857ccb5c`).

## October 17, 15:36 UTC: hierarchical side probe linked with evaluation limits

The shared library now contains **279 summaries**, including the concurrently added [HSNE note0278](../markdowns/0278-hierarchical-sne.md). This corrects the15:30 status count of278; the existing paper entry and index row were preserved. The primary author PDF is pinned in the [source audit](2026-10-17-hsne-campaign-source-audit.json).

The separate [owner-requested hierarchical relayout probe](../../logs/process/2026-10-17_hierarchical-relayout-probe.md) reports25.41% tight recall for hard tiling and25.08% for a global t-SNE fit on255K points. Its5K development queries participate in fitting, its native checkpoint/schedule differs, and its scorer has not been audited under this campaign. Its broad-recovery and density tradeoffs require independent review. These numbers are not added to the current inferential families. A possible evaluation-disjoint-anchor local-refinement/seam experiment is recorded as an **unregistered direction**; existing studies and storage reservations stay unchanged. Bounded distance motion alone supplies no rank-retention guarantee without information about boundary gaps.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-sideprobe-review-v1.json`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-hsne-campaign-source-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/literature-source/hsne-2016/pezzotti-etal-2016.pdf` (SHA256`633b43cc630f5f4a8cc7d860d00bb3d865b46b5a73adb5ab8631ba5eb6ff00d3`).

## October 17, 15:58 UTC: longer coordinate dose fails; training-window coverage audited

The fixed **2D50→100 / 3D200→500** coordinate continuation is complete. Both endpoints pass direct/translation comparisons and all broader, continuity, cohort and movement point guards. Neither passes the incremental incumbent screen. Retain **2D50 and 3D 200**; no further unchanged coordinate-dose extension is admitted.

| New endpoint | Tight recall, original / dense | Widest recall, original / dense | Additional fit time |
| --- | --- | --- | --- |
| 2D100, bounded affine | 9.8040% / 3.3360% | 67.1440% / 75.1013% | 185.67 s |
| 3D500, bounded affine | 15.3333% / 7.4187% | 69.5000% / 77.4867% | 3,919.11 s |

Tight gains over the retained versions are **0.1333 /0.0880 points in 2D** and **0.0400 / 0.1373 in 3D**. The simultaneous 54-family intervals are respectively **[−0.0743,0.3400] /[−0.0769,0.2516]** and **[−0.1387,0.2187] /[−0.0267,0.3053]** points. All cross zero and miss the half-point practical increment. This is not evidence of equivalence. The independent audit replays every metric, all 54 contrasts, all 6 control screens and complete optimizer states; maximum bootstrap discrepancy is 2.25e−15. Both figures are reviewed. The whole successor took 4,440.87 seconds, including qualification, fits, mapping, audits and plotting.

The separate hierarchical probe now has an **independent audit of its saved FP32 arrays**. The campaign scorer reproduces hard/global B15 of 25.4107% /25.0787%, with no map-boundary ties. Blend B2000 is 65.7933%, one query-neighbor credit above the earlier float64 report. Native scores reproduce exactly. This does not replay the original fits: all 5K development queries participated in their 255K layouts. Different sample size, native checkpoint and t-SNE schedule prevent attributing earlier broad-recall losses solely to placement or quantifying a causal seam penalty.

A separately registered CPU diagnostic fits128 centers on the **2M training anchors only**, using saved native 300K coordinates. Window sizes6000 and47059 were fixed beforehand; the latter preserves the original6000/255K population fraction. Exact source truth is reused only for the 512 training queries, with1,999,488 other training references. No new map is fitted or development quality used to choose windows.

| Dimension / points per window | All training anchors covered | Source-neighbor mass sharing any window | Source-neighbor mass with same chosen window |
| --- | --- | --- | --- |
| 2D /6,000 | 37.0348% | 20.0911% | 19.9870% |
| 2D /47,059 | 99.9089% | 84.2969% | 71.6927% |
| 3D /6,000 | 37.1551% | 24.0365% | 24.0365% |
| 3D /47,059 | 99.8443% | 86.3932% | 74.6094% |

For scaled windows,9.8177% /7.7995% of source-neighbor mass falls inside the query's chosen window but is assigned to a different window. These measure opportunities and boundary exposure, not achieved recall or a mathematical ceiling. Independent sparse-incidence reconstruction reproduces all 512 queries and all 2M coverage counts exactly. The diagnostic takes 20.88 seconds; independent reconstruction/plotting takes 1.29 seconds. A separate renderer fixes overlapping labels while preserving the first figures. No local-refinement fit is admitted yet.

The library now has **280 notes**, including source-pinned [HUMAP 0279](../markdowns/0279-humap.md). [HSNE 0278](../markdowns/0278-hierarchical-sne.md) now links the audited probe and its limitations; [MLS 0276](../markdowns/0276-moving-least-squares-deformation.md) retains the negative longer-dose result. The added 0.5 GiB diagnostic reservation brings the campaign plan to 225.39 GiB, with389.72GiB free and the150GiB floor unchanged. Final 5K remain sealed; no 125M projection has begun.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/summary.json` (SHA256`f553baa85f9773b9747529fd735666a36f6bb6405743aa95de4712be89e43fd2`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/result-audit.json` (SHA256`b2917298e03b4a4bc2175feced500ca1dc1840ee533b9a0034bff6ec40df9ed0`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/poststudy-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-preflight-v1/training-coverage.json` (SHA256`5b58404646e9fc6c1fa93d9f8d07b82a2eba641749b35bfb1e36a6b819bf1f92`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-preflight-v1/independent-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-preflight-v1/window-coverage-v2.png`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-humap-source-audit.json`.

## October 17, 16:09 UTC: 12M matched-dose comparison complete; coordinate-table fits complete

Both 12M native models have reached **300K successful updates**. The recovered final 3D segment takes **1,829.48 seconds**; its saved optimizer state and FP32 exports pass independent audits. The original attempt's GPU-admission failure remains preserved. The final analysis covers all **14 endpoints and 90 registered contrasts**, with 100K paired bootstrap resamples; independent replay differs by at most3.33e−16. The figure is reviewed.

At 300K, neither dimension passes the practical tight-neighbor screen against the corresponding 2M model:

| Training rows / dimension | Original B15 | Dense B15 | Original B2000 | Dense B16000 |
| --- | ---: | ---: | ---: | ---: |
| 2M / 2D | 6.0253% | 1.5173% | 67.2053% | 74.8840% |
| 12M / 2D | 5.8293% | 1.5267% | 67.0040% | 75.1413% |
| 2M / 3D | 9.7240% | 3.3440% | 67.9693% | 75.8827% |
| 12M / 3D | 9.6507% | 3.3667% | 67.7933% | 76.4827% |

The 12M-minus-2M tight differences are **−0.1960 /+0.0093 points in2D** and **−0.0733 /+0.0227 in3D**. Their90-family intervals all include zero: [−0.6253,+0.2403] /[−0.2070,+0.2256] and [−0.5656,+0.4203] /[−0.3179,+0.3536]. The 2D cohort guard fails narrowly (worst macro change−1.0769points);3D retention passes. Dense3D B2000 gains **1.3867points**, interval[0.4170,2.3348], but this does not meet the primary tight-neighbor objective.

Additional training does help the12M models relative to their own90K checkpoints: tight gains are1.0267 /0.3787points in2D and1.0213 /0.3533 in3D, with allfour intervals positive. This does not establish an advantage over2M training. Equal global update counts imply sixfold different average per-anchor exposure; graph construction and accuracy also differ. These are conditional, single-seed development comparisons, not equivalence evidence or proof that larger samples never help. No further unchanged12M dose extension is admitted.

The native-loss coordinate-table experiment then passes full-size CUDA replay and timing in both dimensions. Its10K/50K/100K snapshots are complete:100K fits take **111.97 /115.29seconds**, with total GPU worker time229.35seconds. The GPU is released and the separate **162-contrast quality audit remains pending**. The resource watchdog observes a whole-device maximum of898,629,632bytes at2-second intervals. The qualification receipt's5MiB value was a stale sample within the10-second lease polling interval, not a peak bound; a separate observation receipt preserves and explains it. This resource accounting does not change any scientific settings.

The [HUMAP note0279](../markdowns/0279-humap.md) now includes static author-code inspection at commit`ed17e21eac2ae352fa2c0810012dfbf6e5c7e682`: landmark updates are scaled, fixed initialization rescales axes, and the wrapper has no dimension parameter or unseen-vector transform. One dense FP32 copy of125,130,657×768 features is **358.00GiB**, calculated before graph/copy overhead. Sparse neighborhood multiplication may fill in. No package was installed or run; this is a constraint reference, not an admitted125M implementation. The library remains280 notes.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/summary.json` (SHA256`9a92b2ffeb64d7cf9c0af22b065c3485560d8306606c01965a35480e916412ce`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/result-audit.json` (SHA256`23e542c859c3d1fc59653e860af3afa2d3994a9c43750a785219c58256e27b28`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/poststudy-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/fits/terminal.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/gpu-resource-observation.json`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-humap-implementation-audit.json`.

## October 17, 16:13 UTC: native-loss free-coordinate experiment complete and negative

All **six 10K/50K/100K endpoints** and **18 control screens** fail the registered quality rules. The independent audit reproduces all **162 contrasts**, every metric and complete coordinate/optimizer states; maximum bootstrap discrepancy is 2.35e−15. All movement bounds pass. The three figures are reviewed. The whole study takes **542.21 seconds**, including 229.35 seconds for GPU qualification/fits and 306.63 seconds for scoring and audit; both 100K fits together take227.25 seconds.

| Endpoint after 100K updates | Original / dense B15 | Original / dense widest recall |
| --- | --- | --- |
| Free coordinates + bounded affine,2D | 4.9867% /1.4680% | 66.4467% /74.7613% |
| Retained t-SNE affine,2D | 9.6707% /3.2480% | 67.2933% /75.1747% |
| Free coordinates + bounded affine,3D | 9.7787% /4.2360% | 69.9027% /78.2093% |
| Retained t-SNE affine,3D | 15.2933% /7.2813% | 69.4240% /77.3933% |

Some widest-budget and continuity scores improve in 3D, but the 100K map loses original B250 by **2.1253 points** against direct inference and fails the cohort guard. Dense tight gain over direct is 0.8920 points, below the one-point target; original tight gain is unresolved. Against the stronger incumbent, tight recall loses 5.5147 / 3.0453 points. No endpoint meets the combined goal, and additional unchanged free-coordinate dose is not admitted.

The separate actual-anchor diagnostic also deteriorates: on 512 training queries against 1,999,488 training references, B15 falls **1.6276→0.4818% in 2D** and **3.8542→1.7969% in 3D**. This rules out transfer as the only source of this run's tight-fidelity loss. It does not isolate capacity or prove the native objective has a quality ceiling: fresh optimizer units/state, zero weight decay and FP32 outputs differ from the neural run. A learning-rate or constraint control would require its own registration; none is automatically queued.

Retain the 2D50/3D200 bounded-affine incumbents. The next recorded directions are to measure actual t-SNE anchor quality on the same training truth, qualify a 4M refined-support comparison, and qualify local refinement with explicit boundary treatment. These are unregistered directions; no additional storage reservation or fit is claimed. The user-authorized 24-hour campaign remains active through 2026-10-18T00:25:27Z. Final 5K remain sealed and no 125M projection has begun.

The [auxiliary-coordinate note 0233](../markdowns/0233-auxiliary-coordinates-parametric-embedding.md) retains this negative result and its parameterization caveats. The library remains 280 notes, including the source-pinned HSNE/HUMAP additions and their implementation limits.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/summary.json` (SHA256`aded0db8e0045119a5a972bf4ad73a1a154ea822de973c77e750c4481cb3aa93`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/result-audit.json` (SHA256`97d5aaa3fa4f69b0be95ab7dd6bb911d8f0887266a1a80b0da6682cdbff2780f`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/visual-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/poststudy-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/next-directions-post-native-coordinate-v1.json`.


## October 17, 16:39 UTC: fitted-anchor diagnostic and refined-mode placement complete

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-v1/`

The fixed diagnostic scores 512 fitted training queries and 512 unseen development queries against the same 1,999,488 training references. All probe queries are excluded from that reference list. The training queries participated in fitting. This is a conditional diagnostic across different query groups, not a causal estimate of transfer loss or a promotion test.

| Layout | Training B15 / B16000 | Unseen B15 / B16000 |
| --- | ---: | ---: |
| Native 300K, 2D | 1.6276% / 76.6406% | 1.2891% / 76.6667% |
| Short refinement 50, 2D; unseen affine | 15.1823% / 75.6380% | 3.3203% / 76.7708% |
| PCA t-SNE 2250, 2D; unseen mode | 20.8594% / 74.8958% | 21.2109% / 73.8542% |
| Native 300K, 3D | 3.8542% / 78.1901% | 3.6849% / 79.0495% |
| Short refinement 200, 3D; unseen affine | 26.1068% / 77.6042% | 8.1641% / 79.8177% |
| PCA t-SNE 2250, 3D; unseen mode | 28.0599% / 77.5130% | 26.6797% / 76.6536% |

Both native score matrices replay exactly. All 512 unseen placements per nonnative case replay exactly, and fixed full-sort map witnesses pass for every layout. Isotropic-frame reconstruction error is at most 1.07e-14. The CPU diagnostic takes **11.34 seconds**, with peak RSS **0.477 GiB**. Figure v2 clarifies actual-anchor versus unseen-placement labels without changing data.

That result motivates one separately registered absolute-mode comparison on the same 2D50 / 3D200 short-refined anchors. It fixes the existing 30 source neighbors, temperature 0.05, three mean-shift steps, bandwidth twice median nearest-other anchor spacing, and a final five-unit displacement cap from native inference. The uncapped version is diagnostic only. Both capped candidates must gain at least one point against direct inference and half a point against the retained affine map on both tight metrics, with positive family-adjusted intervals and unchanged broader/cohort guards.

The completed 54-contrast audit finds **both candidates fail retention**. Original/dense tight recall reaches **17.3440% / 13.4644% in 2D** and **20.0173% / 16.6373% in 3D**. Gains over retained affine are 7.6733 / 10.2164 and 4.7240 / 9.3560 percentage points, all with positive family intervals. But original B2000 / dense B16000 fall by **6.9107 / 6.1800 points in 2D** and **6.4360 / 5.2787 points in 3D**. Worst cohort differences are -7.8363 and -7.2037 points. The uncapped maps also lose broader recovery; applying the cap decreases all reported recall budgets further while improving continuity. A movement bound does not guarantee neighborhood retention.

All stored capped movements satisfy five units. The cap affects **143,003 / 116,163 rows** in 2D/3D. Independent scalar mode/cap witnesses have zero saved-coordinate error; every cap composition is checked, and bootstrap replay differs by at most 3.97e-15. Mapping both rules takes **40.23 / 42.32 seconds**. The original worker finishes the scientific audit, then fails while plotting eight raw original-panel budgets against three reported metrics. A separate renderer fixes only those axis values; original code, scores and failure are preserved. Launch-to-plot-failure is **160.64 seconds**, with rendering recovery **0.37 seconds**. The recovered figure is manually reviewed.

Retain the 2D50 / 3D200 bounded-affine maps. No automatic cap or bandwidth sweep is admitted. Next, qualify 4M refined support, including sparse-index width and resource costs; no larger fit is admitted by these results. The library's openTSNE note retains this distinction between fitted geometry and whole-map placement. The storage plan is **225.99 GiB**, with about **388 GiB free**; final 5K remain sealed and no 125M projection has begun.

Receipts: diagnostic summary `858de07590c7a4e81dca54cba2d70df4db23c577ec0dc72dac4741378bbe018e`, audit `e27caa71e5be336f6f466fc1ac9c44d91788d02ddc61ccd109d6b2435b93df33`; refined-mode summary `454660e470aa78889ae80c78c72343aef2027d0efbddc5a1075e1bb28f8bab44`, audit `e6d341fad32ca5b88a3ab15897b2d8d8555e52ae2c161cd9c097aaf3c285694a`.


## October 17, 17:04 UTC: 4M graph preparation active; native initialization complete

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-graph-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-projection-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support-4m-feasibility-v1/`

The 4M feasibility check confirms exact nesting of existing 2M/4M identities and exclusion of both evaluation panels and final roles. Vector-family exclusions remain inherited from the qualified-selection receipt. On a fixed 4,096-row synthetic fixture, chunked conditional probabilities and the symmetric normalized matrix reproduce installed openTSNE bit for bit. Both 2D/3D optimizers accept int64 sparse indices and reproduce the int32 result. This does not qualify a full 4M optimizer or memory peak.

The maximum 2.4 billion symmetric entries exceeds signed int32 range. A worst-case FP64/int64 CSR alone needs **38,432,000,008 bytes**. The explicit persistent-array calculation totals **72.35 GiB** with workspace/checkpoint/headroom allowances, suggesting **75 GiB** for a future complete follow-up. The original44GiB estimate is insufficient. Full host transient allocation still needs a separate check. The feasibility diagnostic takes **5.47 seconds**, with no GPU use or corpus fitting.

Only graph preparation is initially admitted, with **25 GiB** reserved and a one-hour window ending **17:52:14 UTC**. Its full 4M CAGRA index is built. Sampled strict graph recall is **99.9371% at90** and **99.7689% at300**; respective tenth percentiles are100% and99.3333%. Placement recall30 is **99.7656%**, tenth percentile100%. Four independent full FP64 CPU boundary witnesses pass. Both searches pass their fixed acceptance rules on their first settings. Full graph/lookup arrays and final receipts remain in progress; they are not yet admitted as completed inputs.

At this observation, graph progress is **425,984 / 2,005,000 rows** in `searching_evaluation_to_anchors`. The index's RMM allocation peak is **26,624,000,000 bytes**, below its28GB limit. The two-second whole-device watchdog observes **27,199,012,864 bytes**, below30GB. These are different measurements; polling can miss brief peaks outside RMM. Both GPU locks and the shared resource protocol remain active.

A separately registered CPU preparation completes both4M native-coordinate arrays and FP64 centered/scaled initializations in **285.15 seconds**, concurrently with graph work. It copies the original2M coordinate prefixes exactly and projects only the added2M using the same2M300K weights. Three original-shape batches and three new batches per dimension replay bit for bit. Scales stay **11.051044154855315 /14.144474107966042**, with no jitter. The stage uses **1.46 GiB peak RSS** and **240,008,331 stored bytes**; dropping local source mmap pages after copied batches bounds resident memory without altering source data.

The projection uses an additional **0.5 GiB** reservation. Graph plus projection reserve25.5GiB of the proposed75GiB follow-up; the remaining49.5GiB is **not admitted**. The campaign storage plan is now **251.54 GiB**, with **367.58 GiB free**. Coordinate fitting still requires completed graph inputs, bounded-memory affinity construction, an independent optimizer restart/timing check, and a fixed quality contract. Final5K remain sealed. [Next execution requirements](../../../latent-basemap/experiments/openalex/comparison.json) preserve the2D50/3D200 retained maps while this larger-support preparation runs.

Projection receipt SHA256: `cb35527a8a72f51646f432e86c4348dbe923e4f989544c278a18c1f047c47a0a`. Feasibility receipt SHA256: `004d4f222e0fdb0c5d0e968094e52c6bf33a2d26e94514d81d2811db928da4f8`. The live observation is saved at `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-preparation-review-v1.json`; do not treat its snapshots as terminal graph receipts.

## October 17, 17:28 UTC: 4M graph and affinities audited; fixed support experiment qualifying

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-graph-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-affinity-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v1/`

The graph worker has exited successfully. Complete graph and placement preparation takes **844.36 seconds**, including **791.20 seconds of GPU work**. Whole-device polling observes **27,199,012,864 bytes**, while RMM tracks **26,624,000,000 bytes**; both limits pass and the GPU is released. A separate 9.47-second audit verifies all saved graph/search hashes and independent CPU cosine witnesses, with maximum graph-distance error1.38e-7 and placement-cosine error4.61e-7. A separate all-row projection audit confirms exact old2M prefixes and centered/scaled initialization errors below2.05e-12.

The new affinity builder matches installed openTSNE bit for bit on a fixed4,096-row read-only fixture, including neighbor index order. It computes conditional probabilities in4,096-row chunks, forms one directed transpose in RAM, and uses two8,192-row passes to count and save the symmetric matrix. This avoids allocating a full oversized sparse sum. The actual matrix has **1,875,521,824 entries**, with FP64 values and int64 indices; the actual count fits int32, although the preconstruction upper bound did not. The same immutable matrix will serve both dimensions.

Construction takes **280.10 seconds**; the enclosing watcher takes282.11 seconds. Its observed peak RSS is **30,281,060,352 bytes (28.20GiB)**, and host available memory never falls below100.97GiB at two-second samples. Stored study data is39,758,455,756bytes. Conditional total mass is4,000,000 and joint mass is1. The unchanged solver produces **12 rows outside realized perplexity95–105**, maximum178.2714. These rare exceptions are recorded; no affinity solver change or retuning is introduced into the comparison.

An independent17.34-second audit rehashes every saved array, checks conditional total mass with scalar summation, and checks forward/reverse joint probabilities and scalar entropy for fixed rows plus all12 outliers. Maximum pair error is3.31e-24 and scalar perplexity error9.95e-14. Full finite/range checks and the installed-solver fixture remain inherited from the completed builder; this audit does not claim an independently recomputed full matrix.

The remaining49.5GiB reservation is admitted, bringing the full4M allowance to75GiB and the campaign plan to**301.04GiB**. About330GiB remains free, above150GiB. A prospective fixed comparison is registered: **4M anchors, 50 normal2D updates and200 normal3D updates**, the same2M300K native models and scales, p100/k300 affinities, and the retained ridge0.1/linear2sigma/finalcap5 transfer. New-lookup zero-motion and scalar witnesses pass before fitting. Full4M continuous4 versus2+disk2 optimizer checks and measured timing are running; production requires those checks to pass within its20:27:27UTC fit deadline.

Primary promotion requires both tight gains of at least1percentage point over direct native and0.5points over retained2M affine, positive54-family intervals, broader-metric losses no worse than0.5points and cohort losses no worse than1point. Translation pluscap5 is a fixed diagnostic only. All54 contrasts will use100K paired bootstrap resamples and independent replay. Doubling support also changes graph density and automatic learning rate; this is a practical recipe comparison, not an isolated causal estimate of sampling density. No new quality score or full-corpus projection is claimed, and final5K remain sealed.

Affinity completion SHA256: `60715d42da45e7eb9ff4166094544d9cd76342bf3e49d7e9ba06310f5b1b7198`. Fixed study contract SHA256: `df9ac2ac9bc491bb9cdc2a00762b89d56788feef3b9d7dbd6d3abf5137f1d168`. The [openTSNE note](../markdowns/0033-openTSNE.md) retains these as local implementation observations, not results of the paper.

## October 17, 17:31 UTC: multiscale affinity reference added

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-labs/research/markdowns/0280-multiscale-sne-similarities.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-multiscale-sne-source-audit.json`

The library now has **281 notes**. [Entry0280](../markdowns/0280-multiscale-sne-similarities.md) connects a distinct affinity-scale direction to the current local/broad-recovery tradeoff. Its claims are limited to the publisher abstract, verified institutional metadata and installed openTSNE implementation; the restricted journal full text was not read, and no numerical paper benchmark is asserted.

A possible next fixed comparison uses p30 and an equal p30/p100 probability average on the existing2M k300 graph, with the same native initialization,50/200 update counts and bounded-affine transfer. This changes attraction scale without introducing another unchanged dose extension. It is an unregistered direction requiring probability/implementation checks and its own resource and quality contract. The4M support experiment is unchanged and remains in full-size restart/timing qualification; no new quality observation motivates this proposal.

## October 17, 17:38 UTC: full4M restart passes; runtime-only successor launched

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v2/`

Both continuous4 versus2+disk2 full4M checks pass with exact coordinates, gains, updates and parameters. Scalar KL discrepancies are3.55e-13 in2D and7.18e-13 in3D, below the1e-10 diagnostic tolerance. Four-step reference costs are**23.0042 /132.8473seconds**. The combined fixed50/200 forecast, including50% margin and120seconds per dimension, is**10,634.88seconds (177.25minutes)**. This is a conservative forecast, not measured production time.

The original three-hour fit window has slightly less remaining time after qualification, so its registered timing guard correctly refuses production. Both processes exit; there is no fit admission, production checkpoint, map or quality score. The original failure, passed qualifications and timing review are preserved.

A separate successor launches at17:37:25UTC with a **four-hour fit window ending21:37:25UTC**, still within the authorized campaign. It reuses the passed full4M checks after rehashing all original inputs and confirming an identical fresh-embedding factory, identical production loop, optimizer parameters, and unchanged scientific settings. The earlier qualification files are hardlinked without changing their original bindings; scoring explicitly checks those inherited bindings. No passed optimization canary is rerun. The worker rechecks affinity fingerprints and the same measured forecast before starting fresh50/200 fits.

The54 contrasts, primary controls,100K bootstrap seed, transfer, geometry and quality guards remain fixed. There is no extra storage reservation, and about330GiB remains free. The original attempt was a runtime refusal, not a scientific negative result. Final5K remain sealed. The literature index now has281 notes, including the separate multiscale-affinity direction; that direction has no fit admission.

Successor contract SHA256: `17796968af0abaf7fde354e0d23409e6f75caaff6222ad91616f971c42e5c6cd`; scientific-settings comparison SHA256: `d256e4ae1d6d63cb3f235a9ba0203ecff0aecfd45642697c788d38beb42a43f9`.

### 17:39 UTC — Fixed4M production admitted

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v2/fit-admission.json`

At17:38:03UTC, the successor passes affinity/input/optimizer-parameter checks and admits the unchanged50/200 fits. The2D optimizer is advancing;3D follows in the same worker. Both endpoints will be scored only after the worker exits. The177.25-minute figure remains a conservative combined fit forecast, not an observed completion time. No new quality result exists yet; the campaign remains active.

## October 17, 17:46 UTC: earlier multiscale counterevidence retained; numerical preflight active

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/multiscale-prior-evidence-review-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-preflight-v2/`

The campaign already completed a291,556-anchor PCA multiscale experiment. At2,250 updates, its2D B15/B2000 is16.9147%/57.9560%, versus16.5445%/59.0720% for p100. In3D the mixture is17.3867%/59.9800%, versus17.5360%/60.8827%. Both use the250K-reference panel and mode placement. The new literature note now retains these canonical point estimates and their limits. They show a tradeoff, not a reason to assume an averaged objective will improve the retained native-layout maps.

A small training-only preflight now checks p30 and an equal p30/p100 average on a commonk300 support. It checks the installed averaged-affinity construction, sparse index width, scalar probabilities on512 fixed training rows, and a possible full-study storage/timing budget. It does not admit a full affinity build or corpus fit. The first preparation stopped before registration because a historical helper was assumed to exist in the wrong frozen directory. A separate successor pins and copies the exact scalar function from its original completed worker; the failed preparation is preserved. The two attempts share0.05GiB, bringing the campaign plan to301.09GiB.

The4M2D fit completes50 updates in239.42seconds at17:42:02UTC. Its3D fit is running. Scoring waits for both endpoints and worker exit; no4M quality conclusion is drawn from the optimizer loss.

## October 17, 18:09 UTC: common-support affinities audited; fixed four-fit family queued

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-preflight-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-build-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-refinement-v1/`

The training-only preflight completes in **5.58 seconds**. The installed openTSNE `Multiscale` construction and a normalized sum of separately normalized p30/p100 matrices match exactly on a 1,024-row fixture, including sparse index order. Five discarded updates per affinity and dimension produce exact int32/int64 coordinate agreement. On 512 fixed training rows, p30 on k300 versus p30 on k90 has mean total-variation distance **0.13579859** (maximum0.40008503). Thus truncating the narrower affinity to 90 neighbors would change more than its perplexity. Both new targets retain the original k300 candidate graph; zero-valued edges can still differ.

The full2M builder reuses the immutable completed p100 matrix and saves only new p30 and averaged matrices. Their nonzero counts are **924,754,840** and **924,809,226**, with FP64 probabilities and int32 indices. The normalizers are2,000,000 for the raw p30 symmetric construction and1.9999999999999998 for the sum of the two normalized matrices. Stored joint probability mass is1. Construction takes272.20seconds, or **274.13 seconds** including its external watcher. Observed peak RSS is **22,549,516,288 bytes (21.00GiB)**; stored data is **27,057,530,899 bytes (25.20GiB)**. Both builder processes have exited.

The unchanged raw Gaussian solver produces **942 of2M p30 rows** outside1% realized-perplexity error (0.0471%), with maximum138.4169. A separate **32.80-second** saved-array audit verifies every saved hash, the original p100 checkpoint/fingerprints, scalar conditional total mass, entropy on all942 flagged rows plus fixed rows, and forward/reverse p30 and averaged-probability witnesses. Maximum pair error is2.65e-23 and scalar perplexity error1.14e-13. The audit does not independently recompute the full matrix; full structural checks and the official-construction fixture remain inherited from the builder. No solver retuning is introduced.

A separate fixed family registers **p30 and mean(p30,p100), each in2D and3D**, on the same2M training anchors, exact native initializations, and **50/200 normal updates**. Source-neighbor lookup, local affine ridge0.1, linear2sigma bound and finalcap5 remain fixed. The four-case contrast ordering is checked independently before the workers are frozen. The **108 contrasts** use100K paired bootstrap resamples with independent replay. Both tight gains must be at least1percentage point over direct native and0.5points over retained p100 affine, with positive family-adjusted lower intervals; other metrics may lose at most0.5points, cohort macros at most1point, and movement stays at most5. Translation remains diagnostic only. This is exploratory reused-development evidence, not a fresh holdout confirmation.

At **18:06:35 UTC**, controller3871759 enters the CPU fitting queue behind the actual4M worker3835811. This is a resource gate, not a result dependency: independent4M scoring may overlap. Each affinity/dimension still requires a full2M continuous4 versus2+disk2 restart check, with exact coordinate/optimizer arrays and KL tolerance1e-10, before a measured-time forecast can admit fresh production. All qualification updates are discarded. A fresh fit window is created only after the CPU slot clears, capped at3hours and leaving at least15minutes for scoring before00:24:27UTC. No new production fit or quality result exists at this timestamp. The4M2D endpoint is complete in239.42seconds; its3D fit remains active.

The preflight attempts share0.05GiB, and the build plus fixed fit family share **40GiB**. Total campaign planned storage is **341.09GiB** with about304GiB currently free, above150GiB. No extra reservation is charged for queued fits. Retained maps stay unchanged, final5K remain sealed, and no125M projection is admitted here.

The [multiscale note0280](../markdowns/0280-multiscale-sne-similarities.md) and [openTSNE note0033](../markdowns/0033-openTSNE.md) now connect these implementation facts to the primary sources and earlier mixed small-support result. The library still has281 notes; no duplicate entry is added. The prior mixture used291,556 anchors, PCA initialization,2,250 updates and unequal k90/k300 supports. The present recipe is a distinct adaptation, not the first multiscale test and not a reproduction of the paper's full scale sequence.

Affinity completion SHA256: `d51e82008cc0ab4c908112404618214188a3570e3b4fd881ab3f4f3d46438c01`. New family contract SHA256: `a7c4ae22a5921c4c49f363d0a9fa7aa16b85000fb6752cd6719c8fb55018e22e`; frozen manifest SHA256: `057f080cbdd4916a0b0b536bcef559153150a93907da38a39cc74a281a17cf75`.

## October 17, 18:44 UTC: training-window graphs audited; local refinement launched

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/local-window-preflight-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/local-window-preflight-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-graph-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-refinement-v1/`

Four training-only windows, centers 0 and 64 in each dimension, test the local layout recipe before any new development scores. Each contains 47,059 of the same 2M training anchors. The exact installed development UMAP/PyNNDescent Python source is copied into a manifest-bound snapshot; its upstream revision cannot be verified because the recorded temporary source directory is missing. These experiments must not be attributed to a verified upstream release. The recipe uses Adam for 200 epochs, four CPU threads, seed equal to center ID, and centered native initialization scaled by its maximum absolute value. The engine additionally rescales each axis by its 5–95% interval. Weighted similarity alignment allows reflection and a positive scale; independent known-transform and SciPy fixtures agree within 3.56e-15.

The first preflight completes, but **all four default neighbor graphs fail** the registered mean-at-least-95% and tenth-percentile-at-least-90% source-k14 recall gate:

| Window | Sampled mean recall | Tenth percentile |
| --- | ---: | ---: |
| 2D center 0 | 94.1964% | 85.7143% |
| 2D center 64 | 92.8571% | 78.5714% |
| 3D center 0 | 93.7500% | 79.2857% |
| 3D center 64 | 94.6429% | 85.7143% |

The independent auditor reproduces these failures using full FP64 cosine sorts on all 32 fixed queries per window. A passed arithmetic audit does not turn the failed graph gate into a passed experiment. The first preflight and its 72.03-second monitored cost remain preserved.

A separately registered CAGRA graph build retains the same windows and acceptance thresholds. It uses normalized features, degree 64, intermediate degree 128, 64 search candidates, and cosine reranking to save self plus 14 neighbors. The four pilot graphs pass, admitting the remaining 252 within the original one-hour build window. All 256 complete in **632.32 seconds** including monitoring, with **909,115,392 bytes** observed whole-device peak and **359,294,544 bytes** peak tracked allocation. Its GPU-stage duration includes CPU audits; it is not a GPU-utilization measurement. Both builder processes exit and release the GPU.

A separate **99.56-second** full-sort audit recomputes 32 queries for every window: the minimum window mean is **99.7768%**, and every window's tenth percentile is 100%. All saved hashes, training roles, finite/distinct/self ordering and distance witnesses pass; the largest audited cosine-distance error is 7.21e-7. These sampled checks do not establish exactness of every graph row.

The replacement preflight supplies the completed pilot arrays unchanged to the same optimizer. All four graphs have 100% sampled recall, and all four layouts and alignment checks pass; the model's retained graph arrays are bit-identical to the supplied arrays. The monitored preflight takes **60.03 seconds**. Its forecast for the full fixed family, with 50% plus 600 seconds of margin, is **2,977.29 seconds (49.62 minutes)**. The expected warning that UMAP's own unseen-point transform is unavailable is irrelevant to the registered transfer, which uses our separate global source-neighbor displacement rule.

At **18:42:27 UTC**, the full local-window controller launches; production admission follows at18:42:47 after input hashing and timing checks. It fits 128 windows per dimension on the original 2M anchors, reusing the four completed preflight fits after binding checks. Each training anchor takes the aligned coordinates of its nearest center among containing windows, with center ID breaking exact ties. Uncovered anchors retain their native coordinates. The scorer independently reconstructs all 2M ownership assignments and every saved similarity transform. It then uses the unchanged source-30 lookup, cosine-softmax temperature0.05, ridge0.1 affine displacement, linear2sigma bound and total movement cap5. Translation is diagnostic.

The **54 contrasts** and 100K paired bootstrap draws are fixed before fitting. Primary controls remain direct native and retained p100 affine. Both tight gains must reach 1 percentage point over direct and 0.5 points over retained affine, with positive family-adjusted lower intervals; other metrics may lose at most0.5 points, and cohort macros at most1 point. Additional boundary checks split native development points by nearest/second-nearest center distance ratio above0.8: **585 boundary /4,415 interior queries in2D;374 /4,626 in3D**. Each group's nine metric differences must be at least−1 point against both primary controls. These are point-retention guards, not additional confidence intervals. No new quality scores exist yet. Different optimizer, affinity and locality choices prevent a causal claim about tiling alone.

The fit deadline is **20:42:27 UTC**, and the whole-study deadline is **21:12:27 UTC**. Four CPU threads overlap with the running 4M fit; later 4M scoring and affinity fitting may overlap within a maximum declared24 of32 CPU threads. The 4M 2D endpoint is complete, its3D endpoint is running, and the affinity family remains queued only behind that actual fit worker. The retained maps remain unchanged.

Local preflight/source files reserve1GiB; window graphs and the full fit family share4GiB. No second fit reservation is charged. Total campaign planned storage is **346.09GiB**, with **302.47GiB free** at18:44, above the150GiB floor. The final5K remain sealed and no125M projection starts here.

[CAGRA0281](../markdowns/0281-cagra.md) adds the primary algorithm reference and keeps published hardware/throughput claims separate from our graph and map measurements. The library now has **282 notes**. The [source audit](2026-10-17-cagra-source-audit.json) pins primary sources and local evidence. Full-window contract SHA256: `ac7f7b231959ea7506790581b68bfd5f86ffd26ed41116f524c6d6397f3e4b14`; frozen manifest SHA256: `4fbf2e5ad07576c053bdcae3504c9d0e1aeeaaa9db6de66e122f1651fe90c1c4`.

## October 17, 18:47 UTC: existing UMAP comparison corrected

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-labs/research/markdowns/0001-umap.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-umap-comparison-source-audit.json`

The existing UMAP note contained unconditional global-fidelity and runtime rankings, a t-SNE size ceiling of hundreds of thousands, and a claim that new points required refitting. Primary UMAP documentation, the initialization reanalysis, the openTSNE journal record and its transform API support a narrower comparison. The revised note separates initialization, implementation, fit size, transform and neural inference. It also distinguishes the current local Adam source snapshot from a verified upstream release. No new paper or experimental result is claimed; the library remains282 notes.

The mutable literature index now presents current campaign state once, linking to the dated records for historical counts and pending-to-completed transitions. Earlier experimental failures and original receipts remain preserved.

## October 17, 19:09 UTC: neural displacement regression fails the stronger prediction control

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/residual-teacher-preflight-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/residual-teacher-dose-v1/`

The successful short t-SNE layouts motivate a limited neural-transfer question: can a small network predict their displacement from native coordinates? This differs from regressing an entire unrelated layout, but the corrected September8 fixed-teacher result remains counterevidence (DINO B2000: direct0.8596, fixed teacher0.5825, alternating0.4391). It is not treated as a new discovery or a universal failure of distillation.

Both targets come from the same2M training anchors, with50/200 normal t-SNE updates in2D/3D, transformed back to native units and capped at5. A fixed split assigns1.9M rows to regression and100K to regression holdout. The holdout participated in the original teacher layout; this is a prediction-error diagnostic, **not unseen map-quality evaluation**. The comparison uses1,024 fixed holdout witnesses. Every source-30 translation/affine control neighbor belongs to the1.9M fit subset, excluding all100K holdout rows. A separate8,192-row training monitor measures the growing fit/holdout gap.

The fixed model is a768–1024–512–256–output SiLU network with zero-initialized output, source inputs scaled by sqrt768, AdamW3e-4, BF16 training and FP32 inference. It regresses bounded displacement using squared error. This is neither direct neural KL training nor an adapter reusing a frozen backbone. There is one seed per dimension. The2K pilot passes zero-output identity, exact same-process4 versus2+disk2 model/optimizer/sampler state, and inference batch checks. All qualification updates are discarded.

| Dimension | 2K heldout MSE,100K rows | 10K heldout MSE,100K rows | 10K neural MSE,same1,024 witnesses | Affine MSE,same1,024 witnesses | Neural / affine |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2D | 0.07972708 | 0.08430466 | 0.08225160 | 0.04993888 | 1.6470 |
| 3D | 0.13278770 | 0.13702210 | 0.13361209 | 0.06236583 | 2.1424 |

The2K pilots beat the weak constant-mean feasibility control, but are already61.5% /98.2% worse than affine on the common witnesses. Because fitting costs only4.82 /3.67seconds including monitor inference, a separately registered successor checks **one fixed10K endpoint**, with4K/6K diagnostics. It first restores the earlier2-step canary in a fresh process and reproduces the original continuous4 model, optimizer and sampler arrays exactly, then restores the actual2K states and adds8K updates. Model, optimizer, targets and split are unchanged. Only the10K endpoint can qualify, requiring at least5% lower witness MSE than affine.

Both dimensions fail that stronger screen. Training-monitor MSE falls from0.07032→0.04114 and0.12274→0.06873, while full holdout MSE worsens. Earlier4K values remain visible rather than being selected after the fact. The fixed regression recipe is **closed with no further dose or map-quality fit admitted**. The result supplies no universal capacity claim, and it does not equate coordinate error with neighbor recall.

Independent CPU audits rehash all inputs and outputs, reconstruct all saved training/holdout error curves, replay1,024 model predictions per dimension, check every optimizer step counter, reproduce the saved-state comparisons and verify teacher-cap witnesses. CPU/GPU output differences stay below1.33e-6; MSE reconstruction differences stay below4.78e-14. The actual capped teacher coordinates respect5 units; separately rounding their displacement toFP32 produces a recorded maximum norm5.00000022 in3D, a representation detail rather than a cap violation in the coordinates. Both figures are visually reviewed.

The2K study takes **26.01seconds** including monitoring, and the continuation **48.02seconds**. GPU-stage durations are12.23 /37.30seconds and include CPU checks/inference bookkeeping; these are not GPU-utilization measurements. Observed whole-device peaks are7.079 /7.092GB. The GPU is released. Both studies share the original2GiB reservation, bringing the campaign plan to **348.09GiB**; about302GiB remains free above150GiB. The final5K stay sealed.

Meanwhile all256 local-window fits finish at19:06:33UTC in1,430.00worker seconds;2D and3D window loops take706.63 /717.93seconds. Independent ownership/geometry and map scoring are running. The4M3D fit is still active; the affinity family remains queued only behind that actual worker. No new map-quality result is claimed at this timestamp. The [auxiliary-coordinate note0233](../markdowns/0233-auxiliary-coordinates-parametric-embedding.md) now records this separate regression counterexample. The library remains282 notes.

## October 17, 19:19 UTC: 4M support passes; fixed local windows fail

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-refinement-v1/`

The completed4M support experiment passes the registered primary screen in both dimensions. It retains the same2M-trained native base, nested anchor prefix, p100 recipe,50/200 normal updates, source30 lookup, ridge0.1 affine displacement, linear2sigma and total5-unit bounds. Enlarging support changes the graph, probability normalization and numeric auto learning rate; this is not a coverage-only causal estimate.

| Dimension | Original / dense tight recall | Change over2M affine, percentage points | Family95 intervals, percentage points | Original / dense widest recall |
| --- | --- | --- | --- | --- |
| 2D |10.2160% /3.8520% |+0.5453 /+0.6040 |[0.2147,0.8796] /[0.3267,0.8929] |67.2293% /75.1360% |
| 3D |15.9627% /8.2360% |+0.6693 /+0.9547 |[0.3177,1.0236] /[0.5737,1.3209] |69.4027% /77.5213% |

All broader, continuity, cohort and movement point guards pass. The independent auditor replays all54 contrasts and six control screens, validates actual50/200 optimizer counts and inherited restart qualifications, checks every geometric bound and scalar placement witnesses, and verifies both reference panels. Both figures are visually reviewed. Select these4M maps as current development leaders; preserve prior maps and all already frozen study controls. This remains reused5000-query development evidence, with final5K sealed and no125M projection or independent confirmation.

The2D fit takes239.42seconds;3D takes5,314.60seconds. The complete successor takes5,789.45seconds (96.49minutes), including scoring/audit and rendering, with33,720,369,152bytes (31.40GiB) observed peak fit RSS. The earlier timing refusal and original qualification cost remain separately recorded.

The independent window study completes all256 fits and evaluation in1,616.94seconds (26.95minutes). Original/dense tight recall is7.7773% /2.3800% in2D and12.0013% /4.9000% in3D. Relative to prior2M affine it loses1.8933 /0.8680 and3.2920 /2.3813points; all four family-adjusted intervals are negative. Both dimensions fail their primary screens and prespecified boundary-group retention checks. All2M ownership assignments, every similarity transform, stitched positions, scalar transfer, metrics and54-contrast bootstrap replay pass independent checks. Both figures are reviewed. The arithmetic is valid and the scientific result is negative. Close this fixed local optimizer/affinity/scale/alignment/hard-stitch recipe; it does not reject all local maps or prove that boundaries caused the loss.

The affinity-scale worker starts at19:11:04UTC after actual4M fit exit. All four full2M continuous4 versus2+disk2 checks pass, and production is admitted at19:16:45UTC. Its primary2M p100 control remains frozen. A later comparison with the newly selected4M maps must be identified separately. Current planned storage remains348.09GiB, with about301GiB free. A read-only fitted-anchor window diagnostic is being prepared to distinguish weak actual stitched layouts from unseen-placement loss descriptively; no new window fit is admitted.

The [MLS0276](../markdowns/0276-moving-least-squares-deformation.md) note records the larger-support result as our adaptation. [HUMAP0279](../markdowns/0279-humap.md) records the negative window result without attributing it to the paper. The library remains282 notes.

## October 17, 19:28 UTC: fitted-window coordinates also trail short global t-SNE

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-anchor-diagnostic-v2/`

A fixed existing-coordinate diagnostic scores512 fitted training queries and512 distinct unseen development queries against the same1,999,488 training-reference identities as the earlier short-t-SNE diagnostic. Training rows use their actual stitchedFP64 positions, without displacement caps; unseen rows use saved bounded-affine placement. No model is fitted and no parameter is selected.

| Dimension | Window actual-anchor B15 | Short-t-SNE actual-anchor B15 | Window unseen B15 | Short-t-SNE unseen B15 |
| --- | --- | --- | --- | --- |
| 2D |10.6771% |15.1823% |1.8490% |3.3203% |
| 3D |16.1068% |26.1068% |4.5182% |8.1641% |

The actual stitched anchors already lose4.5052 /10.0000percentage points at B15 relative to short globaltSNE. Unseen placement alone therefore does not explain the window recipe's loss. This does not isolate optimizer, affinity, scale, alignment or stitching, and the training/unseen groups contain different papers. It is a descriptive diagnostic, not an independent promotion test or estimate of causal transfer loss.

All input hashes, source/query roles and inherited control means pass. Full-distance-sort witnesses verify all nine budgets on eight queries per dimension; a fractional-tie fixture passes. All512 unseen placements per dimension replay bit-exactly and agree with independent scalar least squares. The successor completes in10.30seconds including monitoring, peaking at475,983,872bytes RSS. The first attempt stops at import time before creating scores because its local common module shadows the inherited scorer helper. That failure is preserved; the separate successor changes only the module name/output paths, with a checked settings diff, original deadline and shared0.1GiB reservation. A separate render revision clarifies training-versus-unseen legend labels without changing scores and is visually reviewed.

No further unchanged window fit is admitted. The4M-support maps remain the development leaders, and the affinity family continues. Planned storage is now348.19GiB; final5K remain sealed.

## October 17, 19:34 UTC: direct neural NCE kernel/noise feasibility

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-intent-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-math-v1/`

A distinct feasibility intent crosses native versus Student kernel shape and NCE prior ratio9.002442 versus500 in2D/3D. The proposed positive law is the existing global2M p100 conditional graph, and all cells would start from immutable300K native parents. The earlier learned-normalization experiment used k15 positives, while the p100 attraction factorial kept the native capped/fog objective. Their negative results remain counterevidence; neither tested this combination.

The Student coefficient matches the native kernel at probability0.5 and radius0.659149; this does not match all near/far geometry. Two independent uniform1024-row noise pools propose1,048,576 Cartesian pairs, with exact diagonal correction in expectation. Reused pairs are correlated. Both NCE ratios use the same vector count and estimator; m is the prior/negative-loss coefficient, not a count of independent samples. A constant positive-loss multiplier avoids changing overall loss units with m. Learned normalization starts from a training-only estimate, with its accuracy to be checked separately.

CPU fixtures pass in0.413seconds: scalar error at most1.11e-16; central-difference gradients; finite zero-distance gradients; complete off-diagonal expectation; and agreement with the exact toy-KL coordinate gradient as m increases. At the synthetic-only m1e6 limit, relative gradient error is at most1.27e-6. That limit is not a proposed production setting, and these tiny fixtures are not map-quality evidence.

The intent proposes100K additional successful updates per cell,50K diagnostic checkpoints and100K primary endpoints, conditional on actual CUDA qualification and a measured forecast. No GPU qualification or production fit is admitted yet. A shared2GiB feasibility allowance raises planned storage to350.19GiB; actual free space is about301GiB. Every later fit must finish inside the original campaign, preserve both GPU leases and resource floors, and leave time for scoring against the new4M leaders. Final5K stay sealed. [Primary-source audit](2026-10-17-nce-kernel-noise-source-audit.json) updates existing notes0209/0200/0273 without adding a duplicate paper; the library remains282 notes.

## Library maintenance

New standalone entries are 0272, 0273, [0274, NeuralTSNE](../markdowns/0274-neuraltsne.md), [0275, LAMP](../markdowns/0275-lamp-local-affine-projection.md), [0276, Moving Least Squares](../markdowns/0276-moving-least-squares-deformation.md), and [0277, out-of-sample extensions](../markdowns/0277-out-of-sample-spectral-extensions.md); existing entries are extended instead of duplicated. The NeuralTSNE source review pins a July 2026 commit and distinguishes fixed within-batch probabilities from our corpus-wide neighbor graph. Its N-by-batch probability cache and optional exaggeration copy matter at our scale; the note records calculated memory costs rather than an unrun benchmark. It is an implementation reference for possible direct neural KL work, not a queued experiment.

Primary-source URLs, the scope of each claim and local counterevidence are retained. The openTSNE journal date is corrected to 2024. The existing compressibility-barrier and DREAMS entries now carry their verified ALT 2026 and TMLR publication metadata; neither is treated as a new discovery or proof of an OpenAlex quality ceiling. The index contains 282 summary files, including [HSNE0278](../markdowns/0278-hierarchical-sne.md), [HUMAP0279](../markdowns/0279-humap.md), [multiscale similarities0280](../markdowns/0280-multiscale-sne-similarities.md) and [CAGRA0281](../markdowns/0281-cagra.md). Subsequent outcomes should be appended to dated experiment records and linked here when they alter these decisions.

## October 17, 20:00 UTC: global-p100 NCE factorial starts after qualification

All eight full-input CUDA cells pass scalar/gradient checks and continuous4 versus2+disk+2 restoration in separate processes. The independent post-preflight review verifies the complete state digests, saved optimizer counters, parent/graph/CDF provenance and elapsed-cost calculation. Total preflight wall time is62.03seconds; observed whole-device peak is11.615GB. This does not establish a quality gain.

Eight fixed100K-additional-update fits from native300K now run under their own frozen contract. Kernel(native/Student matched at similarity0.5), NCE prior(9.002442/500) and dimension(2D/3D) vary; all cells retain the same global-p100 positives and correlated1024-by1024 Cartesian noise estimator. The ratio changes objective weights/prior, not sampled-vector count. Both kernels use unchanged model architecture and inherited optimizer state, with a fresh learned normalizer.

A training-only uniform similarity fit aligns each head to native300K coordinates, followed by a fixed five-unit movement cap. These eight final maps are primary.50K bounded maps and100K raw heads are descriptive, with no early winner selection. A234-contrast family compares final maps with directnative300K/new4M-support affine and tests matched kernel/noise effects and their interaction. Both recall and continuity cohort macros are retained in the guard. All100K bootstrap replicates will be independently replayed.

The measured fit forecast is2.09hours including50% margin and600seconds overhead; this is an estimate, not an observed finish. The fixed fit deadline is23:00:36UTC and the whole-study deadline remains00:24:27UTC, inside the original campaign end. Independent GPU/CPU queues overlap the active affinity-scale fit. Additional storage allowance is6GiB, bringing planned campaign storage to356.19GiB; launch-time free disk is299.28GiB, above the150GiB floor. Final5K remain sealed; no125M projection is admitted. The4M maps remain the selected development result until a later candidate qualifies.

Assets: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-cuda-v1/post-preflight-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-training-v1/contract.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-training-v1/launch.json`. The282-note library updates existing entries0200/0209/0273 and adds a stage-specific source/production record; it does not duplicate those papers.

## October 17, 20:08 UTC: first NCE midpoint is descriptive, with no tight gain

The first native-kernel/low-noise2D cell reaches50K additional updates and passes independent checkpoint, alignment/cap and metric audits. Original/dense tight recall is5.8387% /1.5147%, versus directnative300K6.0253% /1.5173%. Continuity rises by0.0036663 /0.0032736, but original B250/B2000 and dense B2000/B16000 fall by0.8120/0.5333 and0.8360/0.5800percentage points. This midpoint is descriptive; no family inference, quality-based stopping or changed dose follows. All eight100K endpoints remain fixed and pending.

An independent CPU watcher now audits each immutable50K/100K checkpoint, including typed full-state digest, every model/normalizer optimizer counter, finite parameters/moments and RNG-state presence. At this first midpoint, model steps are350000 and normalizer steps50000;19 AMP overflow retries are recorded separately from successful updates. GPU fitting continues independently. The audit adds only small JSON receipts within the existing6GiB allowance; declared aggregate CPU use is24threads against the26-thread ceiling.

Assets: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-training-v1/first-midpoint-review.json` and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-checkpoint-audit-v1/2d-native-low-u050000.json`.

## October 17, 20:38 UTC: affinity variants close; neural objective sweep continues

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-refinement-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-4m-control-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-completion-review-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-feasibility-v2/`

All four common-support affinity endpoints are complete. None passes the original 108-contrast screen against frozen 2M p100 affine. A separately registered 36-contrast comparison against the new 4M support leaders also fails all four candidates. This additional comparison was registered before affinity quality became available; it does not alter the original family. All eight tight-recall intervals against 4M lie below zero.

| Candidate | Original / dense B15 | Change vs 4M support, percentage points |
| --- | --- | --- |
| p30, 2D | 9.5587% / 3.3653% | -0.6573 / -0.4867 |
| p30, 3D | 15.1773% / 7.5773% | -0.7853 / -0.6587 |
| mean(p30,p100), 2D | 9.6040% / 3.3627% | -0.6120 / -0.4893 |
| mean(p30,p100), 3D | 15.2853% / 7.5507% | -0.6773 / -0.6853 |

Independent numerical, geometry, metric and complete bootstrap audits pass. The post-review checks source bindings and all original/additional point screens; original figures are visually reviewed. Keep the 4M support maps. The 4M comparison changes support size, graph and numeric auto learning rate as well as affinity; it is not an isolated bandwidth effect. The main controller takes 8641.26 seconds including its queue, with 4550.79 seconds in the fit worker. Additional comparison analysis takes 23.86 seconds; its wait is accounted separately.

The first three of eight NCE 100K-additional-update endpoints are scored and checkpoint-audited. B15 original/dense is 6.0000% / 1.4400% for native-low, 8.6453% / 2.2560% for native-high, and 4.3013% / 1.0400% for Student-low, all in 2D. None meets the required point gains over the retained 4M maps. Native-high improves tight recovery over direct native but loses 2.2147 / 2.5000 percentage points at the widest budgets. These are partial-family observations; all eight endpoints and the final 234-contrast analysis remain fixed. No early winner or changed dose is selected.

A descriptive actual-anchor diagnostic uses 512 training queries and 512 distinct unseen queries against 1,999,488 identical training-reference IDs. It is prospectively fixed for these new measurements but was designed after initial NCE map scores. Native-low/high actual training B15 is 1.4193% / 2.5911%, versus short-t-SNE 15.1823%; unseen B15 is 1.3802% / 2.2656%, versus 3.3203%. Thus unseen insertion alone cannot explain those two cells' deficit. Different objectives and optimizers prevent a pure capacity claim; distinct training/unseen papers prevent a causal generalization-gap estimate. The watcher will score all eight raw final heads without changing the primary map selection.

The new [Net2Net note0282](../markdowns/0282-net2net.md) accompanies a CPU depth-insertion feasibility study. A trainable 2048-by-2048 identity/ReLU layer adds 4,196,352 parameters. Both dimensions preserve all1,026 FP32 witness outputs exactly; all eight FP64 loss/original-gradient checks pass, with nonzero added-layer weight/bias gradient norms. The check takes6.96seconds and peaks at1.196GiB RSS. Extra gradients change the global clipping norm. No CUDA, optimizer-continuation, runtime or quality claim follows, and no deeper production run is admitted. A timestamp-call preparation error is preserved in v1; v2 fixes only preparation/version paths before arithmetic. The library now has283 notes.

Additional reservations are0.05GiB for the affinity-control analysis,0.02GiB for the NCE anchor diagnostic and0.02GiB shared by depth-feasibility preparation versions. Planned campaign storage is356.28GiB. The campaign ends2026-10-18T00:25:27Z, Saturday October17 at8:25PM America/New_York (EDT), or7:25PM fixed EST. Final5K remain sealed and no125M projection has begun.

## October17, 21:08 UTC: six NCE endpoints; depth qualification queued

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-curve-snapshot-2104-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-cuda-v1/`, `gsv:/home/enjalot/code/latent-basemap/experiments/openalex/identity_depth_training_v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-affine-blend-intent-v1/`

Six of eight NCE100K endpoints and all12 corresponding50K/100K checkpoints are scored and independently state-audited. The published partial curves reconstruct their means from saved per-query arrays and are visually reviewed. No completed endpoint reaches the current4M-support tight-recall point scores. The3D native-low endpoint has original/dense B15 of10.3813% /3.6360%, and native-high14.0053% /4.8760%. Native-high improves over direct native by4.2813 /1.5320percentage points at B15, but loses1.5200 /1.4053points at the widest budgets. Final234-contrast inference remains pending; no early selection or dose change occurs.

A new depth qualification is registered before its CPU updates or CUDA work. It fixes four m500 cases across native/Student kernels and2D/3D, with the same300K parents and eventual100K additional successful updates as matching smaller models. The2048-wide identity/ReLU insertion preserves original parameters and adds4,196,352. In all four CPU optimizer checks, insertion preserves every inherited Adam byte and CPU RNG; one discarded witness update advances original counters300000→300001 and new-layer/normalizer counters0→1. Added weight and bias parameters change finitely. CPU qualification takes3.0657seconds with1,048,059,904bytes peak RSS.

The CUDA controller is confirmed live and waiting for the actual existing GPU worker's PID/start-ticks to exit. It claims no GPU while waiting; unrelated CPU scoring is not a gate. It will require1026 exact FP32/FP16AMP initial outputs, raw-gradient and scalar-objective checks, full2M continuous4 versus2+disk2 equality in separate processes, and four measured256-update timings. All canary updates are discarded. The prior GPU fit must complete, both leases must be acquired, at least two hours of campaign time must remain to begin, and active qualification is capped at20minutes. No deeper production fit is admitted yet.

The drafted production code preserves the qualified step, sampler and objective. Four final maps would enter a144-contrast family against matching smaller m500 heads, direct native300K and4M-support affine, plus deep-kernel and architecture/kernel contrasts. It keeps the same training-only similarity alignment, cap5 and broad/cohort guards. Its separate timing gate requires the measured four-fit forecast plus20minutes for scoring before the original campaign end. Added parameters change the global clipping norm, so this is not a pure capacity effect. AST, scorer-first import resolution and all matched control paths pass. Production preparation has not run.

A separate CPU-only intent fixes six coordinate blends:5%,10% and20% movement from the retained4M affine maps toward the existing2M short-refined mode maps. The existing final cap5 is reapplied identically to references and development queries. The prior direct-native/native-mode blends at25%/50%/75% failed; those results remain intact. This proposal changes both parents and strengths, and makes no assumption that recall mixes linearly. Its108-contrast family and all gains/retention guards are fixed before any blend score. Implementation/execution is still pending; no new fit, nearest-neighbor lookup or GPU work is involved.

The depth canary reservation adds1.25GiB and the blend intent adds0.5GiB, bringing the plan to358.03GiB. A later depth production reservation would be separate. Actual free disk is about296GiB, above150GiB. The library remains283 notes. Final5K remain sealed; no125M projection has started. Original campaign finish remains October17,8:25PM EDT /7:25PM fixed EST.

## October 17, 21:27 UTC: fixed coordinate blends close without replacing 4M support

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-affine-blend-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-affine-blend-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-seven-endpoint-snapshot-v1.json`

The six preset affine/mode blends are complete and independently audited. Both parent maps bind the same native frame and reference/query IDs. Each reference and development query receives the identical FP64 interpolation, FP32 storage and final native-relative cap5. All parent bounds, every candidate row, independent scalar witnesses, both metric panels, all108 contrasts and100,000 bootstrap draws pass their arithmetic and provenance checks. These checks establish implementation validity; none of the six candidates passes the scientific screen. The four primary tight-recall point gains at20% mode weight stay below the required+0.5pp on at least one panel in each dimension, while intermediate-neighborhood losses also exceed the allowed bound. No new alpha or cap sweep is admitted.

| Dimension / mode weight | Tight change vs 4M, original / dense (pp) | Full screen |
| --- | --- | --- |
| 2D / 5% | +0.0347 / -0.0067 | Fail |
| 2D / 10% | +0.0613 / +0.1240 | Fail |
| 2D / 20% | +0.4440 / +0.3387 | Fail |
| 3D / 5% | +0.0547 / +0.1840 | Fail |
| 3D / 10% | +0.0013 / +0.4013 | Fail |
| 3D / 20% | +0.3520 / +0.8307 | Fail |

Worker analysis takes351.47s; monitored elapsed time is354.30s with peak RSS0.726GiB. The figure at `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-affine-blend-v1/figures-v1/comparison.png` is visually reviewed. This consumes the previously reserved0.5GiB, without a second reservation. The earlier native/mode-blend failures remain separate and preserved. An auxiliary post-exit review initially rejects a string path in its hash helper before writing any review; its observed exit1 and v1 source are preserved. The v2 helper normalizes paths and passes. Frozen scientific code, scores and bootstrap draws are unchanged.

Seven of eight NCE100K endpoints now have complete metric and immutable-checkpoint audits. The newly completed3D Student/low arm has original/dense B15 of8.7813% /3.1187%, below direct native and the retained4M maps. Its widest recovery is71.5747% /79.6000%, improving over the4M map by2.1720 /2.0787pp. This is a tight/broad tradeoff, not a promotion. The eighth fit and234-contrast family remain in flight; fixed100K doses and selection rules are unchanged. The saved21:04 curves still describe the earlier six-endpoint snapshot.

The final fit's observed rate varied while a separate CPU workload shared the host. Our new CPU-only controller and worker threads were lowered to nice10; no other process was modified. The actual fit receipt and depth qualification, rather than a fixed extrapolation, gate the next GPU work. The deeper network has passed CPU optimizer checks; its CUDA qualification is still queued on the live NCE GPU worker. Production remains unadmitted and must pass the measured fit-plus-evaluation time gate. GPU and CPU scoring queues remain independent.

The4M-support affine maps remain selected on reused development data. Library count is283; the index's stale secondary count is corrected. Planned storage remains358.03GiB, with295.23GiB free against the150GiB floor. Final5K stay sealed and no125M projection has started. The campaign cutoff remains2026-10-18T00:25:27Z: Saturday October17,8:25PM Eastern local time (EDT), or7:25PM fixed EST. Full-corpus projection is a later stage.

## October 17, 21:49 UTC: neural factorial closes; qualified depth comparison runs

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-training-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-final-figures-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-cuda-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-training-v2/`

All eight global-p100 NCE fits complete100K additional successful updates from the300K native parents. All16 immutable checkpoints,24 bounded/raw metric outputs and234 contrast definitions, means and saved intervals pass independent audits. The scorer explicitly replays all100,000 paired bootstrap draws. No candidate passes both practical controls; retain the4M-support affine maps. The3D Student/high arm does pass all gain, broader/cohort and movement requirements against direct native300K, but fails against4M support. Its tight recall is14.2960% /5.3160%, compared with the4M map's15.9627% /8.2360%.

| Final NCE arm | Original / dense tight recall | Passes full screen |
| --- | --- | --- |
| 2d-native-low | 6.0000% / 1.4400% | No |
| 2d-native-high | 8.6453% / 2.2560% | No |
| 2d-student-low | 4.3013% / 1.0400% | No |
| 2d-student-high | 8.0267% / 2.0333% | No |
| 3d-native-low | 10.3813% / 3.6360% | No |
| 3d-native-high | 14.0053% / 4.8760% | No |
| 3d-student-low | 8.7813% / 3.1187% | No |
| 3d-student-high | 14.2960% / 5.3160% | No |

Increasing the noise prior/weight from9.002442 to500 improves both tight means in every matched dimension/kernel comparison; all eight family-adjusted lower bounds are positive. The original/dense gains are2.6453 /0.8160pp for2D native,3.7253 /0.9933pp for2D Student,3.6240 /1.2400pp for3D native and5.5147 /2.1973pp for3D Student. Each comparison loses mean recovery at both widest budgets. The same Cartesian noise estimator is used in every arm; this changes objective weighting, not independent sample count. Kernel effects depend on dimension and noise weight. Student/high versus native/high loses0.6187pp of original-panel tight recall in2D, while3D gains0.2907pp there (interval crosses zero) and0.4400pp on the dense panel (positive family lower bound). These results do not justify a universal kernel ranking or an unchanged million-update extension.

The fixed actual-anchor diagnostic also completes. The best training-anchor B15 among these NCE heads is2.5911% in2D and7.0833% in3D, versus15.1823% /26.1068% for short t-SNE. The deficit therefore exists at fitted anchors; unseen placement alone cannot explain it. Different objectives, optimizers and distinct query cohorts prevent a pure capacity or causal generalization-gap conclusion. The diagnostic takes24.42s of active analysis. Final curves include every50K/100K endpoint and explicitly label the short-tSNE control's affine unseen placement. Both figures are visually reviewed; earlier snapshots are preserved.

The NCE controller takes5751.68s (95.86min), including concurrent evaluation. Its GPU stage takes5525.05s, including projection and CPU serialization; stage occupancy is not measured utilization. Whole-device peak is12.131GB. The separate post-exit review takes11.62s.

All four deeper-network CUDA qualifications pass in64.04s: initial outputs, original gradients and independent objective checks, exact4-versus2+disk2 state restoration, and full-input timing. The measured four-fit forecast is5620.27s (93.67min), including50% margin and600s overhead. Four fixed production arms add a2048-by-2048 identity/ReLU layer (4,196,352 parameters), keeping both dimensions and both kernels at m500 and100K additional updates. Original optimizer state is retained; adapter and normalizer counters start fresh. The144-contrast family uses native300K,4M affine and the matched smaller NCE arm. Added gradients enter global clipping, so this remains an architecture/optimization intervention.

The first production attempt exits before GPU use because its worker retains the old eight-case admission label. Its terminal record, source and errors are preserved; there are no checkpoints or maps. Recovery v2 changes that literal and output paths only; qualified scientific modules are byte-identical. An over-combined preparatory import smoke also fails before freezing; it is corrected to use the actual separate worker/scorer process imports. The real corrected worker preamble then executes through all admission, input and role checks without entering the GPU context. Production starts21:40:05UTC, and successful training updates are observed. Both shared GPU locks and independent CPU scoring remain in force. Original hard deadlines remain00:04:27UTC for fitting and00:24:27UTC for evaluation. The launch forecast plus20min evaluation reserve gives approximately23:33UTC (7:33 PMEDT); this is an estimate, not an extended deadline.

The failed and recovered depth attempts share one3GiB reservation, bringing planned storage to361.03GiB. Actual free space is293.67GiB against the150GiB floor. The literature library stays at283 notes; NCE/kernel/parametric-tSNE/Net2Net entries now distinguish these local results from paper findings. Final5K remain sealed and no125M projection begins. The campaign remains active through2026-10-18T00:25:27Z,8:25PM EDT /7:25PM fixed EST.

## October 17, 22:12 UTC: qualified fixed-anchor placement from the retained 4M map

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-tsne-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-tsne-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/depth-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-2212-snapshot-v1.json`

The earlier partial-tSNE failure used291,556 PCA-initialized anchors, mode insertion, p5 conditional affinities and exaggeration1.5. A separately registered follow-up starts from the retained4M-affine map, holds the short-refined4M anchors fixed, and uses the same first30 cosine-softmax weights (temperature0.05) as affine placement. This changes support, starting positions and conditional objective relative to the older negative; it is not a single-factor causal ablation. The official [partial-embedding API](https://opentsne.readthedocs.io/en/stable/api/index.html#opentsne.PartialTSNEEmbedding) supports fixed-reference placement and cautions against automatic learning rates for added points.

Each of the2,005,000 reference/development rows follows the same independent insertion rule; there are no new-point interactions or anchor updates. The fixed settings are learning rate0.1, momentum0.8, exaggeration1, dof1, gradient-norm cap0.25 and no step cap. Two-dimensional forces use FFT interpolation with its standard domain restriction;3D uses Barnes–Hut theta0.5. The prospective endpoints are10 and50 completed updates in each dimension. Export inverts the exact parent center, scale and interpolation-grid shift, storesFP32, and applies the existing native-relative cap5. Four candidates versus native300K and4M affine form72 contrasts with100,000 paired draws, seed2026101838. Both tight gains, broader recovery, continuity, cohort macros and movement must pass the registered screen.

Qualification completes in346.16 monitored seconds with3.824GiB peak RSS. Independent scalar conditional-force checks match within1.90e-16; finite differences match twice the native force within1.34e-9. Both dimensions pass full4M frame inversion, unchanged-reference hashes, batch/permutation equivalence and exact coordinate/gain/momentum continuation across separate processes. The installed compiled routines require writable array buffers; a pre-freeze toy check catches read-only rejection, and copy-on-write mappings preserve all stored affinity hashes. The full2,005,000-row two-update probes, including final objective evaluation, take2.7449s in2D and110.5099s in3D. Their conservative forecast is5763.40s including50% margin,20min scoring and5min wrap. These are local checks and timing observations, not quality results or125M deployment benchmarks.

Production starts22:11:10UTC on four CPU threads at nice10, with GPU use disabled. Its launch forecast reaches23:47:14UTC (7:47PM EDT), within the unchanged00:24:27UTC study deadline and00:25:27UTC campaign cutoff. The first2D10-step checkpoint is observed. Qualification updates are discarded. The new study shares one4GiB allocation across qualification and production.

The two2D deeper-model primary endpoints are also scored and checkpoint-audited. Native-kernel tight recall is8.4520% /2.1053%; Student-kernel tight recall is7.8200% /1.9733% on the original/dense panels. Relative to their matched smaller heads, the changes are−0.1933 /−0.1507pp and−0.2067 /−0.0600pp. The fixed four-model144-contrast family remains pending. A new0.02GiB descriptive diagnostic reuses the same512 training queries,512 unseen papers and1,999,488 training references as the prior head diagnostic. Its first two results have lower actual-anchor tight recall but slightly higher unseen recall than matched smaller heads. These raw-head diagnostics use a different reference population from the bounded main panel and do not support a causal generalization-gap or pure capacity conclusion. All four depth cases remain included.

Planned storage is365.05GiB; actual free disk at the linked snapshot is291.48GiB, above150GiB. The4M-affine maps remain selected. Final5K remain sealed;125M projection stays outside this campaign. The prepared final depth renderer waits for both completed study and diagnostic, then requires visual inspection.

## October 17, 22:28 UTC: added depth closes; matched NCE-weight continuation registered

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-training-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/depth-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/depth-final-figures-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-intent-v1/intent.json`

All four deeper heads complete100K additional successful updates. Their eight immutable50K/100K checkpoint audits, geometry, metric witnesses, all144 contrasts,12 control screens and100,000 paired bootstrap draws pass their numerical checks. No arm passes against all three controls: native300K,4M affine and the matching smaller NCE head. The3D Student deeper arm passes native300K alone, but remains below4M and fails the required incremental gain over its smaller match. Retain the4M-affine maps.

| Deeper endpoint | Original / dense B15 | Change vs smaller parent (pp) | Full screen |
| --- | --- | --- | --- |
| 2d-native-high-depth | 8.4520% / 2.1053% | -0.1933 / -0.1507 | No |
| 2d-student-high-depth | 7.8200% / 1.9733% | -0.2067 / -0.0600 | No |
| 3d-native-high-depth | 13.9200% / 5.0827% | -0.0853 / +0.2067 | No |
| 3d-student-high-depth | 14.1160% / 5.2320% | -0.1800 / -0.0840 | No |

Actual-anchor/unseen diagnostics also finish: training B15 is2.1484%,2.1875%,6.2109%,6.9401% in the table order, and unseen B15 is2.5391%,2.3047%,5.3906%,5.4818%. Relative to matched smaller heads, three fitted-anchor means fall and one rises slightly; three unseen means rise and one falls. The fitted-coordinate deficit versus shorttSNE persists. Different query cohorts and the effect of added gradients on global clipping preclude a causal generalization-gap or pure capacity conclusion. The diagnostic uses9.41s of active CPU analysis. Both final validation and actual-anchor figures are rendered and visually checked.

Monitored depth production takes2719.26s (45.32min). Its GPU stage takes2595.70s, including projection and CPU serialization; utilization is not measured by this duration. Observed whole-device peak is12.158GB. The fitter exits22:23:29UTC, followed by completed scoring and family analysis at22:25:25UTC. All associated controller, fitter, scorer and diagnostic PIDs have actually exited. Earlier pre-GPU failures and their original deadlines remain preserved.

A final3GiB NCE continuation intent is registered before new continuation quality or qualification. Its adaptively chosen parents are2D native/high and3D Student/high at100K NCE updates. Each has two fixed branches: another100K at m500, or a log-linear reduction from500 to9.002442 over50K updates followed by50K at the low weight. The negative sample count, positive affinities, kernels and learning rates stay fixed. Model, optimizer, learned normalizer, AMPscaler and every RNG/counter must resume intact. The constant branch controls for extra dose; this noise-weight schedule differs from the earlier cosine learning-rate anneal. Both selected parents still gain tight recall between50K and100K, while widest recovery declines, motivating the paired schedule test rather than an assumption that more training will solve the gap.

The new primary endpoint is200K NCE updates, corresponding to500K total updates on original model parameters;150K is descriptive. Four candidates, three controls and a within-dimension schedule contrast produce126 metrics, with100,000 paired bootstrap draws. Production is not yet admitted: source-state rebinding, schedule/first-step parity, matched sample draws, full-input fresh-process restart and timing gates are still required. The forecast must include50% fit margin,600s overhead and20min evaluation within the unchanged00:04:27UTC fit and00:24:27UTC study deadlines. No unchanged extension toward1M is newly authorized by this intent.

The fixed-anchor placement study remains active onCPU, with both2D endpoints saved and3D underway. Prepared consolidated figures will include both audited provider2D reference panels: original tight/widest15.1160% /56.6707%, dense10.3067% /64.4653%. There is no3D provider baseline, and its training membership is unknown. Campaign artifacts currently occupy roughly201GiB physically; their source data and older studies are outside that directory. Planned storage is368.05GiB and current free space is290.59GiB against150GiB. Final5K remain sealed; campaign cutoff stays8:25PM EDT /7:25PM fixed EST.


## 2026-10-17, 22:40 UTC — final NCE continuation qualifies and starts

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-tsne-v1/`.

All four full-input continuation checks pass in 48.04s. Provenance rebinding preserves the complete scientific state; the first loss, all model/normalizer gradients and resulting state exactly match the parent implementation. Each schedule passes four continuous updates versus two plus a fresh-process two, and paired schedules use identical sampled roles. Boundary and intermediate noise weights match the registered formula. Actual CUDA timing is 4.66–5.45ms per successful update with the complete2M feature/graph/CDF tensors resident. These qualification updates are discarded.

Four100K production continuations start at22:38:46UTC (6:38PM EDT). The measured raw training forecast is33.36min;50% margin plus600s overhead gives60.03min. Another20min is reserved for evaluation, giving a conservative completion around23:58UTC (7:59PM EDT). The fit cutoff stays00:04:27UTC and the study cutoff00:24:27UTC. Model Adam steps continue400K→500K and NCE/normalizer steps100K→200K; this does not revive the unchanged1M branch. Separate GPU and CPU workers are live.

The best validated maps remain the4M-support affine placements in both dimensions. The independent fixed-anchor t-SNE placement worker is at3D 45/50, with both2D milestones already saved; its final quality decision remains pending. The current storage allowance remains368.05GiB, with289.88GiB free. Full125M projection is not started and final5K stay sealed. The24-hour campaign target is still October17,8:25PM EDT /7:25PM fixed EST.


## 2026-10-17, 22:56 UTC — conditional placement closes most of the2D provider gap

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-tsne-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-final-figures-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-dose-extension-v1/`.

Fixed-anchor partial t-SNE from the4M-affine start completes in1,920.83s (32.01min). All four coordinate states, geometry exports, source bindings, per-query score reductions,72 contrasts and eight control screens pass independent post-exit review. All100,000 bootstrap draws were explicitly replayed by the frozen scorer, and the independent review reconstructs every contrast column and saved interval. Both actual controller and worker processes have exited. The validation figure is rendered and visually inspected.

| Fixed endpoint | Original / dense B15 | Gain over4M affine (pp) | Full screen |
| --- | --- | --- | --- |
| 2D10 | 11.6040% / 5.1867% | +1.3880 / +1.3347 | Pass |
| 2D50 | 14.5813% / 8.6907% | +4.3653 / +4.8387 | Pass; selected |
| 3D10 | 17.9133% / 12.2013% | +1.9507 / +3.9653 | Pass; selected |
| 3D50 | 21.2120% / 17.4440% | +5.2493 / +9.2080 | Fails broader/cohort retention versus4M |

The selected2D50 map loses only0.2027/0.1480 percentage points of widest original/dense recall versus4M affine; selected3D10 loses0.1507/0.0320. All intermediate recall, continuity, cohort and native-relative movement guards also pass. The exploratory choice takes the highest dense B15 among passing registered endpoints in each dimension. These replace4M-affine as the selected development maps;4M remains their fixed anchor support and starting placement.

Against the supplied2D map's15.1160%/10.3067% tight recall, the remaining differences are0.5347/1.6160 points. Relative to4M affine, this closes89.09%/74.96% of the observed tight-neighbor gap. Provider fitting membership is unknown, so this is an external descriptive comparison, not controlled generalization superiority. The selected maps still preserve much stronger broad recall on these reference panels. Final5K remain sealed.

A fixed dose extension is now qualified and running: resume the complete2D50 coordinate/gain/momentum state to100/150 steps and3D10 to20/30. The actual full2,005,000-row parents reproduce their saved maps, and four uninterrupted updates match two plus a fresh-process two exactly in both dimensions. Fixed anchors, conditional affinities and optimization settings stay unchanged. Four endpoints are compared with native300K,4M affine and their matched prior partial map in a108-contrast family with100,000 draws. The primary gain and retention thresholds are fixed before new quality.

Measured four-step timing forecasts12.85min of additional fitting. With50% margin,600s overhead,20min evaluation and5min wrap, the conservative bound is54.27min, ending2026-10-17T23:50:21.549101+00:00. Production starts2026-10-17T22:56:05.153172+00:00; the fit deadline remains00:04:27UTC, study deadline00:24:27UTC and campaign deadline8:25PM EDT /7:25PM fixed EST. The separate four-case NCE continuation continues; its fixed controls remain unchanged even though the selected map has improved. Planned storage is370.05GiB; free space is288.66GiB against150GiB. Full125M projection is still pending.


## 2026-10-17, 23:13 UTC — 2D placement reaches the supplied-map tight scores

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-dose-extension-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-extension-final-figures-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/placement-throughput-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/selected-map-overview-v1/`.

The fixed placement extension finishes in 866.34 seconds. All four saved states, 108 paired contrasts, 12 control screens and process exits pass independent review. The selected development maps are now 2D100 and the retained 3D10. The 2D150 endpoint fails the cohort guard versus 4M affine (worst macro loss 1.0214 percentage points); 3D20/30 fail broader retention against 4M. These fixed endpoint results do not justify extending the same dose further. The curve and both qualitative map-overview figures have been visually inspected.

| Selected map | Tight recovery, original / dense | Widest recovery, original / dense |
| --- | --- | --- |
| 2D100 | 16.3027% / 10.4120% | 66.8893% / 74.8733% |
| 3D10 | 17.9133% / 12.2013% | 69.2520% / 77.4893% |
| Supplied 2D map | 15.1160% / 10.3067% | 56.6707% / 64.4653% |

The selected 2D means are descriptively above the supplied map by 1.1867 / 0.1053 percentage points. The dense difference is small. These are reused development queries, and provider fitting membership is unknown; no untouched confirmation or cross-method significance is claimed. All registered native/4M/prior-placement retention and movement checks pass 2D100. The widest losses versus 4M affine are 0.3400 / 0.2627 points. There is no supplied 3D comparator.

Three of four neural continuation fits have finished; the final 3D annealed case is at 191,000 cumulative NCE updates as of 2026-10-17T23:13:03.004551+00:00. Its fixed final family remains pending. A performance-only CPU study starts at 2026-10-17T23:11:23.951004+00:00 using the selected states: four fresh processes with thread counts 4,8,8,4, each timing five discarded updates. Admission assumes no thread speedup and forecasts completion at 2026-10-17T23:34:17.465608+00:00. It does not change selected maps or recompute quality. The 1 GiB allowance brings planned storage to 371.05 GiB; actual free disk is 286.90 GiB against the 150 GiB floor.

The campaign deadline remains October 17, 8:25 PM Eastern daylight time / 7:25 PM fixed EST. Final 5K remain sealed. The 125,130,657-row projection remains a subsequent phase, with full-corpus wall time not yet measured.


## 2026-10-17, 23:47 UTC — late experiments close; fresh-query replay corrected

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-midpoint-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/placement-throughput-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-v2/`.

The fixed midpoint study completes in252.17s; all54 contrasts, six control screens, state/map hashes and process exits pass independent review. Neither endpoint changes selection. 2D125 gains only0.4560/0.3973 percentage points of original/dense B15 over2D100, below the required0.5 in both. 3D15 gains0.7240/1.2320 points over3D10 but loses0.5200 points of original B250 versus4M-affine, exceeding the0.5 retention limit. No further dose subdivision is admitted. Retain2D100/3D10, with tight recovery16.3027%/10.4120% and17.9133%/12.2013% respectively.

All four fixed neural continuations also finish and are independently audited. Their37.02-minute whole-study elapsed time includes a35.04-minute GPU stage, which includes projection and serialization and is not a utilization measurement. Both constant-weight and annealed200K NCE endpoints fail the joint native/4M/parent screen in both dimensions. Constant-weight extra dose improves tight means slightly; annealing recovers broad metrics while losing tight recovery. Model parameters reach500K cumulative updates. This does not reopen unchanged training to1M; its separate400K marginal test remains negative.

The4/8/8/4 CPU benchmark completes in612.36s. All coordinate, gain, momentum and exported FP32 arrays match exactly for five extra updates from the selected states. Median eight-thread speedup is1.2676x in2D and1.4995x in3D. Linear selected-dose optimization-only extrapolation to125,130,657 rows is7.05h serial at4threads or4.84h at8threads. This excludes source downloads, NN construction/search, native inference, affine initialization, frame setup, state I/O, export, titles and validation. The full selected dose at8threads and anchor-member policy remain unqualified. These are not complete delivery ETAs. Two timings per thread count do not define a confidence interval.

The consolidated frontier contains56 endpoints from14 audited families. Every plotted vector and the cost report's source hashes/arithmetic pass an independent overview review. Actual midpoint, NCE continuation and corrected frontier PNGs have been inspected. The supplied2D atlas remains a descriptive external comparator: its fitting membership is unknown. Reused development scores are not independent confirmation.

A separate5K query replication was registered before choosing IDs or viewing scores. Queries are sampled from the qualified pool after the first15M positions and exclude stored training/research roles; the same250K/2M reference coordinates are retained. The original attempt stops before quality because CPU native inference does not bit-match the saved GPU evaluator. A preserved successor restores the original GPU FP32/16384-row procedure and passes all16,384 old reference rows exactly in both dimensions. No parity tolerance, query identities, model, anchors, score or selection rule changes. Placement replay and subsequent production remain gated. The revised forecast uses the measured index-build portion of the earlier program, excluding its unnecessary4M graph/2M query searches; it reserves15min for fitting and8min for scoring, plus2min qualification, within the original deadlines. Both attempts share the original2GiB allowance. No fresh-query quality is available at this update.

The campaign remains active until October17,8:25PM EDT /7:25PM fixed EST. Final5K stay sealed and full125M projection remains a subsequent phase. Planned campaign storage is374.05GiB; approximately286GiB are free against the150GiB floor. The fixed maps and complete frozen artifacts remain available for handoff.


## 2026-10-18, 00:00 UTC — fixed maps replicate on 5,000 fresh queries

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-v4/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-figures-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/production-handoff-v2.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-cost-summary-v2.json`.

The fixed 2D100/3D10 placement recipe passes all four native/4M control screens on 5,000 newly sampled query identities. All 45 paired contrasts, nine metrics, cohort reductions, source bindings, map exports and actual process exits pass independent post-completion review. The scorer explicitly replays all 100,000 bootstrap draws. Neither parameters nor selected maps change from these scores. The separately reserved final 5K remain sealed. These queries come from the qualified unused pool tail with training/research roles excluded; their source embeddings may have been seen by earlier unsupervised clustering.

| Fixed map | Tight recovery: original / dense | Widest recovery: original / dense |
| --- | --- | --- |
| Native 2D300K | 5.7907% / 1.4187% | 66.9267% / 74.7440% |
| 4M-affine 2D | 9.9200% / 3.7467% | 67.1893% / 75.1773% |
| Selected 2D100 | 15.8227% / 10.1533% | 66.7533% / 74.8640% |
| Supplied 2D atlas | 14.9093% / 10.0013% | 56.6320% / 64.4547% |
| Native 3D300K | 9.3373% / 3.0600% | 67.7667% / 75.2293% |
| 4M-affine 3D | 15.5600% / 8.0853% | 69.1680% / 76.7880% |
| Selected 3D10 | 17.5200% / 11.7760% | 69.0733% / 76.7307% |

Against 4M-affine, selected tight gains are 5.9027/6.4067 percentage points in 2D and 1.9600/3.6907 in 3D; all family-adjusted lower bounds are positive. Broader, continuity, cohort and movement guards pass. The 2D original widest loss versus affine is 0.4360 points, within the fixed 0.5-point guard but with limited margin. The external provider differences are +0.9133/+0.1520 tight points; simultaneous intervals are [0.1893,1.6387] and [-0.5212,0.8459]. Dense tight superiority is unresolved. Provider fitting membership remains unknown, and these fixed-reference measurements do not establish full125M retrieval quality.

The preserved recovery chain contains a failed CPU-versus-GPU exact replay, a neighbor-worker interpreter error, and a whole-program admission refusal. GPU native inference now matches all16,384 original reference rows exactly; both affine and selected placements replay old witnesses exactly. No tolerance or scientific threshold was relaxed. The separate fixed source-search stage was prospectively admitted for timing/qualification and finishes in70.05s, with mean strict source-k30 recall99.8112%, p10=100%, peak GPU27.199GB and host RSS44.008GB. Once it finishes, the measured remaining-stage forecast permits separate production admission under the original deadlines. Ground truth, fresh placement and scoring finish in210.14s. All failures and admission records are preserved; all attempts share the original2GiB allowance.

The final fresh-query figure is rendered and visually inspected. The production handoff pins the replicated recipe, all six original 2M/4M/12M by2D/3D model hashes, canonical125,130,657-row membership, title-only preview policy and existing external-search client. The selected coordinate pair needs2.331GiB. A full FP16 embedding cache needs179.001GiB and does not fit above the150GiB free-space floor; bounded streaming is required. Optimization-only125M estimates remain4.84h at8threads or7.05h at4threads, excluding acquisition, NN lookup, initialization, state/export I/O and package delivery. Full selected-dose8thread execution and anchor-member treatment still require qualification.

All experimental jobs in this late queue have exited and the GPU is released. The campaign stays active for final review through October17,8:25PM EDT /7:25PM fixed EST. Full125M projection and the Latent Craft dataset package are subsequent work; they are not reported complete.


## 2026-10-18, 00:13 UTC — original campaign requirements checked before cutoff

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-preclose-audit-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-closeout-report-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-attempt-ledger-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-final-400k-figures-v2/`.

The preclose audit checks334 evidence files against the original scope and recorded user steering. Both initial p30 t-SNE fits use exactly the same291,556 training-prefix anchors, disjoint from evaluation, and finish2250 iterations with all750/1250/2250 milestones scored. Both unchanged neural paths reach400K successful updates with all immutable model/checkpoint/projection hashes retained. The recorded02:59UTC amendment made1M conditional after the user's question about experimental breadth; the final100K marginal decision closes that unchanged branch. Literal1M training was not completed and is not claimed. Its remaining cost estimate is5.83h raw fitting for both dimensions or7.16h with the recorded margin.

The original live dose chart stopped at300K. A separate final figure now includes15K–400K without rewriting that history, and draws the supplied2D comparison only in2D panels. Its means are checked against saved per-query scores and the audited400K summary. Actual PNG inspection caught crowded endpoint labels; a preserved successor fixes them and shares y limits per budget. The final figure is visually reviewed.

All160 stored OpenAlex GPU-watch records are closed, with largest sampled whole-device allocation27.199GB and lowest recorded free disk306.878GB. These include earlier preparation and are sampled guard records, not proof of continuous utilization. The current free-space floor passes. Relevant literature notes are present and indexed; the library contains283 notes.

The original priority controller, primary scoring watcher, density scorer, cohort watcher and overview watcher are still live, confirmed byPID/start-tick identities. They retain their original cutoff and no fitting work remains in their queues. Earlier statements that experiment jobs had finished refer to fits/evaluations; these monitoring processes have not yet exited. The final goal remains active until the24-hour window ends and their actual exits are verified. No new quality tuning follows the successful fresh-query replication.


## 2026-10-18, 00:26 UTC — 24-hour OpenAlex campaign complete

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-closeout-report-v2.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-completion-audit-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-monitor-closure-v1.json`.

The original window ended at 00:25:27 UTC (October 17, 8:25 p.m. EDT / 7:25 p.m. fixed EST). All five original monitoring processes have now exited, verified by their PID/start-time identities. The final 334-file audit passes, the OpenAlex GPU claim is released, and 285.35 GiB remains free against a 150 GiB floor. Failed attempts and successful successors remain separate in the attempt ledger. The full campaign wall time is 24 hours; overlapping phase durations are not added together as elapsed time.

Retain the 2M-trained 300K heads with 4M short-refined support and bounded conditional placement (2D 100 / 3D 10 updates). Fixed fresh-query tight recovery is 15.8227% / 10.1533% in 2D and 17.5200% / 11.7760% in 3D on the original/dense reference panels. All four native/affine practical screens pass. The supplied 2D atlas scores 14.9093% / 10.0013%; the dense difference is unresolved, and its fitting membership is unknown. No quality tuning follows replication. Reserved final tests remain sealed.

The unchanged neural trajectories finish at 400K successful updates. Their final 100K gives no resolved incremental tight gain, and 3D fails retention. The recorded conditional continuation decision does not justify another 600K unchanged updates; literal 1M was not completed. Same-anchor t-SNE and the subsequent 2M/4M support studies, matched 12M comparison, objective changes, deeper heads, local windows and placement alternatives are completed and reviewed. Negative findings and relevant primary papers are retained in the library.

Full 125M projection, shared titles-only pages, representative cluster labels and search-to-map integration remain next-phase work. The selected pair needs 2.33 GiB; full embeddings must stream. The measured 4.84–7.05-hour optimization-only estimate excludes acquisition, source NN search, initialization, export and package delivery. It is not an end-to-end ETA. The complete 8-thread path and anchor-member policy remain unqualified.
