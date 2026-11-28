# Fresh uniform-negative 2M3D readiness review

2026-09-13. CPU scoping only; no card allocation, implementation, GPU work, or release. Card084 and root scorers remain frozen. Runner: 01a09ad8-aec2-73c1-b615-ec89835b1c01. Root owns final design, gates, accounting and release.

## Finding

**No matched fresh DINO 2M3D uniform-negative versus ranked-negative comparison was found in the inspected card protocols, admission/model manifests and earlier research logs.** There are fresh ranked 2M3D controls, strong matched *continuation* comparisons, and an earlier ranked/uniform 2D comparison. These are different questions. This is a scoped archival finding, not proof that no unindexed run exists.

A useful next experiment can separate (a) a practical uniform recipe trained from random initialization from (b) the benefit of switching an already ranked-trained head to uniform finishing. The smallest complete design needs one new 400K fresh uniform head and one 60K uniform finishing stage; historical controls can be reused only after explicit runtime/provenance compatibility review. A 60K fresh low-LR arm is not a matched substitute for 400K fresh training.

## Existing controls and duplicates

| Evidence | Initialization, support and dose | What it establishes / why it is not the missing comparison |
|---|---|---|
| [018](card018-scale-2m.md) | Fresh shared Card015 3D initialization; DINO1536, 2M; ordinary and full local-radius heads; 400K successful updates each, LR .001, seed42, B16384, positive fraction .1, ranked W500K | Matched radius ablation, both ranked. Full scaling failed continuity/sparse guards. |
| [023](card023-half-scale-2m.md) | Same **untrained** initialization, 2M/400K/.001; half-strength radii; ranked W500K; reuses018 ordinary control | Fresh half-radius ranked control. Does not start from trained018. This endpoint becomes the historically ranked parent of073 and075–083. |
| [033](card033-scale4m-conditional.md) | Fresh same initialization, 4M/800K/.001; ordinary versus half radii; ranked W1M | Scale/radius test, not uniform. Subsequent fresh-query037 confirmation is not fresh training. |
| [069](card069-protocol.md), 070 | 300K; 60K continuations of trained065 3D or compressed067 8D; ranked W75K;070 changes finishing LR | Initialization/compression or LR comparisons; neither supplies the missing fresh uniform control. |
| [073](card073-protocol.md), [075](card075-protocol.md) | Same trained023 parent, 2M, additional60K, fresh optimizer;073 gentle ranked versus075 uniform, both LR1e-4 | Exact practical **continuation-policy** comparison.075 AUC gain .01705, CI [.01463,.01948], guards passed. Uniform also changes base negative weight .5946035575→1 and rank-refresh RNG consumption. |
| 076 | 4M, trained033 parent,40K uniform continuation versus053 unchanged-half ranked continuation | Different scale and history; failed parent radius retention. |
| [077](card077-result.md), [078](card078-result.md) | New query confirmation / full103.8M reference evaluation of existing heads | No new training. Full-reference B250 uniform-minus-ranked .00319, CI [-.00311,.00911]; broad-scale superiority not established. |
| [079/080](card080-protocol.md) | Same023 parent and60K finishing; ranked/uniform × base weight .59460/1 | Completed sampling/weight factorial; do not repeat it as a novel sampler ablation.079 loses sparse retention;080 shows a weight-only explanation is insufficient. Still continuation evidence. |
| [081](card081-protocol.md) | Same023 parent,60K; degree, source-shuffled and new inverse-CDF uniform sampler | Matched noise-distribution comparison; no primary degree benefit.081 uniform and075 uniform have different sampler implementations/RNG and are not interchangeable exact controls. |
| 082/083 | Same023 parent,60K; band/cap removals against081 uniform | Completed repulsion-component ablations; primary .005 benefit gates not met.083 complete/audited: do not repeat or edit. |
| 084 | Same023 parent,60K, extra-attraction families | Ongoing released continuation experiment. Cannot supply fresh-training evidence regardless of outcome. |
| [024](card024-contrastive-normalization.md), [034](card034-grouped-relative-objective.md) | Fresh300K **2D**,60K; uniform noise objective-family controls, simplified recipe;034 changes grouping | Useful fresh uniform examples, not matched ranked/uniform full-recipe2M3D. Do not rerun their normalization/grouping question. |

Fresh3D cards015/038/049/055/065 inspected in the admission inventory use ranked negatives; their scale, architecture or embedding-space changes do not fill the gap. “Uniform” in012 replay refresh,017 support selection, or positive-edge sampling metadata is not evidence of uniform *negative* training. A fresh optimizer, fresh query panel, or fresh process does not imply fresh model weights.

### Earlier evidence that must not be erased

The [August25 champion-transfer log](/home/enjalot/code/latent-labs/logs/process/2026-08-25_champion-transfer.md) reports MiniLM6.25M `norank` FFR .484831 versus fraction-scaled `rank25` .498068, while fixed W500K gave .4145. The [rank25 summary](/data/latent-basemap/sandbox/6250k-knobs/umap-md000-x4bs16k-winner-rank25/summary.json) and [norank summary](/data/latent-basemap/sandbox/6250k-knobs/umap-md000-x4bs16k-winner-norank/summary.json) explicitly identify **2D**, seed42, 1,020,568 horizon updates, same MiniLM substrate/fuzzy graph, B16384 and dose×4. Walls were18,106.9/16,408.8s. These sandbox summaries are not a sealed successful-step/resume audit or a shared-initial-state proof; they nevertheless establish that ranked versus no-rank was investigated previously. They do not establish the answer for fixed15 DINO2M3D with half-radius scaling.

The older round0265/0266 uniform DeviceEdgeSampler receipts discussed in [basemap topic logs](/home/enjalot/code/latent-labs/logs/topics/basemap.md) concern dated calibration/host-int8 fidelity and have documented provenance/gate limitations; the word “uniform” alone does not make them a matched fresh3D ranked-policy experiment. Round numbers are not Card numbers.

## Exact reusable 2M provenance

Sources: [018 data manifest](card018-data-manifest.json), [023 admission](/data/latent-basemap/sandbox/card023-train/admission-actual3d.json), [023 model manifest](/data/latent-basemap/sandbox/card023-train/manifest-actual3d.json), [015 initialization receipt](card015-init.json).

- Naturally weighted 2M draw: laion1,020,427; coyo421,074; commoncatalog242,053; megalith183,728; cc12m132,718. Fixed stored DINO1536 features, unchanged train/query/reference exclusions.
- Feature SHA256 `6e6894c2135057c89fe2ece3949c91845e6a5d3c076b51057dc88ffdee5a49be`; row-ID SHA256 `f067f3a844c389c81cb37e44aa30080c565c82acce80850dfc4964bb8ba4eb3a`.
- Directed binary fixed15 graph,30M edges, SHA256 `baba0034683490b7a092957709dbd3868e39a9f3a9232467c4f62304ef73b059`. Do not substitute the older fuzzy graph. Reused historical kNN was audited; its historical TF32 setting was not reconstructed, so do not overclaim original graph provenance.
- Half-strength radius artifact SHA256 `f72fa64da7e6f3a8faa9edac9f69d6c798caae61acc642e1e16084e0e8ec7cca`.
- Shared3D initialization named state digest `5544a31160054bcc`, full initialization-file SHA256 `3995f1dd65a6c427b32a2903794c27de365469e40d5381abdfbd1f78f952540b`; pre-fit parameter digest `b261492f84aa24bd`. File hashes and state digests are different identities.
- [Card010 initialization code](/data/latent-basemap/sandbox/overseer-codex/card010-fixed12-code/experiments/sandbox/run_card010_arm.py) explicitly discards loaded champion weights (`model=None`) and initializes anew. [Card015 builder](/data/latent-basemap/sandbox/card015-code/experiments/sandbox/build_card015_init.py) copies that untrained2D hidden state/first two output rows and adds a fresh third row. “Champion config” here is not pretrained-weight transfer.
- Trained023 endpoint SHA256 `cde4a26b385eea214270aca80633e49a54a9d90efa25bf282562b52f016bd6b9`; runtime commit `c37eef8fa43a2fe0ea29d1fa8b5e2d61e4be7569`. It completed400,000 successful updates in400,169 attempts (169 AMP skips). Architecture:1536 input,2048 residual bottleneck,3D output.

These identities are transcribed from existing receipts, not a newly recomputed multi-GB artifact audit.

## Smallest informative prospective design

Use notation R/U for the **whole historical practical policy**: R has W=.25N and its inherited base weight .5946035575013605; U uses legacy075 nonself uniform negatives and base weight1. Both retain band weight1 and tanh cap4, half radii, positive sampling, architecture and other optimizer settings. This intentionally asks which recipe works from initialization, not a pure sampler-only causal question.

1. **New U400:** exact023 untrained initialization and data;400K successful positive-LR updates at constant .001, seed42, matched optimizer/AMP/clip/checkpoint policy. Compare endpoint with existing R400=023. No LR/dose sweep, extra attraction, degree noise or removal of inherited components.
2. **New U400→U60:** save the400K endpoint and start a separate60K finishing stage at1e-4 with the same optimizer reset and legacy sampler contract as075. Compare with existing R400→U60=075. Both now have460K total updates and the same finishing schedule; the difference is their first400K policy history.
3. Existing R400→R60=073 gentle remains a practical reference. A fourth new U400→R60 cell is **not initially necessary**; it would be required to estimate a complete history×finishing-policy interaction. No such allocation is proposed now.

The first contrast answers fresh practical training; the second tests whether the uniform-finishing result depends on ranked pretraining. A U400 versus075 comparison alone confounds total dose and LR schedule. Saving endpoints without the explicit60K stage cannot answer the second question.

**Historical-control reuse is conditional.** Before implementation/release, compare023 and075 loaded source, defaults, reduction, AdamW/weight decay, AMP/scaler, successful-step semantics, random initialization and data identities. Establish ranked off-path compatibility and full-state resume in the proposed isolated trainer. If this cannot be established, do not label a current U run versus old R a matched runtime experiment: root must either authorize a new matched R400 and R400→U60 sequence, or retain an explicitly historical/descriptive comparison. Matching seed42 does not force identical random streams after rank refreshes, and numerical bitwise equality across policies is not expected.

Choosing081's conditional inverse-CDF uniform implementation instead is a legitimate different practical recipe, but requires an explicit revised control plan; do not quietly swap075 and081. Do not import084 attraction or tune the fresh recipe using its result.

## Full prospective cost, including preparation

No capacity is reserved by this review. Historical costs are evidence; estimates below are planning ranges, not measured admission or a launch cap.

| Component | Evidence / proposed accounting |
|---|---|
| Existing fixed2M graph and features | Incremental GPU graph construction **0** if exact sealed artifacts are reused.018 CPU preparation recorded18.913s. Budget120–300s CPU for current identity/config validation and staging, plus actual elapsed time; avoid repeating expensive exhaustive audits without a discrepancy. |
| Fresh400K production |023 training wall6609.4s, arm ledger6621.35s.075 measured per-step .0180876s implies7235.0s for400K before overhead; a conservative .020s/update gives8000s. Plan6600–8000s training plus700s for setup, epoch/step saves, endpoint projection and slack:7300–8700s. This extrapolation from finishing cannot replace a fresh-head measured preflight. |
| Device canaries and measured preflight | Reserve200–400 GPU seconds for identity/resume and full2M throughput before production; count all actual occupancy, failures and controller time. Must include epoch transitions/checkpoint cost rather than only short fits. |
| Uniform60K finishing |075 complete-arm estimate1184.35s and total actual card about1095.68s; use1200–1400s planning reserve including stage setup/checkpoints. |
| Controller/retry contingency | Additional100–300 GPU seconds; no unbounded retries. |
| **Minimal two-stage incremental total** | **8800–10,800 GPU seconds (2.44–3.00h)** including the above device preparation, production, finish and controller ranges; CPU preparation/scoring separate. No new graph search. |
| If historical controls cannot be reused | Add matched R400 plus R400→U60 and their measured validation: roughly another8500–10,500s, total17,300–21,300s (4.81–5.92h). Root must separately assess whether this remains worthwhile. |
| If the graph must be rebuilt |033 charged1330.798s for exact4M graph construction, within total27,963.587s. N² scaling gives roughly333s at2M **only as an unvalidated compute proxy**; I/O/normalization/blocking can differ. Add a separately measured graph/prep allowance, not zero; do not use this proxy as an admission certificate. Rebuilding is unnecessary for the proposed fixed-data question. |
| Scoring | Root-owned CPU panels/audit: separately reserve wall time, memory and deadline margin after training. Reuse existing reference/truth artifacts. Full103.8M reprojection or new truth construction is outside the minimal design and must be costed separately if requested. |

Historical comparison:018 ledger13,344.581s for two400K heads including canary/preflight;023 ledger6724.225s for one400K head including validation. These are more relevant than treating a60K continuation as the full cost of fresh training. Underlying feature extraction and original graph construction are sunk costs of the fixed-feature question, not zero-cost end-to-end system work; a complete cold-start embedding cost is not established in these records.

Admission must use fresh-model production-size measured successful-update throughput, peak global VRAM/RSS, checkpoint serialization, optimizer reset, controller/retry time, rolling-ledger availability, both actual external leases and the23:50:55Z authority deadline. Full dose or STOP; never truncate to fit. Future device prep itself needs root release. Current084 capacity is not available merely because this CPU review completes.

## Gates and interpretation for root to freeze

- Freeze primary contrasts and multiplicity before viewing new endpoint scores. Use the existing multi-aspect instrument: neighborhood AUC plus radius, continuity/trustworthiness, sparse/query-cohort and broader overlap guards against the appropriate original and uniform references. Root chooses thresholds; this review does not grant a gate or inherit084's family-specific gates automatically.
- Repeated evaluation on the development panel is not independent confirmation. Query bootstrap intervals are conditional on these trained heads, not seed-level uncertainty. One paired seed answers a bounded practical question; confirmation or new seeds require another root decision.
- Preserve bounded AMP skips and count successful positive-LR updates. Require full model/optimizer/scaler/RNG/sampler/counters at mid-epoch and epoch resume; reject wrong init, parent, graph, radius, policy, weight, source and dose. For finishing, explicitly record the intended optimizer reset rather than calling it uninterrupted400K→460K training.
- Uniform changes both sampling and weighting, and ranked sampling is model-dependent. Band weighting and normalized loss denominators prevent interpreting base weight as a simple scalar gradient multiplier. No Adam-gradient matching or pure hard-negative mechanism claim follows.
- “Fresh” here means neural weights, not newly sampled images: reuse the same2M training rows to preserve matching. Different supports, radii, dimensions or LR schedules would answer another question.
- Avoid interpreting apparent gains over023 alone as independence from history. The common uniform finishing contrast is the key additional test. Conversely, no difference after60K finishing would not prove all histories equivalent or identify an optimal training schedule.

## Existing literature: motivation, not a prediction

Read-only local notes: [UMAP true loss](/home/enjalot/code/latent-labs/research/markdowns/0199-umap-true-loss.md), [contrastive neighbor embedding](/home/enjalot/code/latent-labs/research/markdowns/0209-tsne-to-umap-contrastive.md), [hard negatives](/home/enjalot/code/latent-labs/research/markdowns/0210-hard-negative-samples.md), [attraction/repulsion spectrum](/home/enjalot/code/latent-labs/research/markdowns/0198-attraction-repulsion-spectrum.md), and [parametric UMAP](/home/enjalot/code/latent-labs/research/markdowns/0026-parametric-umap.md). No new web research was performed.

Their relevant lesson is that sampling, reduction and attraction/repulsion balance help define the effective objective. They do not predict that uniform must win from random initialization in this capped neural3D recipe. The contrastive and hard-negative notes describe estimators different from the actual rank-window/band implementation; importance correction, label debiasing and theoretical normalization formulas cannot be assumed here. The archived August comparison favoring rank25 is a concrete reason to test initialization history rather than generalize continuation gains.

**Readiness outcome:** useful nonduplicate question identified; proposed minimum and cost are scoped. Runtime compatibility, measured fresh-dose admission and root's final scoring/gate freeze remain prerequisites. No experiment has been allocated or launched by this review.
