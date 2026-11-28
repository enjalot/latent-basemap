# Basemap Design Space — round 2 research report

**Round 2 completed October 27, 2026 at 20:36 UTC (16:36 EDT).** All four directions ran across OpenAlex, FineWeb and MONET/full DINO: 30 initial neural students, nine growth fits, six free-coordinate controls, 1,920 small local teachers, and the retrieval/index comparisons. There is no replication or confirmation phase. Original gates, clock and aggregate budgets remain binding.

Hard-anchored growth and compact retrieval have the clearest demonstrated utility. Teacher diagnostics point toward changing the targets or view contract before increasing student capacity. Propagation diagnostics identify an arbitrary-ID failure mechanism and show why target loss, target retrieval and map utility need separate decisions. [Figures](figures.md), [numerical comparisons](results.md), [analytical diagnostics](diagnostics.md), [bounded continuations](continuations.md) and [next investments](next-investments.md) give progressively more detail.

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

## Can useful local teachers become useful global detail?

Each dataset has 512 fitted training contexts and 128 development contexts, selected before teacher outcomes. Each context contains 256 source-nearest training rows. Cold openTSNE teachers are aligned to the parent frame. Their local evaluation and their placement among all 65,536 references are measured separately. These are query-conditioned oracle layouts, not a single global map.

| Dataset | Fitted local B15 gain, pp (95% interval) | Full-reference B15 change, pp (95% interval) | Training rows covered | Overlap coordinate RMS / native RMS |
|---|---:|---:|---:|---:|
|OpenAlex|+3.53 [+2.01, +5.04]|-5.20 [-6.61, -3.78]|77.0%|0.342|
|FineWeb|+2.45 [+0.78, +4.13]|-9.60 [-11.30, -7.89]|80.3%|0.371|
|MONET / full DINO|+4.69 [+2.76, +6.60]|-8.72 [-11.09, -6.35]|81.5%|0.315|

Local gains coexist with full-reference losses and inconsistent coordinates for rows shared by contexts. This supports separating teacher fidelity, global placement and pointwise fitting. It does not establish that one mechanism explains all three. The registered 5 pp local useful-effect threshold has not been established by these point estimates alone; a smaller informative gain remains a result.

The matched student roster tests relation supervision, explicit context-frame coordinates, dense parent anchors and their combination. A native-source training control and the untouched parent are both retained. A separate source-aware codebook comparison tests averaged teacher coordinates before neural fitting. The completed source-truth audit verifies identical source top-15 IDs, fractional weights and actual B15 in all 1,920 contexts. Holding the query and local teacher coordinates fixed, adding outside references loses 16.78 pp B15 on OpenAlex, 18.03 pp on FineWeb and 16.82 pp on MONET for fitted anchors. Thus outside-reference competition is directly demonstrated here; it still does not identify a unique cause of poor placement. Broader/scaled local budgets can saturate and remain separately scoped.

The complete initial student roster is worse than the frozen parent at global tight recovery on the 65,536 heldout-reference panel. The ranges below include all five registered arms; no winning arm is selected. Paired intervals and both reference populations are retained in the synthesis.

The matched native-training control changes the sampler/objective relative to the inherited parent; it does not recreate the parent's original training. Its degradation is therefore part of the recipe diagnosis. A gain over that control cannot establish improvement over the frozen incumbent.

| Dataset | Frozen-parent development B15 | Range across all five students |
|---|---:|---:|
|OpenAlex|0.1398|0.0076–0.0128|
|FineWeb|0.1908|0.0083–0.0136|
|MONET / full DINO|0.3548|0.0579–0.0719|

A pointwise coordinate model must assign one coordinate to each row. For overlapping teacher coordinates, the squared-coordinate component decomposes as

$$\sum_c w_c\|z_i-y_{ic}\|^2=W_i\|z_i-\bar y_i\|^2+\sum_c w_c\|y_{ic}-\bar y_i\|^2.$$

Here the weights are the inverse squared native context radii used by the registered loss. The last term is irreducible without conditioning the output on context or changing the teachers. The analytical oracle computes the exact weighted mean and its box-constrained version; a uniform average is not the optimizer of this term.

| Dataset | Unconstrained coordinate MSE floor | Box-constrained floor | Frame+anchor student MSE | Boxed oracle fitted B15 | Frozen-parent fitted B15 |
|---|---:|---:|---:|---:|---:|
|OpenAlex|0.4821|0.5934|0.6008|0.0326|0.1578|
|FineWeb|0.4663|0.6022|0.6100|0.0521|0.2195|
|MONET / full DINO|0.4298|0.5379|0.5435|0.1589|0.3591|

The frame+anchor students are only 1.04–1.30% above their attainable coordinate-error floors. Yet even the exact coordinate optima have poor source recovery. Much better optimization of this coordinate component is therefore not a sufficient route to useful geometry. The floors cover supervised rows only: uncovered oracle rows stay native, whereas the neural students can move them. Mixed relational/anchor losses and extrapolation remain possible sources of the remaining student-versus-oracle gap.

The separate uniform-stitch control also loses global recovery with identical source-aware interpolation. It is a codebook comparison, not a neural projector, and its averaging differs from the exact weighted objective above. Together these controls support investing in compatible global targets or an explicit context-conditioned view before merely increasing student capacity. They do not establish that either proposed alternative will work.

**Validity:** original scorer attempts failed identity checks and produced no admitted result; corrected v2 construction, complete source-truth checks and coordinate-oracle qualifications pass. **Mechanism:** outside competition, overlapping target disagreement and near-attainment of the constrained coordinate floor are measured separately. **Utility:** local gains do not supply useful global detail in these student recipes. **Promotion:** not attempted.

## Does propagation contain useful targets that the map can learn?

The initial five-arm roster uses raw distinct targets, prevalence-calibrated distinct targets, calibrated targets with learned kernel bias, calibrated averaged targets and native-source supervision. Two learned levels genuinely share network weights with separate level embeddings. The averaged-target control distinguishes target differences from scale labels.

| Dataset | Calibrated training mean, t1 | Original inserted dev mean, t1 | Matched-time dev mean, t1 | Matched-time dev mean, t16 |
|---|---:|---:|---:|---:|
|OpenAlex|0.100|0.983|0.078|0.162|
|FineWeb|0.100|0.980|0.082|0.182|
|MONET / full DINO|0.100|0.976|0.079|0.116|

The initial insertion rule averaged already propagated neighbor signatures. To match this specific lazy-ID operator, an inserted query starts from its own initial group and receives the same number of lazy propagation steps. Changing only that operator moves the short-time development prevalence from about 0.98 toward the training value of 0.10. Dense-block and training-signature parity checks pass. This explains much of the apparent target shift; it does not make the retained arbitrary-ID information useful or predictable from an unseen embedding. Neighbor-support and graph mismatch can still affect the remaining shift.

Calibration and insertion are distinct from fitted learnability. Calibrated students with kernel bias fail to beat a constant training-prevalence predictor at either time on OpenAlex and FineWeb. MONET differs at time16. Every dataset passes the prospectively registered target-ordering criterion, so both bounded and unbounded free-coordinate controls run on all three.

| Dataset | Neural t16 KL / constant | Bounded free t16 | Unbounded free t16 | Bounded free t1 | Unbounded free t1 |
|---|---:|---:|---:|---:|---:|
|OpenAlex|1.279|0.607|0.480|0.910|0.771|
|FineWeb|1.205|0.655|0.544|0.914|0.784|
|MONET / full DINO|0.712|0.511|0.490|1.099|1.047|

The useful fitting criterion is a ratio at most 0.9. Free coordinates therefore establish substantially better fitted-pair learning at time16 even inside the same movement box. The neural failure cannot prove that the target admits no useful 2D fit. These controls change the representation and optimizer together, and supply no unseen-row projector. More importantly, their fitted-query source B15 is only 0.0023–0.0089: lower training-pair KL does not produce useful source retrieval here. Sparse-pair memorization versus a broader geometry/objective mismatch remains unresolved; a frozen unseen-pair readout is the next inexpensive discriminator.

All initial pointwise propagation students also lose tight recovery against the frozen parent. Raw time16 improves over the degraded matched native-training control on OpenAlex and FineWeb, while calibration/bias can worsen source recovery. Such relative training-control gains are mechanism evidence, not an incumbent improvement. Distinct targets produce different learned level outputs; the averaged-target control produces nearly identical levels. This establishes that targets influence the learned scales, not that sharing is superior to independent networks.

Direct target ranking adds an important check beyond neighbor-versus-random AUC. OpenAlex time16 has B15 0.2281 versus native 0.1578, but B2000 0.4091 versus 0.7268. FineWeb time16 has B15 0.2740 versus native 0.2195, but B2000 0.4396 versus 0.7852. MONET time16 is near native at B15 (0.3596 versus 0.3591) and much worse at B2000 (0.5901 versus 0.8750). All three time1 targets have nearly useless tight recovery. Raw/calibrated rankings agree for these profiles.

The registered identity decomposition shows that 99.95–100% of original time1 top15 share the query's arbitrary ID hash, compared with roughly 0.6–1.0% of source neighbors. Removing exactly the zero-move atom removes that bias, but only raises B15 to 0.0099 on OpenAlex, 0.0161 on FineWeb and 0.0221 on MONET. Time16 changes negligibly. That is a demonstrated failure mechanism and an insufficient repair, not a successful new target. The intervention removes only the known zero-move component; return paths and the remaining 128-group approximation stay in place.

**Validity:** original and matched insertion outcomes stay separate; no calibration uses development outcomes, and exact target replay/restart checks pass. **Mechanism:** operator mismatch, arbitrary-ID dominance, constrained neural fitting and source utility are separated. **Utility:** time16 contains some useful tight ordering, but the tested students/free maps do not yield useful source geometry. **Promotion:** not attempted. Other grouping, pair/objective and context/geometry choices remain open.

## Does hard anchoring remain useful under different arrivals?

Each comparison starts from a true old-only 2M-row model. Exactly 65,536 new identity families are selected from existing 4M support, with full family/exact-vector closure. Existing source graphs are reused. All original old coordinates remain constants; only the new coordinate rows receive optimizer state.

Simultaneous arrival, four random batches and four batches ordered by the frozen parent geometry receive the same overall 81,920-update horizon and a common final all-visible block. Arrival age intentionally changes lifetime exposure and optimizer history. Evaluation uses 512 old and 1,024 new family queries against every one of the 2,065,536 references.

The family audit matters: FineWeb excludes 382,385 candidate rows sharing old identity families before selection. A metadata-only OpenAlex audit repair is recorded separately. The first MONET full-reference truth attempt was interrupted after 843.74 seconds because repeated wide-vector source reads kept sampled GPU utilization near zero. Its cost remains charged. The registered RAM-cache repair checks exact decoded-source parity and retains truth arithmetic and all experimental choices.

All three exact truth constructions, active-versus-dense qualifications and all nine arrival evaluations pass. Across the three arrival rules, new-query B15 gains are 2.116–2.194 pp on OpenAlex, 3.271–3.343 pp on FineWeb and 3.431–3.691 pp on MONET. B250 and B2000 improve in every arm. Old-query B15 mean changes range from −0.052 to +0.104 pp while every old coordinate remains bitwise fixed. Original paired intervals and gates are retained in the numerical report; these ranges do not replace them.

For example, FineWeb with coherent batches improves new-query B15 by 3.343 pp (99.1667% family interval [2.738, 3.984]) and B250 by 9.355 pp. Its zero-B15 fraction falls from 73.24% to 49.32%. Arrival differences are much smaller than the anchored-optimization gain. The common final all-visible block does not equalize earlier exposure, so any remaining arrival difference can reflect both order and lifetime optimization.

Compact optimizer state has a separate cost question. Its coordinate row count is only 65,536 / 2,065,536 = 3.17% of the dense version, but the first FineWeb qualification takes 0.447 seconds for 384 compact updates versus 0.185 seconds for dense updates. The balanced warmed benchmark narrows that regression: original compact updates are 20.7–21.2% slower than dense across datasets. One concatenated-gather prototype has time ratios 0.998–1.007, with all three 95% intervals including 1. Its state/parameter/gradient storage is 2.10 MB versus dense 66.10 MB; its peak allocation increment is 35.16 MB versus dense 100.45 MB. The original compact implementation has a smaller 3.19 MB increment but the measured time penalty.

Identical paired events produce exactly equal coordinates for every warmed method/block. The concat prototype therefore trades temporary memory for fewer gather operations while retaining compact optimizer state. It has not replaced a production map or established full-horizon timing. The benchmark covers sampling plus updates; source preparation, qualification, checkpointing and evaluation remain separately charged in the original receipts.

**Validity:** role/graph/family/truth, restart and optimizer parity audits pass. **Mechanism:** exact hard anchoring, arrival exposure and compact gather costs are separated. **Utility:** all nine arms establish the registered new-B15 gain and old-B15 tolerance, with useful broad/tail improvements and a measured memory/time tradeoff. **Promotion:** not attempted. These results do not establish behavior for a larger arrival fraction, an unseen-row projector or repeated long-running updates.

## Can compact retrieval deliver actual serving value while retaining native display?

The completed initial comparison uses normalized PCA32 and PCA96 codes, FP32 and trained 8-bit scalar quantization, and exhaustive versus IVF search over 1M references. All codecs use training-only calibration. Native display coordinates remain bitwise identical. A single registered continuation increases searched IVF lists from 32 to 128 without changing any index, code or query.

| Dataset / width | Exhaustive FP32 B250 | Exhaustive SQ8 B250 | IVF SQ8, 32 probes B250 | IVF SQ8, 128 probes B250 |
|---|---:|---:|---:|---:|
|OpenAlex / 32|0.6078|0.6079|0.5983|0.6075|
|OpenAlex / 96|0.9393|0.9399|0.9083|0.9352|
|FineWeb / 32|0.7685|0.7683|0.7587|0.7677|
|FineWeb / 96|0.9796|0.9794|0.9613|0.9779|
|MONET / full DINO / 32|0.7506|0.7505|0.7428|0.7497|
|MONET / full DINO / 96|0.9301|0.9301|0.9218|0.9281|

Quantization changes retrieval much less than restricting coarse candidates in these endpoints. The fixed 128-probe continuation recovers most of that broad-budget loss. Balanced paired timing is now complete. For 96D codes, the complete serving bundle is 167–174 MB and saves 61.7–62.6% relative to exhaustive FP32 with the same native query model. Warm index-search p95 is 1.56–1.72 ms, or 0.170–0.174 times exhaustive FP32; the paired 95% ratio intervals lie between 0.162 and 0.178 across datasets. B250 losses versus exhaustive SQ8 are 0.469 pp on OpenAlex, 0.143 pp on FineWeb and 0.208 pp on MONET. Tight and broader budgets, zero tails and density cohorts remain in the full profiles.

Those bytes include the native query model, index, IDs, PCA and display cache. They therefore give a smaller saving than the 75% code-payload reduction alone. Timing measures warm index search with four CPU threads and 4,096 requested candidates; it excludes source embedding, query projection, network and UI. It does not measure latency for every reported quality budget. Quantization by itself is not a universal speedup: exhaustive SQ8 at 32D has p95 ratios of 1.176 on FineWeb and 1.249 on MONET. The index's candidate restriction supplies most of the observed speed advantage.

**Validity:** exact source identities, complete cutoff ties, quantizer range equality, serialization reload and scalar witnesses are checked. **Mechanism:** candidate exclusion is the larger source of loss here; quantization and candidate restriction have distinct costs. **Utility:** substantial measured index-search/byte savings with a small quality cost at 96D and 128 probes, under this workload. **Promotion:** not attempted; original 32-probe outcomes and gates remain unchanged.

## How to interpret uncertainty and scope

Every full profile retains six budgets, zero and inverse-recovery tails, coverage, source excess, density, collisions and movement. Development query intervals use the frozen identity-family roster. Training-query intervals outside growth are row bootstrap, not certified full-family uncertainty. Teacher contexts and free-coordinate fits are separately labeled. All intervals condition on the fixed model, roster and arrival instance; no seed replication or independent confirmation was requested.

Some original registrations understated comparison counts once both learned scales and both development reference populations are included. Original thresholds and per-panel decisions will be preserved. Supplementary intervals cover 20 teacher, 40 propagation and 16 serving endpoints per dataset, explicitly as sensitivity analysis. No complete-family positive claim will rely on the understated original count, and no reference panel will be selected retrospectively.

The seven-day, 60 GPU-stage-hour and 1,200 CPU-core-hour limits are ceilings. Phase 1 spending remains charged; initial screening is closed within its 14/84 envelope. Live totals and the combined 35 GiB storage check are in [operations](operations.md). [Registrations](register.md) and the [learning journal](journal.md) retain failed attempts, changed hypotheses and distinguishing next observations.

## Closure and resources

The integrity audit passed with no issues. All 207 queued jobs are terminal: 199 complete, five failed attempts retained with completed recoveries, and three superseded before execution. The service is stopped, disabled and guarded against restart; no jobs or campaign resource holds remain. This closes the requested round, while the scientific questions listed under next investments remain open.

Round 2 used **1.282 GPU-stage hours and 5.538 CPU-core hours**. Aggregate with phase1: **3.388 / 60 GPU-stage hours, 19.001 / 1,200 CPU-core hours**, and approximately **30.41 / 35 GiB** retained. Free space at closure: /data 76.38 GiB and /data2 70.77 GiB, both above 60 GiB. Paid cloud spending was zero. Original screening remains at 1.621 GPU/10.079 CPU hours within 14/84.

The round lasted 1.69 elapsed hours; total elapsed from the original campaign start is 9.77 hours. The shorter execution reflects existing embeddings, graphs and parent models, small cached student supports, short coordinate updates and overlapping CPU/GPU execution. It does not establish long-horizon convergence or universal capacity. The new closed-form and representation controls supply the mechanism evidence that an unchanged longer fit would not provide. Seven days and the compute budgets remain ceilings.

[Verified closure](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/round2-closeout-v1.json) · [Artifact/source audit](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/evidence-audit-v1.json) · [Inherited dependency costs](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/method-resource-audit-v1.json) · [All audit/card dispositions](dispositions.md).
