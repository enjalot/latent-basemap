# Basemap Universality and Capacity

**Second batch closed October 31 at the scheduled 5:13 a.m. Eastern check-in.** The approved 36-hour batch studies useful persistent **2D/3D maps for many unseen points**, including reusable hierarchy/windows, seams and new-point insertion. Higher-dimensional models remain diagnostic. The first batch stays closed.

[Second-batch check-in](batch2/check-in.md) · [Current scientific synthesis](batch2/window-synthesis.md) · [Progress against the original plan](batch2/plan-progress.md) · [Question reports and figures](batch2/README.md) · [Hypothesis register](batch2/register.md) · [Learning journal](batch2/journal.md) · [Daily digest](batch2/digest-2026-10-31.md) · [Resource accounting](batch2/resource-accounting.md)

The global width/dimension controls and native local maps now have full-population results at **6.28M OpenAlex and 69.72M MONET clean unseen references**. Every overlapping coordinate stays fixed as points are added. Extra dimension and denser insertion support help, while tight-neighbor recovery and zero-recovery tails still deteriorate with population. [Global results](batch2/capacity-full-corpus.md) · [Native windows](batch2/full-window-population.md) · [Finer windows](batch2/finer-full-population.md).

The matched global/window tradeoff changes with population. At1M, native windows lose roughly **12–24 percentage points of B2000 recovery** versus the wide global3D map, mostly through visibility restrictions. At full population, OpenAlex still has a broad window penalty; MONET gains tight/mid-budget recovery and its B2000 difference becomes unresolved. No complete combined utility guard passes. Keep both map contracts as baselines and report their population-specific tradeoffs. [One-million mechanism](batch2/global-window-bridge.md) · [Matched full comparison](batch2/global-window-full.md) · [Selected query examples](batch2/global-window-full-cases.html).

Deeper learned local functions improve recovery and retain a broad advantage at four million points, but still fail to preserve the native teacher. A calibrated ordering loss recovers much of an earlier recipe's damage without beating the original coordinate-regression baseline. These are useful limits on specific recipes, not rejection of learned maps. [Depth and weighting](batch2/chart-resolution-depth.md) · [Population growth](batch2/chart-population.md) · [Loss mechanism](batch2/chart-objective-scale.md) · [Bounded calibration](batch2/chart-scaled-objective.md).

Seams have distinct causes. Small learned functions can disagree across an internal boundary even when the input gap is about1e-8. Separately, positive weight on the last selected overview anchor creates finite interpolation jumps. Higher precision moves their thresholds; a cutoff-weight ablation removes the measured root jump but changes routing. Its completed end-to-end test improves broad recovery in three of four cells, but tight effects and zero-recovery safeguards remain unresolved. Target accounting attributes most broad gains to newly visible neighbors. None of this establishes genuine sharing across learned scales. [Learned-head crossings](batch2/chart-boundary-paths.md) · [Overview mechanism](batch2/root-cutoff-diagnostic.md) · [End-to-end result](batch2/tapered-root-bulk.md) · [Target accounting](batch2/root-routing-decomposition.md).

Full-population static indices build in **1.46/21.67 seconds** and answer singleton budget-15 queries in **0.040/0.067ms** on this workstation. Small buffered arrivals make appends cheap at a per-query cost. Lookup and index maintenance are separate from source encoding and new-point placement. [Full serving costs](batch2/full-window-lookup.md) · [Arrival maintenance](batch2/window-index-updates.md).

Keeping source lookup tensors resident preserves the tested maps exactly and lowers observed singleton placement from53–64→9–10ms in OpenAlex and152–161→99–100ms in MONET. It costs1.694GiB of GPU tensor payload for the root plus both16/64layouts; cold loading and source/PCA costs remain separate. [Memory/placement tradeoff](batch2/resident-windows.md).

Current ceilings: **24 GPU-stage hours, 240 CPU-core hours and6GiB new storage**, with protected closeout reserves and disk floors. [Live execution](batch2/execution.md). Missing global size/width controls, leave-group-out transfer and genuine learned multiscale sharing remain explicit open questions; replication remains deferred by owner preference. No automatic extension is authorized.

[Costed next-batch option](batch2/next-batch-proposal-2026-10-31.md) · [Reconciliation with the structured-architecture research](batch2/architecture-handoff-2026-10-31.md). These are proposals for the check-in, not scheduled work.

**First batch closed:** October 27, 9:03 p.m. to October 29, 9:03 a.m. Eastern (October 28 01:03–October 29 13:03 UTC). The owner authorized 36 hours of progress, followed by a check-in and a separately scheduled next batch. This is partial execution of the larger plan.

Completion at October 29, 2026, 9:03 AM EDT: **8/8 initial full-horizon 2D fits**, **2/2 large-width Wshort stages**, and **2/2 native16D full fits**. The large Wshort stages do not complete their common long horizon. There are 60 completed 2D density profiles and 2/2 reusable native-UMAP baseline profiles. Pending and resource-limited comparisons remain unresolved.

The batch tests OpenAlex DenseOn 768 and MONET DINO PCA-768 using existing embeddings. Its core crosses 1M/4M training support with small/medium networks on a common 650,874-successful-update schedule. Larger networks use a registered common-schedule prefix; the independent 16D controls retain the small body and 4M support. Qualified source graphs, frozen family roles and exact evaluation contracts are shared where scientifically appropriate.

Results separate validity, mechanisms, practical utility and promotion. Mean quality, tails, candidate budgets, source coverage, movement, density and costs remain visible. This exploratory batch does not assess promotion; confirmation stays sealed. One training stream and seed do not establish universality or fit robustness.

| Scientific question | Reports and evidence |
|---|---|
| What changes with capacity, support and optimization? | [Paired comparisons](comparison-report.md) · [Quality and cost](quality-cost-report.md) · [Capacity table](capacity-table.csv) · [Fitted/unseen gaps](fitted-unseen-report.md) · [Negative-window pilot](window-report.md) |
| Which effects survive catalog growth? | [Density profiles](density-report.md) · [Paired density effects](density-paired-report.md) · [Native16D density](dimension-density-report.md) |
| Where do width and dimension help? | [Source-stratified interventions](geometry-conditioned-report.md) · [Local source dimension](local-dimension-report.md) · [Support distance](support-distance-report.md) |
| Which populations are poorly served? | [Cohorts and examples](cohort-report.md) · [Reserved-block source composition](source-block-report.md) |
| Do models preserve the same structure? | [Multiscale preservation](multiscale-report.md) · [Global movement](geometry-report.md) · [Regional movement](regional-geometry-report.md) · [Error agreement](error-agreement-report.md) |
| What explains changing learning curves or collapsed points? | [Loss and map scale](loss-diagnostic-report.md) · [Graph versus coarse targets](locality-loss-report.md) · [Representation and arithmetic](representation-report.md) · [Coordinate collisions](collision-diagnostic-report.md) |
| Can we warn about failures affordably? | [Original warning recipes](reliability-report.md) · [Exact support distance](support-reliability-report.md) · [Approximate lookup](approx-support-report.md) · [Map disagreement and calibration](disagreement-report.md) |
| What can fitted and reusable native layouts attain? | [Small fitted-panel geometry](free-panel-report.md) · [UMAP insertion baseline](native-baseline-report.md) |

[Hypotheses and follow-ups](register.md) · [Dated learning journal](journal.md) · [Full-plan coverage](plan-coverage.md) · [Open questions and next-batch cost basis](open-questions.md)

[Operations](operations.md) · [Measured usage, charges and reservations](resource-accounting.md) · [Evidence manifest](evidence/manifest.json) · [Integrity audit](evidence-audit.md)

First-batch ceilings were34 GPU-stage hours,864 CPU-core hours and20GiB new physical storage, with60GiB free on each data volume. Preparation, failures, construction, evaluation and reporting counted; upstream inherited costs remain separate. Those first-batch execution and reporting services are stopped. The active second batch follows the separate owner authorization and limits linked above.

[Original plan](../../../guides/plan-basemap-universality-capacity-20261027.md) · [Handoff](../../../guides/handoff-basemap-universality-capacity-20261027.md) · [Closed predecessor](../basemap-design-space/round2/README.md)

Runtime: `gsv:/home/enjalot/code/latent-basemap/experiments/universality_capacity_20261028/`. Artifacts: `gsv:/data2/latent-basemap-research/universality-capacity-20261028/` and `gsv:/data/latent-basemap/sandbox/universality-capacity-20261028/`.

[3D detail with retained 2D overview](batch2/native3d-detail.md) — matched dimensional follow-up within the active36-hour batch.

[Overview-window chart comparison](batch2/overview-charts.md) — frozen overview, rebuilt local charts, matched membership and insertion controls.

[Finer fixed atlas](batch2/finer-atlas.md) — one nested16→64-region intervention, with2D/3D controls, density stress and complete insertion costs.

[Original image-embedding targets](batch2/pca-source.md) — frozen maps evaluated against originalDINO1536 as well asPCA768.
