# Charts, teacher failures and the four additional possibilities

October 27, 2026. All seven cards now have informative initial evidence. This closes the first round of investigations, not the campaign or every planned comparison. [Earlier target evidence](2026-10-27-targets.md) and [detail, codes and growth](2026-10-27-detail-codes-growth.md) provide the other results.

## Do shared charts improve geometry at fixed eligibility?

We trained one global residual, a wider global residual, hard-routed experts, soft-overlap experts, and soft experts with shared-ID agreement. Sixteen source prototypes and their top-two assignments were frozen from training data. The full allowed source graph, pair draws, rank negatives and 8,192-update horizon were common. Every reference remained eligible. The expert arms have 410,144 trainable parameters; the width control has 410,174, a difference of 30 parameters.

| Final comparison | B15 difference, pp | Registered 97.5% paired family interval |
| --- | ---: | ---: |
| Soft overlap − hard routing | −0.085 | [−0.208, +0.033] |
| Agreement − soft overlap | +0.026 | [−0.007, +0.065] |

Both intervals exclude the registered +0.5 pp useful gain. This is a scoped negative for these recipes, targets and exposure. It is not a rejection of local experts or overlap. The two primary intervals have Bonferroni 95% family coverage, conditional on one seed and the same 1,024 exposed queries against one million references.

Agreement reduces the mean discrepancy between the two normalized expert outputs by **8.33% [7.86%, 8.80%]**. On the 238 frozen boundary queries, the reduction is **7.40% [6.42%, 8.37%]**. These descriptive paired intervals exclude the registered 10% mechanism margin at this horizon. Thus the term has an observable effect, but the effect is small and has not established useful map quality. It is not evidence about browser seams or perceived continuity.

The broad profiles remain close: B250 spans 27.630–27.676% across the five arms, B2000 61.471–61.523%. There are no exact reference-coordinate collisions and coverage is one under global eligibility. Expert-map reference movement is small: final medians are 0.0061–0.0068 map units, with 95th percentiles 0.0140–0.0158. The global residual controls move by about 1.10–1.12 units with little spread. The architecture changes movement behavior much more clearly than retrieval. The source-density correlation and all inverse tails, boundary/interior recall, turnover and costs are retained in the [main report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/chart-screen-v1.json) and [profile diagnostic](/data2/latent-basemap-research/basemap-design-space-20261027/reports/chart-profile-diagnostic-v1.json).

**What remains unanswered?** Whether expert capacity is useful under a learnable detail target, and whether the current direct objective provides sufficient deformation signal. The modest chart loads and uniformly small changes do not justify an automatic 16-to-64-chart sweep. The next useful comparison changes the target under a new identity while retaining capacity and eligibility controls. Promotion was not assessed.

## Why do some small teachers collapse?

An audit during student preparation found **78 completely collapsed layouts among 1,533 contexts**, all at size 32. The original average quality results include these failures. Twelve of the 128 fitting contexts in view 0 collapse; their zero distances remain valid targets in the current architecture comparison. An initial preparation job failed on an undefined positive-distance median; a separately identified repair gives a fully constant context median zero and verifies finite aggregate scales. It excludes no context and changes no quality gate.

We then froze a small diagnostic: the first eight collapsed fitting contexts and eight noncollapsed fitting controls, each under a 2×2 contrast of 15 versus 5 binary neighbors and parent versus fixed Gaussian initialization. Original 15-neighbor/parent results reproduce within 1e−6. The same 31 references, optimizer, seed, 1,000 steps and original source-top15 truth are retained.

| Selected contexts | Neighbors / initialization | Collapsed after fit | Fitted B15 |
| --- | --- | ---: | ---: |
| Previously collapsed | 15 / parent | 8 of 8 | 50.00% |
| Previously collapsed | 15 / Gaussian | 1 of 8 | 78.97% |
| Previously collapsed | 5 / parent | 0 of 8 | 70.59% |
| Previously collapsed | 5 / Gaussian | 0 of 8 | 72.26% |
| Previously noncollapsed | 15 / parent | 0 of 8 | 85.30% |
| Previously noncollapsed | 15 / Gaussian | 3 of 8 | 67.59% |
| Previously noncollapsed | 5 / parent | 0 of 8 | 72.69% |
| Previously noncollapsed | 5 / Gaussian | 1 of 8 | 70.74% |

Initialization can rescue a collapsed solution and can also destroy a previously useful one. Reducing affinity density avoids collapse in this selected failed set, but costs fitted quality in the noncollapsed controls. These observations support interacting affinity and optimization sensitivities, rather than a universal repair. The 5-neighbor/parent B15 change is +20.59 pp [19.06, 22.23] in the selected collapsed set and −12.61 pp [−14.65, −10.67] in the controls. Those 95% intervals resample eight selected contexts; they do not estimate a general population effect.

The original teacher targets and architecture experiment remain unchanged. A later teacher replacement would need a prospective roster and a new experiment identity. [Full diagnostic and insertion/tail artifacts](/data2/latent-basemap-research/basemap-design-space-20261027/reports/teacher-collapse-diagnostic-v1.json). A reused bootstrap helper has a misleading “three views” unit label; [the explicit correction](/data2/latent-basemap-research/basemap-design-space-20261027/audits/teacher-collapse-interval-label-v1.json) records that this diagnostic uses one view per selected context. Numerical intervals are unchanged.

## What do the four additional possibilities warrant?

**NUMAP inference repair:** the retained R0181 CPU model passes batching, reorder and numeric reload checks after repairing missing legacy globals and exporting all inference state. This resolves that bounded engineering question. It neither explains R0206's GPU discrepancy nor establishes quality. Expensive retraining remains deferred. [Evidence](2026-10-27-detail-codes-growth.md).

**3D detail with a retained 2D overview:** completed development evidence shows +1.931 pp B15 for voxel3D versus native2D, but the original broad-budget gate fails and density preservation worsens. This is a full-pipeline comparison with different initializers and geometric directions, not an isolated dimension intervention. The next contract can retain the exact accepted 2D overview and explicitly switch to a 3D endpoint, carrying selections by verified stable ID. Continuous interpolation, occlusion, camera behavior, browser cost and navigation utility remain untested. A larger fit is deferred; retained endpoints can answer the initial interface question more cheaply.

**Broad-budget RRF:** completed four-cell development results consistently show tight-budget loss and broader-budget gain relative to halving on the same loaded union. At 4M support / 4M references, B15 changes by −0.555 pp [−0.692, −0.430], while B250 changes by +0.881 pp [+0.760, +1.008]. Coverage and the 1% mean remain unchanged. Median ordering wall time rises from 5.87 to 6.29 ms; 95th percentile rises from 11.48 to 13.34 ms. These times exclude embedding, placement, network and browser work. RRF keys are rankings, not a map metric. The original B15 gate remains failed. Further work requires a concrete broad-budget use case and an explicit tight-recall/cost allowance; no unchanged rerun is admitted.

**Native 3D reciprocity precision/cost:** the completed fresh-512 RNX-AUC difference remains +0.003547 [−0.002586, +0.009646], conditional on one fit seed and fixed within-cohort neighborhoods. Neither improvement nor equivalence is established. A naive square-root calculation suggests about 3,065 rows for a 0.0025 half-width, or 1,566 for 80% power at a 0.005 effect. These are illustrative, not valid admissions: enlarging this cohort changes its reference geometry, and query resampling does not measure model-seed variation. The historical continuation cost is 872.7 GPU-stage seconds; that omits the cost of new independent baseline/seed pairs. New work is deferred until the estimand, independent roles, seeds and complete cost forecast are frozen. No protected outcome array was opened.

[Source-bound archival assessment, complete profiles and timing tables](/data2/latent-basemap-research/basemap-design-space-20261027/reports/archival-possibilities-v1.json).
