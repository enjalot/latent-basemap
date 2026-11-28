# Completed 2M controls: support, capacity and remaining limits

The missing 2M row supports a **budget-dependent slowdown**, not a general support-size plateau. Wider models use the intermediate support increase more effectively on these fixed fits. At width2048, doubling support from2M to4M adds little tight-budget recovery, while broader-budget gains remain positive on both datasets. Training duration still matters, and regional outcomes vary. These results motivate the registered architecture questions without eliminating any of the eight families.

All four actual2M-support,2D seed42 controls completed650,874successful updates, exact inference reload, their323,102/full inference exports and resumable state. All169 registered production tasks and the [external artifact inventory](/data2/latent-basemap-research/structured-basemap-20261031/audits/A-controls-final-inventory-v1.json) passed. Independent completion approval is recorded separately in the [completion review](/data2/latent-basemap-research/structured-basemap-20261031/reviews/controls-completion-review-v1.md); this scientific report does not itself authorize the transition.

The [complete evidence extraction](/data2/latent-basemap-research/structured-basemap-20261031/reports/A-control-science-synthesis-v1.json) preserves128 profiles:96 common-work profiles and32 inherited dose-only profiles,80 matched contrasts,48 movement comparisons and two six-cell learning/exposure reports. Each profile retains all six budgets, conditional recovery, tails, coverage and density, with exact links to per-query arrays and source-region results. The [capacity CSV](/data2/latent-basemap-research/structured-basemap-20261031/phase-a/report/capacity-table.csv) combines every common-work query role with model, exposure and serving costs. Figures: [OpenAlex](/data2/latent-basemap-research/structured-basemap-20261031/phase-a/report/support-profile-openalex.svg), [MONET](/data2/latent-basemap-research/structured-basemap-20261031/phase-a/report/support-profile-monet.svg).

## What does the intermediate support row establish?

We compared1M/2M/4M support at both widths and the same323,102/650,874work checkpoints. The tables below show the final horizon on4,096 previously exposed clean-reference development queries. Values are percent source-space top15 mass recovered. Fixed budgets inspect15/250/2000 records; fractional budgets inspect0.01%,0.1%,1% of the declared reference population. Fractions therefore inspect different record counts at1M and4M.

### Openalex — all six budgets

| References | Support | Width | B15 | B250 | B2000 | 0.01% | 0.1% | 1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1M | 1024 | 2.256 | 24.613 | 57.471 | 12.811 | 47.508 | 71.890 |
| 1M | 1M | 2048 | 2.813 | 26.502 | 57.440 | 14.377 | 48.112 | 71.776 |
| 1M | 2M | 1024 | 2.485 | 25.828 | 59.453 | 13.543 | 49.504 | 72.988 |
| 1M | 2M | 2048 | 3.306 | 30.067 | 61.300 | 16.846 | 52.458 | 74.285 |
| 1M | 4M | 1024 | 2.682 | 26.916 | 60.765 | 14.147 | 50.960 | 73.931 |
| 1M | 4M | 2048 | 3.433 | 30.755 | 62.459 | 17.303 | 53.382 | 74.775 |
| 4M | 1M | 1024 | 0.767 | 10.921 | 40.838 | 15.832 | 52.376 | 75.114 |
| 4M | 1M | 2048 | 1.006 | 12.422 | 42.023 | 17.580 | 52.956 | 75.119 |
| 4M | 2M | 1024 | 0.910 | 11.670 | 43.172 | 16.864 | 55.135 | 76.642 |
| 4M | 2M | 2048 | 1.211 | 15.106 | 47.480 | 21.143 | 58.205 | 77.933 |
| 4M | 4M | 1024 | 0.921 | 12.305 | 44.867 | 17.663 | 56.838 | 77.586 |
| 4M | 4M | 2048 | 1.314 | 15.788 | 48.315 | 21.795 | 59.058 | 78.621 |

### Monet — all six budgets

| References | Support | Width | B15 | B250 | B2000 | 0.01% | 0.1% | 1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1M | 1024 | 8.757 | 57.645 | 82.272 | 38.223 | 77.173 | 88.353 |
| 1M | 1M | 2048 | 9.915 | 59.985 | 82.238 | 41.309 | 77.816 | 88.346 |
| 1M | 2M | 1024 | 8.553 | 58.402 | 83.981 | 38.062 | 79.118 | 89.458 |
| 1M | 2M | 2048 | 10.367 | 61.460 | 84.644 | 42.023 | 80.277 | 89.613 |
| 1M | 4M | 1024 | 8.817 | 58.706 | 84.884 | 38.424 | 79.852 | 89.914 |
| 1M | 4M | 2048 | 10.405 | 61.683 | 85.490 | 41.670 | 81.190 | 90.146 |
| 4M | 1M | 1024 | 3.250 | 33.359 | 72.010 | 43.239 | 78.835 | 88.826 |
| 4M | 1M | 2048 | 3.910 | 36.909 | 73.377 | 46.561 | 79.451 | 88.986 |
| 4M | 2M | 1024 | 3.192 | 33.564 | 73.939 | 43.602 | 81.037 | 90.122 |
| 4M | 2M | 2048 | 4.028 | 38.011 | 75.928 | 47.813 | 82.152 | 90.254 |
| 4M | 4M | 1024 | 3.437 | 34.181 | 74.937 | 44.258 | 82.184 | 90.907 |
| 4M | 4M | 2048 | 4.035 | 37.876 | 76.720 | 47.956 | 83.175 | 90.960 |

At clean1M references, OpenAlex width2048 gains0.493percentage points at B15 from1M→2M (pointwise95% interval0.285–0.698), then0.127 from2M→4M (−0.070–0.326). Its B2000 gains are3.861 (3.250–4.465) and1.159 (0.659–1.646). MONET width2048 gains0.452 at B15 from1M→2M (0.109–0.796), then0.038 (−0.331–0.411); B2000 gains remain2.406 (1.855–2.982) and0.846 (0.312–1.361).

MONET width1024 illustrates why one scalar is inadequate:1M→2M B15 changes−0.203points (−0.518–0.127), while B2000 improves1.709 (1.136–2.290). This is an unresolved tight-budget difference alongside a supported broader-budget gain, not a failure of support scaling. At4M references, width2048 B2000 still gains0.834points on OpenAlex and0.793 on MONET from2M→4M, although the corresponding B15 changes are only0.103/0.007.

All intervals use2,000 paired family-bootstrap replicates and are conditional on these fixed trained models, support draws and query roles. They are pointwise, not multiplicity-adjusted discoveries, independent initialization/support replication or fresh confirmation. The final tables and contrasts preserve uncertainty for every registered budget; the prose does not select a new gate.

**Remaining explanation:** diminishing marginal support, finite optimization and a low-dimensional objective can produce similar curves. **Discriminator:** the registered independent code-dimension, routing and local-coordinate controls can separate lost neighborhoods from access restrictions and displayed geometry. A further training extension would require its own prospective comparison; these curves do not authorize one.

## Does width help, and whom does it help?

At2M support and clean1M references, widening1024→2048 improves OpenAlex B15/B250/B2000 by0.820/4.238/1.847points and MONET by1.814/3.058/0.662. The B15 intervals are0.630–1.029 and1.470–2.182. The MONET width-by-support1M→2M B15 interaction is0.655points (0.181–1.129); this is conditional evidence for a capacity interaction on this draw, not a general scaling law.

Regional averages do not move uniformly. The prespecified minimum30-query regional contrast scope covers62 OpenAlex regions/4,046queries and57 MONET regions/3,943queries; smaller regions remain in descriptive profiles. At2M, widening has positive B15 point estimates in50/62 and47/57 eligible regions. For width2048 support2M→4M, the signs split33positive/29negative on OpenAlex and27/30 on MONET. These sign counts are descriptive and are not tests of separate regional discoveries. The complete paired regional intervals remain linked in every contrast.

The operating tradeoff is concrete: the new width2048 fits occupy about2.84/2.90GPU hours on OpenAlex/MONET, versus1.09/1.16 at width1024, for12.60M versus3.55M parameters. Wider is useful at several budgets but is not a universal per-region improvement. **Next discriminator:** parameter-matched architecture controls and full conditional tails, with source exposure held explicit, rather than assuming parameter count alone explains the gain.

## Was the registered horizon sufficient to establish convergence?

The horizon is complete; convergence is unresolved. From323,102→650,874updates on the2M controls, clean1M B15 improves0.610/0.850points for OpenAlex widths1024/2048 and1.370/2.022 for MONET. Their B250 gains are5.021/5.243 and4.518/4.572. MONET width2048 B2000 changes0.386points with an interval crossing zero (−0.041–0.807), so continued tight-budget learning need not imply a broad-budget gain at that checkpoint pair.

The dose comparison uses161,551/323,102/646,204updates for1M/2M/4M under the same full schedule. It equalizes updates per training row, not total work, and its conclusions are stored separately from common-work contrasts. For example, MONET width2048 B15 improves0.917points from1M→2M in the dose view, compared with0.452 at the full common-work horizon. Neither view identifies the fully optimized asymptote.

All2M positive-endpoint unions cover2M rows. Repeated pair events do not represent independent information or unique-edge coverage. The fits needed651,144–651,174attempted batches for MONET and651,161/651,171 for OpenAlex because of AMP overflow skips; all reached650,874successful updates, with no nonfinite-loss or nonfinite-gradient skips. Final-quarter fixed-panel learning still triggers potentially-unfinished flags in several panels, including both datasets'2M fitted panels. MONET2048 calibration does not trigger that flag; a false flag is not a convergence certificate. Raw fixed-panel relation error is scale sensitive and differs from the adaptive training objective.

**Next discriminator:** endpoint-specific learning and mechanism diagnostics under a new registered intervention. Do not treat completion of a schedule as optimization of every objective or every population.

## What do tails, coverage and reference density say about usefulness?

Full eligibility has coverage1 and excluded source mass0 in these controls. Poor tight-budget retrieval therefore occurs within the eligible global map. It is not an exclusion effect from a local window.

| Dataset,2M width | Zero recovery B15 | B250 | B2000 | Median budget for50% mass | p95 budget for50% | Median budget for90% | p95 budget for90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex,1024 | 75.05% | 22.53% | 6.30% | 1,005.5 | 136,722.0 | 30,921.5 | 563,652.2 |
| openalex,2048 | 69.95% | 18.09% | 4.54% | 827.5 | 105,942.0 | 28,413.5 | 548,404.0 |
| monet,1024 | 44.92% | 9.13% | 3.44% | 176.5 | 45,196.2 | 621.5 | 450,379.2 |
| monet,2048 | 41.04% | 8.50% | 3.25% | 151.0 | 37,671.0 | 547.5 | 389,898.5 |

These heavy tails matter even when mean broad recovery improves. At2M clean1M, mean source-distance excess falls from0.202→0.191 for OpenAlex and0.192→0.176 for MONET when widening; the corresponding per-returned-neighbor p95 values remain0.378→0.367 and0.539→0.513. These are the registered control diagnostics, not the different squared-distance ratio/severity definitions used by later architecture cards.

Increasing reference population from1M→4M changes both source-neighbor truth and map competition. The registered density interactions retain that estimand, exact collision counts and normalized radii. They cannot by themselves isolate competition against a fixed original source target. The mandatory architecture density pair will additionally retain that fixed-target comparison. At2M clean1M, OpenAlex has no exact coordinate collisions; MONET has4colliding rows at width1024 and74 at width2048 (largest multiplicities2 and65). The cause and query-level effect of those coincidences are unresolved; they do not establish that the entire map collapsed.

Serving-reference profiles use the prespecified1,024-query subset and are a different population from the4,096-query clean table. MONET width2048 support2M→4M serving1M B15 changes0.033points (−0.710–0.749), while B250/B2000 improve1.198/0.996. OpenAlex has a similarly uncertain tight-budget change and positive broad-budget changes. No cross-policy absolute comparison is treated as paired on different queries.

**Utility:** these fixed2D maps recover substantial broader neighborhoods, but top15 recovery and zero-recovery tails limit precise local retrieval. **Next discriminator:** decompose learned-window outcomes into retained coverage, eligible missed mass and local-coordinate quality at the same full source denominator, and measure source-to-output serving cost.

## How stable is the map after retraining on more support?

For2M→4M, heldout similarity-normalized RMS coordinate movement is0.677/0.287 at OpenAlex widths1024/2048 and0.752/0.878 for MONET. Mean same-panel top15 overlaps are40.0%/47.0% and57.7%/59.3%. Alignment is fitted on a separate16k panel and evaluated on16k heldout points, with reflection permitted. These are retraining sensitivities, not evidence that frozen inference moves existing points when an unseen point arrives. A larger global displacement can coexist with higher local-neighbor agreement.

**Unanswered:** how much structure can remain stable while adding local detail or increasing coverage. **Next discriminator:** retained-overview architecture controls, pointwise new-point inference and registered chart/seam diagnostics. A change of coordinate frame must not silently become an apparent quality improvement.

## Validity, failures and cost closure

Implementation validity is supported by the exact169-receipt inventory, actual2M graphs and family roles, common initialization/schedule checks, complete model exports/resume states, paired truth/population joins and all required analysis outputs. The complete inventory has no errors and no live A workers. Independent completion review separately audits scientific claims and resource closure.

Two early cost-scorer attempts failed the query-ID/order truth guard before valid scoring. The reviewed successor repaired the subset identity join; both failed attempts remain charged and preserved. A scheduling observation at21:17UTC recorded197 bounded refusals and276.46CPU seconds. The final A ledger contains729 worker-reservation refusals totaling1,040.480734CPU seconds across all tasks; this full aggregate is already included in the reconciled spending below. Neither incident is evidence against any scientific family. The final inventory and evidence extraction succeeded; a metadata status-print command encountered a missing optional key without changing any artifact and is covered by the finite review allowance.

New A spending is **8.497572 occupied GPU-stage hours and 13.590042 allocated CPU-core hours**, against16/180. This includes188 terminal attempts, failed qualification, target construction, loading, fitting, projection, scoring, contrasts, controller work, inventory and the conservatively spent1,800CPU-second final synthesis/review allowance. Four full fits account for8.003890GPU hours; projections0.207148 and qualification/construction0.286533. The [resource closure](/data2/latent-basemap-research/structured-basemap-20261031/reports/A-final-resource-closure-v1.json) freezes every charge once. GPU occupancy is not GPU utilization.

The conservative controls-controller physical/retained snapshot is4.883GiB; the maximum sampled campaign physical usage is5.144GiB. Samples are not continuous allocation maxima. This pre-transition scope includes B preparation metadata and is not a final ownership split. A32MiB final-record growth allowance fits the6GiB retained/9GiB physical bounds; the final B transition independently inventories exact ownership. The observed free space is329.4GiB on/data and720.7GiB on/data2, each above60GiB. Required resumable evidence is retained.

[Inherited attribution](/data2/latent-basemap-research/structured-basemap-20261031/reports/A-inherited-resource-attribution-v1.json) records the eight older fits,96 reused profiles and predecessor closure/accounting. The endpoint cost table preserves inherited fit and serving measurements. Shared predecessor graph/truth/projection costs are not uniquely attributable from whole-campaign totals, so their provenance is explicit rather than assigning a fabricated marginal cost. They are not charged again as new spending. All48 architecture GPU-stage hours remain separate and unspent at this closure; its source/review CPU preparation is in its own account.

Mechanism evidence is conditional: width, support, optimization and reference density interact, while eligibility alone cannot explain these global-map errors. Application utility depends on the requested inspection budget and tolerated tails. Promotion readiness is unassessed: no fresh confirmation roster or sealed reserve was opened, no independent fit/support replication was performed, and no universal scaling claim follows.

## What should happen next?

Proceed with the unchanged amended order P1/P4/P2/P3/M4/M2/M1/M3, subject to complete-path measured admission. Preserve the early independent learned2/32 investigation and learned-window-first1M/4M density pair. The learned higher-dimensional code is an internal mechanism/access control; the research still evaluates low-dimensional maps and retained overviews. A weak teacher, loss or global readout must not block an unrelated architecture question.

Priorities are to determine whether useful neighborhoods survive internally, whether learned eligibility loses source mass, whether local coordinates recover eligible detail, and what those gains cost for fixed pointwise inference and new points. Parameter-matched variants and source-information accounting distinguish capacity from access and target quality. For promising results, investigate operating ranges and one bounded diagnostic cause of failure under a new registered identity, rather than exhausting the budget on the first positive arm. Incomplete or unaffordable comparisons stay unresolved. None of these controls justifies rejecting a whole family or silently changing its parent, horizon, endpoints or gates.
