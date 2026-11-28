# Tile-contained zoom campaign, October 22–23, 2026

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/`, `gsv:/home/enjalot/code/latent-basemap/experiments/tile_zoom_20261022/`.

The owner authorized execution of the reviewed [24-hour plan](../../guides/plan-small-scale-zoom-20261022.md), including mandatory matched 2M adaptations on OpenAlex and DINO PCA against 8M unseen and 10M mixed references. Stable tile/voxel ownership is required; smooth transitions are deferred.

Start: October 22, 17:41:40 UTC (1:41:40 p.m. Eastern). Fit cutoff: October 23, 14:41:40 UTC (10:41:40 a.m. Eastern). Deadline: October 23, 17:41:40 UTC. Caps: 8 GPU-job hours, 120 CPU core-hours, 15 GiB new outputs; one GPU, 24 CPU threads and 88 GiB reserved RAM. Existing source/model artifacts are reused and all test roles remain sealed.

## 17:46 UTC — Registration frozen

Retained the exact reviewed plan and immutable campaign contract. Adapted the bounded scheduler with a separate ownership file, CPU core-hour admission accounting, conservative charges for interrupted jobs without receipts, and the fit cutoff in its watchdog. Began source/role validation and small-prefix materialization. No quality outcomes have been opened for new candidates.

## First 65K readout — no initial tile residual passes

Both actual-support 65K parents, fresh qualified k15 graphs, six matched-work arms, and the 1,024-family unseen-reference screen completed. No initial tile-contained or unconstrained residual passed the prespecified benefit screen. OpenAlex ghost context versus tile-only retained an additional 1.61 pp B2000 at level 2 and 2.19 pp at level 3, but did not establish tight-budget improvement versus the frozen parent. DINO flat continuation gained 2.23 pp B15 [1.56, 2.85] and 1.33 pp B250 [0.71, 1.95]; the compact residual heads gained little.

Registered the single permitted repair: supply the frozen parent's existing 1,536-dimensional bottleneck features alongside the original embedding. Reduce residual width from 256 to 109, keeping trainable parameters nearly equal (264,194 versus 263,891). The parent stays frozen; feature standardization uses training rows only. This tests representation reuse, with the change in hidden width stated explicitly. Both numerical repair canaries passed. No further architecture repair is authorized by this campaign contract.

The 2M parent bundles and exact 8M source truth are ready for both conditions. Full-population CPU scoring runs independently of GPU fitting. The required matched 2M adaptation remains mandatory regardless of the small readout.

**Evidence:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/small65k-mechanism-readout-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/registrations/feature-reuse-repair-v1.json`.

Implementation qualification caught and corrected two pre-fit floating-point boundary errors. The first 8M truth wrapper also used the wrong metadata filename after its numerical search and witnesses had succeeded; a separate CPU review recovered the saved arrays and recorded the repair, retaining the failed job and its cost. No numerical search was repeated to conceal that failure.

## 19:18 UTC — Required 2M fits complete and structural checks pass

The feature-reuse repair failed the 65K quality screen on both conditions. The repair branch is closed. Two optional 2M feature pilots failed during a whole-matrix finite-value check, before training; the check now uses bounded blocks, but that large feature path was not retried or qualified after the small quality rejection. Both failed attempts remain in the cost ledger.

The registered fallback, original source-input ghost versus tile-only residuals, completed all four mandatory full-support 2M adaptations at 32,768 updates. Independent saved-model replay passed for each model and both reused 2M parent bundles. All 88,032,768 checked residual point-level outputs retained their frozen owners; the overview is unchanged. Matched 4,096-row inference is 1.43–1.57 times parent latency, within the 2x target. Full-query global scoring against fixed 1M, exact 1M/2M/4M/8M projection prefixes and the 10M mixed population is in progress.

The first complete 8M comparison, DINO PCA, does not meet the useful-gain screen. Ghost minus tile-only at levels 2/3 is −0.011/−0.050 pp B15, −0.109/−0.247 pp B250 and −0.047/−0.171 pp B2000. These are conditional development comparisons; the 262K repeats will vary adapter seed while holding the parent and grid fixed. The 10M guards remain pending.

The actual 2M training occupancies are only 5/15 cells for OpenAlex and 10/30 for DINO at levels 2/3. The largest OpenAlex fine cell holds 537,818 training rows. Cross-owner fuzzy-affinity fractions are 8.02%/9.96% for OpenAlex and 3.73%/5.83% for DINO. These coarse, unequal cells limit what the study can say about deeper or adaptive hierarchies.

The plan's bounded free-coordinate diagnostic is registered behind the required large comparisons: three 65K coordinate optimizers per condition, followed by insertion against frozen training coordinates. Constrained variants optimize through the same ownership decoder. Source-only insertion anchors, deterministic record-specific negatives and a batch-independence witness keep this diagnostic distinct from a neural forward pass. Its aggregate job bounds are under one GPU-job hour. This is geometric diagnosis after the negative screens, not a second neural architecture repair.

CPU reservations for unstarted scoring jobs were reduced from 8 to 4 GiB after measured peak RSS of 1.11 GiB. The dispatcher now reserves the actual request of a ready GPU job before filling remaining CPU capacity. Existing running reservations and the 88 GiB/24-thread aggregate caps were retained. The unstarted OpenAlex 10M scoring watchdog was extended to 50 minutes based on concurrent 8M measurements; reference identities, query counts and scoring code are unchanged.

**Evidence:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/small65k-feature-reuse-readout-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/registrations/large2m-pair-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/comparisons/monet-dino-pca768-2000000-N2-s42/projection-8000000.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/registrations/coordinate-teacher-v1.json`.

## 20:01 UTC — Required 8M comparisons and 262K repeats reject advancement

OpenAlex ghost minus tile-only at 8M is −0.70 pp B250 [−0.96, −0.44] at the middle level and −0.39 pp [−0.62, −0.17] at the fine level. B2000 differences are −2.21 and −1.33 pp. Neither dataset passes the primary useful-gain screen. DINO also remains negative against the matched control at 10M; OpenAlex 10M scoring is still running. FineWeb expansion is deferred by the prespecified stop rule.

All 262K parents and eight matched adapters completed. DINO fine-level B15 differences change sign across adapter seeds (+0.088/−0.075 pp). OpenAlex fine B15 is +0.067/−0.011 pp; its middle B250 changes are −0.920/−0.967 pp. OpenAlex broad recovery improves at this support, but the registered tight/middle benefit thresholds fail. These are adapter repeats conditional on the same parent and grid.

At 8M, fine own-tile coverage is 89.21% for OpenAlex and 92.91% for DINO; neighboring-cell coverage is 99.71%/98.45%. B250 barely changes from global eligibility. The average own fine tile contains about 1.58M OpenAlex references or 517K DINO references for these queries. Most missed neighbors remain eligible, making interior ranking a central limitation. The context recipe also changes the negative mixture and weights, so its rejection does not isolate positive ghost interactions alone.

The four full 2M adaptation jobs used 11.44 GPU-job minutes including projection and checks, versus 6.91 minutes of fitting. The first independent numerical audit and the review of concurrent source edits passed. The source changes affected an unused feature branch, unused parent preparation code, and the unused queue loop in a fuzzy worker. The density preview was visually checked.

The frozen coordinate diagnostic may use spare GPU capacity once its qualification passes while required CPU scoring continues. Its numerical recipe is unchanged; the operational dependency was changed from completed 10M comparisons to completed mandatory 2M adaptations. Lower priority and aggregate caps preserve the required work.

**Evidence:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/comparisons/`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/numerical-interim-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/source-change-review-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/density-8m-preview-v1.png`.

## 20:17 UTC — 10M check agrees; coordinate insertion witness rejects first attempts

Both mandatory 2D 10M mixed comparisons are complete and fail the useful-gain threshold. OpenAlex ghost minus tile-only B250 is −0.506 pp [−0.750, −0.254] at the middle level and −0.358 pp [−0.579, −0.133] at the fine level. DINO is −0.116/−0.112 pp, with intervals spanning zero. All six 3D parent/residual reload reviews passed; large 3D scoring is still running.

Interaction-weight accounting shows that a 25% global-negative pair allocation is not a 25% loss-weight allocation. In the fine-level ghost recipe, global negatives account for 53.70% of expected negative weight in OpenAlex and 72.87% in DINO. The corresponding tile-only objective has a different positive/negative balance. These are ratios of expected weight sums, not exact means of normalized batch weights. The comparison cannot isolate the value of cross-owner positive edges alone.

The six first coordinate-teacher attempts completed their 4,096 training updates but failed the real single-point versus batch insertion equality witness. Partial coordinates and deltas are preserved in `gsv:/data2/latent-basemap-research/tile-zoom-20261022/failed-attempts/`; no quality outcome from these attempts was accepted. A numerical correction fixes the arithmetic batch at 1,024 rows, padding independent rows and excluding padding from diagnostics. Before reruns, a full 256-step qualification checks five real records, row permutation, three single-record requests, both levels, all three arms and both conditions. The original fit/insertion objective, source anchors, update counts and seeds remain unchanged. Failed costs remain in the ledger.

A bounded performance-only GPU map-rank diagnostic is also registered. It must match saved CPU strict ranks, tie counts, lexicographic top-15 positions and FP64 distances before any adoption. The current CPU scorer continues unchanged. These diagnostic jobs wait for aggregate CPU reservations even while the GPU is otherwise idle.

**Evidence:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/comparisons/`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/*-geometry-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/registrations/coordinate-teacher-fixed-batch-v2.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/registrations/vector-rank-performance-v1.json`.

## 20:38 UTC — Fixed-owner coordinate gains justify one bounded 262K replication

The fixed-batch correction passed all 12 real-data condition/arm/level checks at the full 256 insertion steps, including row permutations and single-record requests. All six corrected 65K coordinate fits and unseen scores completed. At the fine level, OpenAlex tile-only/ghost coordinates gain +5.18/+4.93 pp B15 over the parent, with 95% intervals [4.49, 5.87]/[4.26, 5.62]. B250 gains are +8.65/+8.54 pp. DINO gains +10.57/+10.06 pp B15 [9.43, 11.76]/[8.86, 11.17], with B250 +7.91/+8.57 pp. These are exposed development comparisons, using source-anchor search and iterative insertion. They establish useful geometry inside the existing owners at 65K; they are not neural-forward or 2M results.

One bounded 262K replication is now registered under the reviewed small-scale replication/diagnosis window. It keeps tile-only and ghost coordinate methods on both conditions, the already-prepared actual 262K supports and parents, the same objective/anchors/insertion recipe, and the existing 262K dose of 8,192 updates. It uses all 4,096 development queries against 262K unseen references, with fitted queries separate. The independent coordinate parameter count grows to 1,048,576; it is not a capacity-matched neural comparison. The 65K fine-level gate passed for all four admitted arms. The family has a one-GPU-job-hour, eight-CPU-core-hour and 0.2-GiB ceiling, within the campaign limits, with no further neural architecture tuning.

The GPU exact-rank canary matched every saved rank/tie/top15 array for 64 OpenAlex queries against 8M references and passed eight synthetic mask/self/collision cases. It took 8.99 seconds including cache preparation, versus the earlier 29.79-second CPU sample under concurrent work. Full-query and full-viewport qualification was not run; all scientific metrics retain the existing CPU backend. The experimental GPU path is retained as a performance lead, not an accepted replacement.

**Evidence:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/coordinate-teacher-readout-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/coordinate-teacher-fixed-batch-review-v2.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/registrations/coordinate-teacher262-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/coordinate-teacher262-admission-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/vector-rank-performance-closeout-v1.json`.

## 21:07 UTC — Small coordinate replication passes at the fine tile-only level

All GPU work is complete: 2.0911 GPU-job hours including preparation, failures, 65K/262K teachers and insertion controls, within the eight-hour campaign ceiling. The 2M voxel pair also fails benefit thresholds at 8M and 10M. The accepted OpenAlex 3D parent itself retains a B250 advantage over 2D: +5.13 pp [4.66, 5.60] at 8M unseen and +4.81 pp [4.37, 5.27] at 10M mixed.

The 262K fixed-owner coordinate replication uses all 4,096 development queries. Fine tile-only coordinates pass benefit and retention checks in both conditions: OpenAlex B15 +3.94 pp [3.62, 4.26], DINO +4.86 pp [4.32, 5.39] versus their parents. DINO passes both levels and both coordinate methods. OpenAlex's middle levels and fine ghost method fail supported-cohort confidence-bound guards. The offending intervals also include zero; this is insufficient evidence of retention under the frozen rule, not proof of large cohort harm.

Four insertion-only controls were added after the 65K positive screen, preserving parent training coordinates and matching source anchors, owners and all insertion steps. They clarify the mechanism: OpenAlex's learned-coordinate addition is only +0.04/+0.08 pp fine B15 for tile-only/ghost, with intervals spanning zero. DINO gains a further +1.39 pp [0.65, 2.07] / +2.16 pp [1.36, 2.97] from coordinate learning. Much of the positive small result therefore comes from source-anchor placement, and the full coordinate-versus-neural contrast cannot isolate neural capacity. The controls stay within the original coordinate diagnostic budget; no new neural architecture was introduced.

The remaining work is CPU viewport analysis, identity/coordinate exports, figures and final numerical/source audits. No new experiment families are planned. The positive small methods still require a dedicated 2M/8M validation; the completed mandatory large study tested the neural residual recipe, not these later insertion methods.

**Evidence:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/coordinate-teacher262-readout-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/coordinate-insertion-control-readout-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/openalex-parent-dimension-contrast-v1.json`.

## 21:28 UTC — Positive small detail survives own-tile loading

The four matched 262K fine-level viewport panels and their scalar reviews passed. With only the immutable owner tile loaded, tile-only coordinate placement minus the parent gains +3.978 pp B15 / +8.244 pp B250 / +2.555 pp B2000 on OpenAlex, and +4.910 / +5.365 / +1.864 pp on DINO. Loading a 3×3 neighborhood gives +3.937 / +7.993 / +2.139 pp on OpenAlex and +4.858 / +4.940 / +1.719 pp on DINO. These are descriptive means on the same 4,096 development queries, retaining the unrestricted source-truth denominator, not additional selection gates or fresh confirmation.

Coverage is identical between each parent and its coordinate method because owner paths are frozen. Own-tile coverage is 77.25% on OpenAlex and 89.37% on DINO; neighboring tiles raise it to 98.06% and 98.89%. The positive small result therefore survives the user's intended tile-loading constraint. This does not validate the later coordinate/insertion method at 2M training support or 8M references.

All nine 10M deployment indexes are complete, each preserving unique IDs and parent/child replacement. All eleven preview figures have been visually reviewed; final render identity will be checked after the last large viewport panels finish. Those panels, the final numerical/source audit and final report remain pending.

**Evidence:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/registrations/coordinate-fine-viewport-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/views/`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/local-exports/`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/figure-preview-review-v1.json`.

## 21:40 UTC — Campaign closed with complete large panels and a small fixed-owner lead

All 574 scheduled jobs are terminal: 563 completed and 11 failed attempts retained with explicit resolutions. The independent final numerical audit replayed 262 score panels and 270 comparisons. All 36 viewport panels and their scalar witnesses passed; all eleven final PNG figures match the individually reviewed previews, and all eleven SVGs parse. The source audit flagged 13 historical jobs with changes in potential dependencies; the explicit review verified that their used numerical paths were unchanged. All 48 mandatory full-query 2M score panels are present. Nine 10M deployment indexes preserve stable IDs, containment and parent/child replacement, with bitwise local-coordinate reconstruction.

The tested shared neural tile/voxel residual does not advance at 2M support against 8M unseen or 10M mixed references. FineWeb remains deferred. At 262K, the fine tile-only coordinate-plus-insertion method passes benefit and retention on both OpenAlex (+3.94 pp B15 [3.62, 4.26]) and DINO (+4.86 pp [4.32, 5.39]); own-tile loading preserves gains of +3.98/+4.91 pp. These later methods have not been validated at 2M/8M. At 65K, unchanged-parent insertion explains nearly all OpenAlex gain, while learning training coordinates adds +1.39 pp [0.64, 2.07] for DINO tile-only and +2.16 pp [1.36, 2.97] for DINO ghost context. The earlier 0.65 lower-bound shorthand rounds to 0.64 in the exact final DINO tile-only table. The accepted OpenAlex 3D parent remains a separate scale lead: +5.13 pp B250 at 8M and +4.81 pp at 10M versus 2D.

Recommended next study: compare unchanged-parent insertion with learned fine tile-only coordinates on 2M support and 8M unseen references, using cached training context and measured offline placement costs. Distillation is relevant if fast new-point inference is required. Keep immutable owners and full-reference truth; defer another shared-neural architecture search. Coarse unequal cells and the coupled positive/negative context recipe leave deeper or adaptive ownership unresolved.

Final scheduled costs are **2.091135 GPU-job hours**, **30.900099 CPU-core hours** and **10.442 GiB** of outputs at closeout, within 8/120/15 ceilings. The audit closed at 3.957 elapsed hours, ahead of the 24-hour deadline. The reviewed plan explicitly allows early phases and unused reserve. All fits ended before hour 21; protected/test roles stayed closed. The four mandatory 2D adaptation jobs account for 11.44 GPU-job minutes, including 6.91 fitting minutes. GPU-job wall time is not a GPU-utilization measure; lightweight orchestration/report writing is not metered, and reused parent fitting is a separate sunk cost.

The campaign queue has been stopped, its state marked complete, and only its own GPU coordination file released. No additional work remains queued. The final report and manifest bind tables, figures, model/index references, source reviews and exact costs. Historical evidence and failed attempts are retained.

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-20261022/delivery/README.md`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/delivery/final-manifest.json`, `gsv:/data2/latent-basemap-research/tile-zoom-20261022/reports/campaign-closeout-audit-v1.json`, `gsv:/home/enjalot/code/latent-basemap/experiments/tile_zoom_20261022/`.
