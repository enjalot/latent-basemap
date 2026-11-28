# Tile insertion and hierarchy continuation

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/`, `gsv:/home/enjalot/code/latent-basemap/experiments/tile_zoom_round2_20261022/`.
**Plan:** `gsv:/home/enjalot/code/latent-labs/guides/plan-tile-insertion-round2-20261022.md`.

## 2026-10-22T23:46:39.929209+00:00 — Execution authorized and registration frozen

The owner instructed execution of the proposed continuation. The original deadline and cumulative resource caps carry forward; the first round stays closed and unchanged. A separate package and output root reuse the accepted parents, source bindings and exact population truth. The scheduler admits only the remaining GPU/CPU/disk budget after charging the completed first round. No sub-agent work is used.

First work: qualify cached insertion against the original canonical arithmetic, then run the 262K cost screen and actual-2M anchor-search timing. The full 2M parent/insertion/coordinate comparison has priority over conditional hierarchy promotion, seeds and voxels.

## 2026-10-23 — Qualification and full queue admission

The stronger 262K insertion witness exposed row-position dependence in the original CUDA per-row reductions (maximum legacy permutation change 4.768e-7 in the recorded OpenAlex witness). A fixed pairwise summation tree now handles loss normalization, anchor averaging and position-gradient accumulation. Both real datasets, tile-only/ghost contexts, levels 2/3, permutations and three single-record requests pass bitwise checks. FP64 objective/gradient checks pass in 2D and 3D. Arithmetic changes can accumulate over 256 updates: the largest old/new coordinate difference among these witnesses was 0.0087414 for DINO fine tile-only. Every dose, including the 256-step baseline, is therefore recomputed. This corrects the earlier universal batch-independence interpretation; saved first-round layouts and scores remain unchanged.

The exact-source-anchor canaries use actual 2M training support, 16,384 unseen rows, FP32 cosine with TF32 disabled, stable-ID tie order, exhaustive-sort equality and full-support FP64 witnesses. Search forecasts across 9,004,096 unseen rows are 1,040.74 seconds for OpenAlex and 1,481.23 for DINO, excluding repeated support loading and audits. Both passed. A generalized coordinate sampler matches four original batches bitwise for each context; the 2×2 study controls total positive/negative weights. Training-only adaptive routing passes endpoint and permutation checks. Required 2M layouts and all small hierarchy/boundary layouts are queued behind qualification, dose selection and source-anchor dependencies.

Failed qualifications remain charged: a diagnostic integer cast, an unsupported ghost anchor-mean test, and a PyTorch stable-sort call signature were corrected before quality inference. No protected/test role was opened.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/cached-insertion-qualification-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/registrations/insertion-numerical-amendment-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/coordinate-fit-qualification-v1.json`.

## 2026-10-23 00:14 UTC — Full insertion dose retained; replay cuts launch overhead

None of 0/16/64 steps met the frozen common tolerance. At 64 versus 256 steps, B15 differences are −0.95/−0.63 pp for OpenAlex parent/learned geometry and −3.00/−1.68 pp for DINO. The zero-step anchor mean helps DINO parent B15 (+1.75 pp) but loses 5.44 pp B250; it is not an adequate common replacement. The main plan keeps 256 steps.

An implementation-only CUDA graph replay preserves the original CPU Adam bias-correction constants. On both datasets and parent/learned geometry, three full 1,024-row batches plus permutation and single-record witnesses match the corrected canonical implementation at the uint32 coordinate-bit level; diagnostics match exactly. Replay handles about 10,840 rows/s versus approximately 2,600–2,940 rows/s for the uncaptured path. Every later insertion shard must additionally match its first canonical 1,024-row batch at the actual support, geometry and dimension. Capture costs roughly 0.66–0.73 seconds per context and is reported separately. Quality outcomes and selected dose do not change.

Both full-2M coordinate fits finished in about 17.1–17.3 seconds and touched 1,999,259 OpenAlex / 1,999,170 DINO training rows through positive edges. Unseen placement and independent audits remain pending.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/insertion-dose-readout-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/graph-insertion-qualification-v1.json`.

## 2026-10-23 — Anchor-centred insertion follow-up registered

The common shorter-dose screen failed. With the qualified replay savings, a small follow-up was registered before its own outcomes: centre bounded insertion at the previously computed same-owner anchor mean and test 16/64/256 steps on both datasets and parent/learned geometry. Original ownership, source anchors and loss remain fixed; the parameterization changes along with the starting point. The primary 2M experiment stays at the previously selected parent-centred 256 steps. New GPU work has lower priority than required placement, a 720-second sub-budget and a 0.25-GiB output reserve within the original campaign caps.

Promotion of a shorter schedule requires the original common noninferiority tolerances in all four cases. Any 2M follow-up needs a separate admission after primary work. Mean-centre preprocessing is reused and must be counted separately; a captured-versus-uncaptured timing comparison cannot establish a method speedup. Protected/test roles stay closed.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/registrations/anchor-centred-insertion-v1.json`.

### 01:20 UTC — Small hierarchy and boundary results pass independent arithmetic review

All sixteen 262K hierarchy/boundary fits, their global scores and the hierarchy viewport/export reviews are complete. An interim audit independently reproduces 74 score panels and 76 paired comparisons, including family-bootstrap intervals, factorial contrasts and actual-leaf diagnostics. Source-history review covers 212 jobs with no changed dependency during execution. Main 2M placements are still running; these small results do not establish transfer to 8M references.

DINO uniform level 4 is the only hierarchy passing the registered small gate: B15 improves by 1.525 pp [1.105, 1.921] over the recomputed prior fine method, while B2000 changes by −0.837 pp [−1.089, −0.602], within the allowed retention margin. Its B15 gain over the matched new level-3 fit is 1.354 pp [0.968, 1.730]. Level 5 and adaptive partitions have larger B15 gains but fail cohort or zero-recall retention. OpenAlex has no passing deeper partition. Gate failures involving interval bounds are failures to establish retention, not proof of harm in every cohort.

The adaptive rule reduces maximum training-leaf occupancy from 35,973 to 3,277 on OpenAlex and 38,805 to 3,648 on DINO. This comes with reduced context. OpenAlex own-leaf / touching-leaf source-neighbor coverage falls from 77.25% / 98.06% at level 3 to 53.32% / 80.16% adaptively; DINO falls from 89.37% / 98.89% to 79.30% / 90.97%. DINO level 4 retains 86.00% / 96.08%. At adaptive depth, reference insertion falls back to the parent position for 7.81% of OpenAlex and 6.99% of DINO rows because no source anchor belongs to the owner leaf.

Within the normalized 2×2 study, mixed global negatives improve B15 by 0.702 pp [0.518, 0.883] on OpenAlex and 0.618 pp [0.308, 0.921] on DINO. The bridge to the ordinary unnormalized tile-only recipe changes the interpretation: local-positive/mixed-negative fits differ by −0.124 / +0.329 pp B15 and −0.643 / −0.321 pp B250, respectively. This is not a broad improvement over the ordinary recipe. Full-graph positives dilute within-tile positive exposure at a fixed pair count; 25% global negative pairs contribute roughly 67% / 69% of expected negative weight. The results apply to these sampling and weighting choices.

The complete numerical-amendment comparison also shows why the correction cannot be described as uniformly tiny. Maximum absolute reference-coordinate changes are 3.345 on OpenAlex and 9.585 on DINO, with mean absolute changes 0.001714 and 0.002662. The 256-step trajectory can amplify a small reduction-order difference. Both versions preserve the original owners, and the aggregate B15 changes remain +0.037 / −0.076 pp.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/numerical-small-phase-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/provenance-interim-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/boundary-strength-bridge-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/insertion-numerics-impact-v1.json`.

### 02:00 UTC — DINO combined method transfers to 2M support and 8M/10M references

The actual-2M DINO combined coordinate-plus-insertion layout passes the registered total-versus-parent gate. At 8M unseen references, B15/B250/B2000 gains are +1.601 pp [1.364, 1.852], +6.688 [5.986, 7.420] and +2.638 [2.054, 3.280]. At 10M mixed references, they are +1.220 [1.029, 1.425], +4.870 [4.214, 5.550] and +1.117 [0.470, 1.774]. All corresponding total-versus-parent retention checks pass. The independent numerical audit now covers 80 panels and 85 paired comparisons, including this completed scale result.

The ablations need separate conclusions. Insertion-only gains +0.392 pp B15 at 8M, below the +0.5 pp primary threshold, and cannot establish the required B250 retention for the 136-family synthetic-flux-klein cohort; that cohort's 8M point difference is positive but its interval is wide. Learning adds +1.209 pp B15 [1.003, 1.449] and +4.562 pp B250 [3.937, 5.269] over insertion-only at 8M. However, its 10M B2000 difference is −2.780 pp [−3.361, −2.222], so isolated learning fails the frozen −3 pp lower-bound retention requirement. The combined-method pass does not erase that tradeoff.

The first full 10M tile export passes independent all-row identity, bitwise reconstruction and original-owner checks. DINO level-3 own/touching-leaf coverage at 8M is 92.91% / 98.46%, but the mean eligible populations remain roughly 517K / 3.33M. Finer hierarchy remains relevant to loading cost even with good coarse-grid coverage.

A separate outcome-motivated DINO seed-43 replication is registered before that fit. It tests the combined method against the accepted parent and also reports insertion-only and seed-42 controls. It leaves the original conditional selector intact, uses a 1,250 GPU-second / 0.36-GiB reserve after all original conditional reserves, keeps the parent and insertion draws at seed 42, and retains both fit seeds without best-seed selection. Admission is still pending; this is development replication, not a new parent seed or protected-test confirmation.

Scheduling changes affect dependencies and bounds only. The unstarted conditional selector no longer waits for the four large viewport reviews that it does not consume; these reviews remain mandatory for delivery. Conditional finer-grid/3D viewport jobs receive a 3,600-second bound instead of 1,800 after the first owner-only 8M pass took about nine minutes. Aggregate resource caps and numerical methods stay fixed. OpenAlex primary placement and scoring remain active.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/large-monet-dino-pca768-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/numerical-dino-scale-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/registrations/combined-dino-replication-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/registrations/conditional-scheduling-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/registrations/conditional-viewport-runtime-v1.json`.

### 02:48 UTC — Primary scale comparison and cheaper-insertion screens close

OpenAlex insertion on unchanged 2M parent coordinates passes the registered benefit and retention gates. Against the parent, 8M B15/B250/B2000 gains are +0.731 pp [0.607, 0.866], +6.170 [5.708, 6.647] and +9.297 [8.647, 9.959]. At 10M, the gains are +0.576 [0.472, 0.684], +5.384 [4.958, 5.804] and +9.512 [8.867, 10.179]. Coordinate learning adds only +0.168 pp B15 at 8M, with B250 −0.111 pp and B2000 −3.464 [−4.009, −2.907]. Its 10M B2000 loss versus insertion-only is −4.355 [−4.937, −3.765]. Learning fails the registered incremental benefit and retention checks, although the combined method still passes against the original parent. Insertion-only is the simpler OpenAlex candidate with the stronger broad-recall result.

The anchor-centred 16/64-step screen fails the common tolerances in all four dataset/geometry cases. At 64 steps, B15 losses versus original 256-step insertion range from 0.820 to 2.948 pp. On DINO parent geometry, the 16-step result is worse at B15 and B250 than the untouched anchor mean, motivating a separately registered step-size screen. At 64 steps, initial Adam rates 0.005 / 0.01 / 0.02 change the tradeoff but none meets the common B15/B250/B2000 tolerances. No shorter method advances to 2M. This does not rule out all cheaper approximations; it closes these tested schedules under the registered quality bounds.

The step-size variants use separate explicit source files, preserving the main qualified implementation. At rate 0.05 they reproduce the frozen canonical calculation. Each new rate passes canonical/replay equality on four full batches, matching diagnostics, permutation and single-record checks. Matched captured 64/256-step timings and mean preprocessing are retained. The anchor-centred study used about 203.83 GPU-job seconds within its 720-second reserve; the step-size study used 154.54 seconds within its 360-second reserve. Failed qualifications from the earlier phase remain charged separately.

Independent review now reproduces 110 score panels and 174 paired comparisons, including both main datasets and all cost screens. The original selector admits DINO level 4 at seed 43 on 262K, DINO level 4 at 2M, and OpenAlex 3D insertion. The separately registered DINO 2M level-3 seed-43 repeat also passes its budget admission. Original cases were reserved in full before that extra case. All four follow-ups are still in progress; no protected/test role was opened.

Three unstarted OpenAlex 2M viewport jobs received the same 3,600-second runtime allowance as conditional viewport jobs. Their original queue items remain as cancelled-before-start records, and all methods and output contracts are unchanged. There are now 52 such scheduling replacements, with no new numerical failure after qualification.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/large-openalex-denseon-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/anchor-centred-readout-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/anchor-step-size-readout-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/numerical-primary-and-cost-screens-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/registrations/conditional-followups-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/registrations/combined-dino-replication-admission-v1.json`.

### 03:02 UTC — Selected DINO hierarchy transfers to actual 2M support

DINO uniform level 4 passes the selected large gate against matched level 3. At 8M unseen references, B15/B250/B2000 gains are +0.622 pp [0.391, 0.845], +3.327 [2.734, 3.926] and +2.273 [1.785, 2.740]. At 10M mixed references they are +0.579 [0.381, 0.776], +3.651 [3.084, 4.204] and +3.542 [3.008, 4.027]. All registered retention checks against the matched level-3 control pass. Against insertion-only, 8M gains are +1.831 / +7.889 / +1.020 pp; against the accepted parent they are +2.223 / +10.015 / +4.911 pp. Independent final arithmetic review and the 10M export/8M viewport reviews are still pending.

The small level-4 seed-43 repeat passes its gate against the prior fine method: B15 +1.497 pp [1.092, 1.898], B250 +0.130 [−0.197, 0.454], B2000 −0.804 [−1.055, −0.565]. This agrees closely with seed 42's B15 gain of +1.525 pp. The seed change affects coordinate-fit sampling only; the accepted parent and insertion draws remain fixed.

All five main research figures have been visually inspected for readable labels, units, controls and data presentation. OpenAlex 3D placement and the extra DINO 2M seed-43 replication remain active or queued. No new experiment is added at this point.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/conditional-selected-hierarchy-2m-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/conditional-optimization-seed43-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/visual-review-v1.json`.

### 03:28 UTC — OpenAlex 3D insertion passes the large gate

OpenAlex insertion on the accepted 3D parent passes benefit and retention against that parent at 8M unseen and 10M mixed references. At 8M, B15/B250/B2000 gains are +1.826 pp [1.623, 2.026], +9.948 [9.347, 10.513] and +11.257 [10.602, 11.895]. At 10M they are +1.548 [1.380, 1.722], +9.119 [8.551, 9.683] and +12.041 [11.406, 12.681].

The complete 3D insertion system also improves over 2D insertion at every budget: 8M gains are +1.842 pp [1.642, 2.033], +8.905 [8.307, 9.487] and +7.972 [7.327, 8.615]; 10M gains are +1.615 [1.439, 1.789], +8.542 [7.956, 9.074] and +8.796 [8.156, 9.476]. All stored retention checks for these secondary comparisons pass. Absolute 8M recall is 3.136% / 23.294% / 52.839%. The comparison reuses the separately accepted 2D/3D parents; source anchors and insertion recipe are shared. No new 3D parent is trained in this round.

This supports the voxel direction on OpenAlex at actual 2M training support, subject to the pending final numerical audit and voxel loading/export reviews. DINO level-3 seed-43 placement is finishing; its scores remain pending. The final numerical, report, provenance and cost jobs are queued in order. A research decision written after the final numerical audit gates report delivery.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/conditional-openalex-voxel-insertion-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/registrations/closure-v1.json`.

### 03:38 UTC — DINO combined gain repeats at 2M with fit seed 43

The separately registered DINO level-3 seed-43 repeat passes the combined-method gate against the accepted parent. At 8M, B15/B250/B2000 gains are +1.508 pp [1.277, 1.738], +6.704 [5.997, 7.428] and +2.839 [2.231, 3.459]. At 10M they are +1.219 [1.022, 1.428], +5.032 [4.370, 5.690] and +1.362 [0.718, 2.023]. Seed 42 remains retained; no best-seed choice is made.

The isolated-learning retention failure repeats too. Against insertion-only, seed 43 gains +1.117 / +4.578 pp B15/B250 at 8M, but 10M B2000 changes by −2.534 pp [−3.073, −1.992], below the allowed −3 pp lower bound. Aggregate seed-43 minus seed-42 intervals include zero at all three budgets on both large panels. Secondary supported-cohort retention is not established for synthetic-z-image (193 families): 8M B250 −0.415 pp [−3.074, 2.176], 10M −1.693 [−4.146, 0.692]. This does not prove harm or establish per-cohort equivalence.

All planned quality readouts are complete. All GPU work has finished and the GPU lease is released. Cumulative GPU-job time is 5.139657 hours of the original eight-hour cap, including first-round and failed-job costs. Retained storage was approximately 14.054 GiB at the post-GPU checkpoint. Three large viewport runs/reviews and the closing numerical, source and cost audits remain. Final accounting will include these CPU jobs and delivery.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/conditional-combined-dino-seed43-v1.json`.

### 04:11 UTC — Registered round complete; loading tradeoffs and final audits retained

All registered experiments, the four admitted conditional follow-ups, viewport/export reviews and closing audits are complete. The final numerical audit reproduces 120 score panels and 201 paired comparisons; 25 viewport reviews and 62 artifact-review receipts are bound into the research decision. The score audit includes retained historical fitted-training-prefix diagnostics, which the absolute-score CSV labels separately from exposed development queries. Source provenance covers 417 preceding jobs with zero changed execution-dependency flags; the two closing metadata audits are also bound in the final manifest. All 419 job receipts are terminal. Six failed attempts have successful replacements, and 54 scheduling revisions were cancelled before starting. Protected/test roles remained closed.

DINO level 4 is the leading tested 2D hierarchy. In addition to passing the 2M/8M and 10M quality comparisons, it reduces average touching-leaf references from 3.332M to 1.152M, about 65%. Mean source-neighbor coverage falls from 98.455% to 96.406%; fifth-percentile coverage falls from 93.333% to 73.333%. Own-leaf references fall from 517,065 to 178,443, with coverage 92.912% to 90.610%. The independent physical-bound traversal and full-population scalar witnesses pass. Global ranking and loading improve, while the coverage tail needs a measured fallback or neighboring-tile policy.

OpenAlex 3D insertion passes its quality gate and improves substantially over 2D insertion, but the current level-3 voxel loading policy is coarse. Touching voxels include 7.906M of the 8M references on average, with 99.9967% source-neighbor coverage. Own-voxel loading averages 1.390M references and 89.154% coverage; its coverage fifth percentile is 40%. The voxel result therefore supports global ranking, while finer ownership or selective loading remains future work. These counts do not measure interactive frame rate or an aggregated voxel renderer.

The final report retains the successful cases, failed shorter-insertion screens, adaptive/level-5 retention failures, normalized boundary contrasts and the bridge to the ordinary recipe. Every large tile export covers the exact 10M training-plus-projection population, preserves stable identities and original owners, and reloads coordinates bitwise. The payloads depend on their bound stable-ID arrays. No viewer or new shared neural projector was built.

A report-only schema failure occurred during closeout because historical fitted-query summaries lack the newer identity field. The revised adapter uses the retained fit/model bindings and adds a query-role column; no numerical input changed. The failed receipt and successful retry are retained. An editorial review then added Markdown spacing and clarified reference populations, with all numeric table lines unchanged. A metadata-finalizer preflight also initially compared file-byte hashes with canonical specification hashes; the corrected check matches the scheduler's canonical JSON digest and independently verifies all 419 retained specifications, execution states and job copies. This metadata amendment is recorded; it did not change any scientific artifact.

Exact cumulative totals, including first-round and failed-job costs, are **5.139657 GPU-job hours / 8**, **42.035362 CPU-core hours / 120**, and **14.194824 GiB / 15**. This round used 3.048522 GPU-job hours and 11.135263 CPU-core hours. The original window has not fully elapsed; the registered work finished early. The queue is drained and stopped, and the GPU lease is released. Further fits or scale/parent-seed validation are recommendations for a subsequent round, not unfinished jobs in this one.

**Assets:** `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/delivery/README.md`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/delivery/final-manifest.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/research-decision-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/numerical-final-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/provenance-final-v1.json`, `gsv:/data2/latent-basemap-research/tile-zoom-round2-20261022/reports/failure-disposition-v1.json`.
