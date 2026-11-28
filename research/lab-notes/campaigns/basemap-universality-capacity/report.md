# What model capacity supports

Updated 2026-10-29T13:03:21.335914+00:00. The first batch ends October 29 at **9:03 a.m. Eastern / 13:03 UTC**. This is progress on the plan, not a declaration that the plan is complete.

[Entry](README.md) · [Register](register.md) · [Journal](journal.md) · [Daily digests](daily-digests.md) · [Operations](operations.md) · [Capacity table](capacity-table.csv)

## Population generalization

Complete family/exact-vector closure leaves 18,333,003 eligible OpenAlex records and 92,780,147 MONET records. New gradient, calibration, development, alignment and sealed-confirmation roles were frozen before fits. The clean reference ladder excludes the full possible training-family union; the serving ladder permits training members. Query means are conditional on these eligible finite-population frames. The inherited MONET PCA fit remains an upstream exposure.

| Space | Largest clean reference population | Largest serving population |
|---|---:|---:|
| OpenAlex | 6,275,644 | 18,275,644 |
| MONET | 69,722,800 | 92,722,800 |

These counts do not certify the unavailable rest of OpenAlex or the excluded parts of MONET. Previous fresh numerical outcomes and reserve remain closed.

## Capacity and optimization

The initial 2D roster has eight full common-horizon fits: 1M/4M support × widths 1024/2048 in each space. Each targets 650,874 successful updates and preserves Wshort (323,102), support-specific dose checkpoints and 10/25/50/75/100% diagnostics. Two width-4096 matched Wshort checkpoints are admitted after a measured remaining-resource forecast; they are unfinished long-horizon endpoints. Two additional small-body 4M fits change the native output from 2D to 16D.

**Completed neural stages: 12.** A stage completion and a scientific long-horizon completion are distinct.

| Model / support | Successful updates | Horizon status | Fit minutes | Last-quarter calibration signal |
|---|---:|---|---:|---|
| monet-A1000000-w1024-d2-s42 | 650,874 | complete | 76.5 | Loss improvement -7.01%; B15 change +1.016 pp. Optimization potentially unfinished. |
| monet-A1000000-w2048-d2-s42 | 650,874 | complete | 174.0 | Loss improvement -8.15%; B15 change +0.182 pp. Optimization potentially unfinished. |
| monet-A1000000-w4096-d2-s42 | 323,102 | partial_common_schedule_checkpoint | 283.8 | Not available |
| monet-A4000000-w1024-d16-s42 | 650,874 | complete | 82.0 | Loss improvement -4.30%; B15 change +0.260 pp. Optimization potentially unfinished. |
| monet-A4000000-w1024-d2-s42 | 650,874 | complete | 67.3 | Loss improvement -5.77%; B15 change +1.484 pp. Optimization potentially unfinished. |
| monet-A4000000-w2048-d2-s42 | 650,874 | complete | 172.0 | Loss improvement -2.90%; B15 change +1.328 pp. Optimization potentially unfinished. |
| openalex-A1000000-w1024-d2-s42 | 650,874 | complete | 71.3 | Loss improvement -6.17%; B15 change +0.964 pp. Optimization potentially unfinished. |
| openalex-A1000000-w2048-d2-s42 | 650,874 | complete | 176.3 | Loss improvement -3.68%; B15 change +0.651 pp. Optimization potentially unfinished. |
| openalex-A1000000-w4096-d2-s42 | 323,102 | partial_common_schedule_checkpoint | 282.1 | Not available |
| openalex-A4000000-w1024-d16-s42 | 650,874 | complete | 70.6 | Loss improvement -6.97%; B15 change +0.052 pp. Registered continuing-improvement trigger not met; no convergence proof. |
| openalex-A4000000-w1024-d2-s42 | 650,874 | complete | 67.1 | Loss improvement -4.49%; B15 change +1.354 pp. Optimization potentially unfinished. |
| openalex-A4000000-w2048-d2-s42 | 650,874 | complete | 171.8 | Loss improvement -1.94%; B15 change +0.911 pp. Optimization potentially unfinished. |

![Calibration relation learning curves](figures/learning-mean_relation_error.svg)
![Calibration recovery learning curves](figures/learning-mean_recall.svg)

These fixed 16,384-record panels diagnose optimization. Their B15 values are not the 1M-reference development metric. Early checkpoints do not establish a plateau. The instrumented uninterrupted and resumed paths passed bitwise optimizer/sampler/RNG/weight checks.

## Utility on identical reference populations

The table below uses only completed long-horizon models, the fixed 4,096-query dev role and clean 1M references. Every source report retains all six budgets, full boundary ties, inverse budgets, lower tails, zero recovery, coverage, distance excess, source cohorts and cost. The intervals describe fixed-fit query uncertainty; draw and fit variation are not estimated.

| Space | Support | Width | Native dimension | B15 (%) | B250 (%) | B2000 (%) | B15 family interval (%) |
|---|---:|---:|---:|---:|---:|---:|---|
| monet | 4,000,000 | 1024 | 16 | 13.538 | 64.714 | 86.035 | [13.092, 14.010] |
| openalex | 4,000,000 | 1024 | 16 | 6.906 | 37.441 | 64.040 | [6.619, 7.186] |
| monet | 1,000,000 | 1024 | 2 | 8.757 | 57.645 | 82.272 | [8.420, 9.106] |
| monet | 1,000,000 | 2048 | 2 | 9.915 | 59.985 | 82.238 | [9.521, 10.316] |
| monet | 4,000,000 | 1024 | 2 | 8.817 | 58.706 | 84.884 | [8.460, 9.186] |
| monet | 4,000,000 | 2048 | 2 | 10.405 | 61.683 | 85.490 | [9.995, 10.804] |
| openalex | 1,000,000 | 1024 | 2 | 2.256 | 24.613 | 57.471 | [2.106, 2.407] |
| openalex | 1,000,000 | 2048 | 2 | 2.812 | 26.502 | 57.440 | [2.640, 2.996] |
| openalex | 4,000,000 | 1024 | 2 | 2.682 | 26.916 | 60.765 | [2.513, 2.853] |
| openalex | 4,000,000 | 2048 | 2 | 3.433 | 30.755 | 62.459 | [3.229, 3.629] |

## Graph locality and coverage

Increasing support changes the positive neighborhoods as well as the number of examples. The following diagnostic holds the first one million anchor identities fixed and compares their independently qualified 1M/4M graphs. Exhaustive 256-query audits give mean source-neighbor recall of 99.64–99.97% across the four graphs.

| Space | Mean radius at 1M | Mean radius at 4M | Original neighbor set retained |
|---|---:|---:|---:|
| monet | 0.25746 | 0.21970 | 24.97% |
| openalex | 0.50103 | 0.45713 | 25.08% |

The measured radii are cosine distances to the 15th neighbor. About three quarters of the original neighbors are replaced at 4M, so raw training-loss changes cannot be read solely as capacity changes. Fixed relational panels, successful-update clocks, actual endpoint exposure counts and future sampler controls address this distinction.

Sixty-four source regions are defined from calibration vectors alone. They are geometric strata, not semantic labels; coarse region coverage cannot certify coverage of rare meaningful groups. Region-balanced quality and actual positive/negative exposure remain separate from natural-population averages.

## Output dimension and teacher independence

The new 16D control uses the same 4M support, source graph, width-1024 body and long optimization schedule as its 2D comparison. Its output head adds 14,350 parameters (about 0.405%). Native retrieval is evaluated directly; a 16D gain will not be called a usable 2D display. The d3/d8 ladder and learnability-floor comparisons remain open.

## Density robustness

The 1M/4M primary profiles use qualified exhaustive CUDA FP32 source truth. A separate CPU FP64 backend is admitted for the full frozen clean/serving ladders; it recomputes every tier consistently, including 1M/4M, and requires independent full-reference scalar witnesses. Overlap differences must be quantified before the two arithmetic contracts are compared. Both full source scans are complete. Cost-admitted CPU projection and exact dual-target scoring now run alongside training; completed profiles are in the detailed density report.

## Draw interchangeability and geometric reproducibility

The historical similar means do not establish interchangeable geometry: retained normalized RMS residuals are 68–89% in MiniLM and 62–65% in CLIP. New alignment-fit and independent alignment-check roles are fixed. Full A/B/C × seed blocks and matched error/neighbor agreement are still required. One stream and seed do not support a universality claim. CPU UMAP anchors preserve actual optimizer initialization; insertion and complete serving state are separate from their fitted layouts.

## Distribution transfer and operational reliability

Fixed-size withheld-group replacements, a third-space transfer and actual fallback evaluation remain open. Fixed-recipe calibration-only abstention predictors are admitted for all eight initial models, with heldout dev risk/coverage curves. Map-only latency and weight bytes will not be described as full raw-input serving cost. MONET includes a frozen PCA transform and source-read cost.

## Validity and decisions

Validity gates cover family roles, exact source bytes, graph fidelity, numerical observation/resumption and source/map rank ties. Mechanism findings, application utility and promotion are reported separately. **Promotion is not assessed.** An unfinished run or failed engineering stage is not rejection of a technique family. Registered usefulness/retention margins are unchanged; development observations remain separate from sealed confirmation.

## Resources and next work

Closed stages and recorded overhead: 30.807 GPU-stage hours and 122.958 CPU-core hours. Active jobs hold additional reservations in [operations](operations.md). Retained storage: 16.040/20 GiB; free /data 67.35 GiB and /data2 63.63 GiB. Ceilings are 34 GPU-stage hours, 864 CPU-core hours and the fixed 36-hour deadline.

Complete and score the admitted long fits, large-width Wshort probes, native16D controls and full-density profiles. The UMAP reusable-insertion baseline, paired geometry, calibration-only reliability and original-DINO/arithmetic audits have separate bounded jobs. Larger comparisons need explicit cost forecasts. The next-batch proposal will name remaining uncertainty, discriminating observations and costs. Full-plan incompleteness is tracked in [open questions](open-questions.md).

## Detailed question reports

[Paired model comparisons](comparison-report.md) · [Reference density and fixed-target competition](density-report.md) · [Heldout geometry](geometry-report.md) · [Calibration-only reliability](reliability-report.md) · [Reusable UMAP baseline](native-baseline-report.md) · [Representation and arithmetic audits](representation-report.md) · [Loss and map scale](loss-diagnostic-report.md) · [Capacity/support error agreement](error-agreement-report.md)

Completed supplemental outputs: 60 density tiers, 58 paired comparison sets, 18 geometric comparisons, 8 reliability models, 2 native baseline profiles and 10 numerical/representation audits. These are analyses, not additional independent fitted models.

[Regional movement diagnostic](regional-geometry-report.md) · [Graph targets versus coarse-panel loss](locality-loss-report.md)

[Source-region quality, actual exposure and fixed failure examples](cohort-report.md) keep observational cohort evidence separate from the unrun sampling interventions.

[Exact nearest-training-support distance](support-distance-report.md) distinguishes a measured support-distance association from coarse centroid geometry and causal sampling effects.

[Exact support-distance failure warnings](support-reliability-report.md) completes a bounded exploratory U7 feature comparison, with source-search costs kept explicit.

[Multiscale neighborhood preservation](multiscale-report.md) reports small-panel RNX, intrusion/omission rank penalties and distance-rank agreement separately from catalog retrieval.

[Paired density effects](density-paired-report.md) measures whether the same width/support benefit changes as competitors are added.

[Native16D density continuation](dimension-density-report.md) reports calibration costs, admitted populations and matched dimension effects; unexecuted tiers remain explicit.

[Approximate distance-to-support warnings](approx-support-report.md) compares two fixed numerical features with the exact oracle and accounts for the full source-index dependency.

[Observed fitted/unseen query gaps](fitted-unseen-report.md) separates query-group means, conditional gaps and changes of those gaps; the same-query rotated-head test remains unrun.

[Local source dimension at multiple scales](local-dimension-report.md) reports panel sensitivity, undefined coverage and exploratory quality associations.

[Head disagreement and regional warning calibration](disagreement-report.md) tests the planned two-map indicator with fixed predictors and all cells retained.

[Source-stratified width and native-dimension effects](geometry-conditioned-report.md) retain every prespecified geometry/support group and separate the two support/work contexts.

[Small-panel free-coordinate geometry](free-panel-report.md) compares transductively fitted native2D/16D layouts with fixed neural projections, explicitly separating fitted information from generalization.

[Coordinate-collision diagnosis](collision-diagnostic-report.md) compares unchanged weights in CPUFP32/FP64 and locates loss of variation without changing official scores.

[Fixed-support negative-window pilot](window-report.md) keeps admission, changed-window outcomes and the still-unrun original U3 control distinct.

Resource totals include conservative allowances, particularly the historical admission-overhead bound. [Measured usage, charges and reservations are separated here](resource-accounting.md).
