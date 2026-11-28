# Learned chart precision: objective and depth controls

Prepared October 30 at 8:46 p.m. Eastern; **admitted at 9:20 p.m.** after both H36 receipts closed. The fresh full forecast is 23.639/24 GPU-stage hours and 5.956/6 GiB including reservations and closeout (5.999 GiB with the additional materialization allowance). Scientific registration SHA: `e09562e96975691c1bb4d3edf475dd8cea86fd1f9cafca0ac9beecfbf260e11f`. Qualification passed; both independent cells remain in the frozen roster. [Existing broader-supervision result](chart-supervision.md) · [Current decisions](next-investigations-2026-10-30.md).

H25 improved learned placement by increasing the number of supervised training points. It still preserved only about 2%/4% of the teacher's top 15 neighbors in OpenAlex/MONET. Ordinary average coordinate error may not reward the precision needed in dense regions. A different nonlinear function may also help. These are independent hypotheses, tested against the same completed H25 baseline in both datasets.

## Frozen proposed comparisons

| Cell | Architecture, per window | Objective | Parameters across 16 windows |
|---|---|---|---:|
| Existing H25 baseline |768→128→128→3|Original normalized coordinate MSE|1,845,296|
| Resolution weighting |Same architecture and exact initial tensors|Fixed training-only loss weights based on teacher-neighbor radius|1,845,296|
| Depth |768→115→115→115→3|Original normalized coordinate MSE|1,847,408|

The depth cell has 0.11445% more parameters. It follows the same initialization rule and seed, but the shape changes; this is not a function-preserving widening or an exactly parameter-matched comparison. There is no combined loss/depth arm or interaction estimate. Sixteen independent chart functions do not establish sharing between learned scales.

Both new cells keep the 737,856 existing teacher-supervised rows, source vectors, row order, per-axis normalization, native 262k teacher, overview and routing fixed. They use 16,384 updates,256 replacement samples per owner per update, the same sampling RNG, Adam, gradient clip and cosine schedule. Equal updates are not equal computation. A failed resolution-weight construction or unsuccessful resolution fit must not prevent the independent depth investigation.

## Resolution weights and controls

Within each training window, calculate the self-excluded 15th-neighbor radius in the existing native 3D teacher coordinates. Divide that window's median positive squared radius by each point's squared radius, using a floor of one millionth of the median; clip this ratio to [1/16,16], then normalize the weights to mean 1 within the window. Store float32 weights. The normalization can move the final weights outside the pre-normalization clipping endpoints. This is one predeclared recipe, with no parameter sweep.

These weights use training labels only. Query and reference coordinates do not enter them. Duplicate/zero-radius fixtures and 32 complete dense witnesses per owner qualify the calculation. Float64 radius hashes, float32 radii, distributions, clipping rates and effective weighted sample counts remain available. The scientific quality evaluator retains its existing exact rank checks; the separate training-radius oracle has a predeclared floating-point tolerance.

Uniform weights must reproduce the original MSE updates exactly. Both actual architectures must pass exact model/Adam/RNG resume and canonical singleton/reordered/duplicate/reloaded inference checks. Baseline training error must reproduce H25's full 737,856-row summary exactly.

## Outcomes and interpretation

Use the same 1M clean references and 1,024 exposed development query families. Keep the six quality budgets, tails, zero recovery, source coverage, distance excess, inverse reachability, density/collisions, boundary and owner cohorts. Report teacher-neighbor retention, native coordinate error, error in units of the teacher's 15-neighbor radius, and root/sibling/version disagreement. Teacher-radius quartiles are descriptive evaluation cohorts; they do not define training weights or select a model. Whole-request timing includes source/PCA, overview lookup, routing and local placement, with three ordered observations per batch size.

Each new model has the unchanged primary guards versus H25: B15 lower confidence bound above 0.5 percentage points, B2000 lower bound at least−0.5pp and zero-B15 upper change at most 1pp. Separate teacher-preservation guards require all three fixed-budget lower bounds at least−0.5pp and the same zero guard. Mechanism, practical usefulness and promotion remain separate. Neither a failed guard nor an inconclusive interval rejects a technique family.

A resolution-weighted fit that improves dense-region fidelity while losing sparse-region recovery would identify an objective tradeoff. A deeper fit that improves both training approximation and unseen neighbor retention would support an architecture contribution at this coverage/work. Lower training error alone would leave generalization or target mismatch unresolved. No automatic continuation or unchanged retry follows either result.

## Resources and admission

Full proposed roster: **2.000 GPU-stage hours,14.300 CPU-core hours and 0.279 GiB** including shared metadata allowance. Bounds include failures, weight construction, four fits, projection, scoring, movement, comparisons and whole-request costs. Final model/Adam/RNG states and new 1M reference predictions are retained, allowing independent CPU evaluation.

The completed student-state retirement reclaimed about 0.27 GiB while preserving final inference weights, query predictions, labels and scientific results. Original optimizer snapshots and reference-cache containers are unavailable; reconstruction would need a new admitted execution. [Exact availability contract](closed-chart-retirement.md).

The first full forecast was 25.737/24 GPU-stage hours because it included all remaining H36 bounds; it also failed the fit-cutoff forecast. Those reservations cannot be replaced with an optimistic prediction of early completion. Reforecast after actual closure. Storage must include actual allocated blocks, every unfinished full reservation,0.2 GiB closeout and one additional 0.043 GiB materializing stage. Fit, numerical and final deadlines remain 1:13,4:13 and 5:13a.m. Eastern onOctober 31. The batch does not extend to obtain this comparison.

The exact prospective code review is [recorded locally](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/chart-resolution-depth-prospective-review-v1.json). The reviewed scientific registration and all 21 stages are now enrolled; the earlier deferred forecast remains part of the record.

The one-shot durable admission operation completed after both H36 terminal receipts. It grants no new GPU allocation before the fresh full forecast passes. Its operational registration SHA is `67d8e0de41f65f78955acd821af912324e206807bb556b5ad5c4c719a35b893f`. A failed admission remains unresolved with no automatic retry. The scientific sources and roster are frozen by that operation. [Living status](chart-resolution-depth.md).
