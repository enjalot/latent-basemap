# What the architecture program must distinguish

Coordinator working contract, October 30, 2026. This records the common scientific questions before selecting the future 48-hour portfolio. It supplements the [exploration framework](../../../guides/basemap-exploration-evaluation.md); it does not authorize execution or replace a track's exact recipe.

The central question is whether a richer internal computation lets a fixed, reusable model preserve useful source relationships in an overview and in named local views. A network may help through better features, more effective optimization, better routing, more local capacity, a useful training prior, or a different serving tradeoff. Those are different findings. An exact algebraic reduction of an attention or flow component does not show that it trains identically to a plain MLP, but it does identify a simpler explanation that deserves a fair comparison.

## Questions and the smallest useful contrasts

| Question | Contrast that can answer it | What would remain unresolved |
| --- | --- | --- |
| Does a higher-dimensional internal representation improve routing? | Learned2 versus learned32/64, with the same encoder body, source supervision, support and event schedule; compare source coverage at matched actual payload. | A learned32 versus PCA32 gain alone concerns supervised nonlinear features, not dimension. |
| Does a named chart help beyond filtering? | Unchanged overview coordinates versus local coordinates inside exactly the same memberships, against full-reference source truth. | This alone does not isolate chart conditioning from fresh local optimization. |
| Does chart conditioning itself help? | Constant-chart versus conditioned head with the same features, local events, weights and eligibility. | The advantage of shared versus separate heads requires another contrast. |
| Does attention add useful interactions? | Preserve the entire input/latent interface and replace the dynamic mixer with a comparably sized residual MLP. | Beating a differently compressed MLP may identify a bottleneck placement effect. Fixed-query attention may be gated pooling. |
| Does iteration help? | Nonlinear static head versus finite unroll with the same input information and objectives; separately test any tying constraint. | Lower internal energy or residual does not establish better source geometry. |
| Do display gradients improve a coarse representation? | Joint display+latent gradients versus continued latent learning with the display gradient stopped, from a common start. | Freezing all latent learning changes a second variable. Auxiliary geometry needs its own attribution. |
| Does a curved chart help? | Hold the learned curved code fixed and change its chart transformation; also compare equal-supervision Euclidean/radial alternatives where the claim requires them. | A new curved encoder and a new decoder together test a package. |
| Does transport improve a router? | Graph-informed served router versus the exact counterpart with the specified graph intervention removed, retaining shared upstream information, including hard decisions and payload tails. | Small soft energy, KL or balanced teacher masses do not certify hard routing. |
| Does a graph-derived target help? | Same network and common probes, with explicitly defined raw versus filtered targets. | A linear band mixer can fold into a head; this can be useful supervision without a novel inference operator. |
| Does overlap training improve navigation? | Joint charts versus the same independent charts with one prospectively named, bounded post-hoc transition family; use heldout correspondences, a scale-invariant seam score and source-geometry retention for a retained-fidelity claim. | Shrinking coordinates, restricting the post-hoc family, or changing memberships can explain an apparent win. The claim concerns the tested transition family, not every possible alignment. |

These are a menu of causal questions, not a demand that each two-hour screen run every control. Each admitted card chooses one primary question, retains its indispensable comparator, and labels the other questions open. Optional fits are removed before the decisive control is weakened. Matched parameters, active FLOPs and wall time are different comparisons, not three mandatory fit rosters. A post-hoc transition control specifies its input information, correspondences, regularization/conditioning constraints and work cap; it is not an unbounded search for an unbeatable baseline.

## Separate five kinds of size

Every result needs the following quantities, even if only one is varied:

1. **Distinct information exposed:** exact known-role union of PCA/basemap fitting, inherited parent supports, source-graph endpoints, router calibration, teacher labels and new training rows wherever identities exist. Separately disclose upstream encoder provenance, known counts and unknown identity overlap; do not sum overlapping or unknown counts as a distinct union. Basemap-unseen does not imply encoder-unseen. A 1M head on a 4M parent is not a 1M-total-information model.
2. **Training work:** attempted and successful updates, distinct positive edges and endpoint/family coverage, repeated positive/negative events, auxiliary/overlap events, and actual device time. Equal update counts do not imply equal information or FLOPs.
3. **Model capacity:** trainable and frozen parameters, active parameters per point, internal code dimensions, chart count and capacity per chart. A sparse architecture can have a large resident model and cheap active computation.
4. **Served population:** reference count, its density and composition, query support distance, and whether targets are the current population's neighbors or the original fixed targets.
5. **System state and work:** preprocessing, weights, support/search state if any, memberships, IDs, coordinate/code caches, indexes, loading, reference decoding and complete placement latency.

The proposed architecture screens primarily intervene on items 2, 3 and routing. They do not replace the support/density universality experiments already running. A 16-chart mechanism test at 1M references cannot establish useful window resolution at 100M: a perfectly balanced partition would still have 6.25M records per chart. Selected follow-ups must either test a bounded finer-resolution contrast at matched payload or leave that deployment question open.

## Compare a model at its actual serving contract

**F:** one frozen pointwise map. Canonical input, preprocessing and release version determine the coordinate. Invariance must be qualified for the actual numerical path, including singleton, reordered, mixed-batch and reload cases.

**A:** a frozen named atlas. Canonical input, release and chart ID determine a local coordinate; the router supplies admissible chart IDs. Record membership, overlap, fallback and missing-transition policies. A fixed chart coordinate can be persistent even when the default chart selector is discontinuous. A record in two charts has two addresses, not one globally comparable Euclidean coordinate.

**T:** a fitted layout on a particular population. Such a layout can diagnose attainable geometry or a teacher, but it cannot provide the unseen F/A result through a hidden refit or a changing arrival-batch solver.

Attention over a fixed learned memory can satisfy F. Attention over other arriving records generally changes the map when those records change. Fixed-step per-point optimization can satisfy F; a shared convergence test over a changing batch may not. A network that places one record cheaply still needs an explicit plan to decode, load and search the reference records of a view.

## Preserve the denominator

Use the registered source and map boundary-tie mass rules, exact source-top-15 truth and budgets B15/B250/B2000 plus 0.01%, 0.1% and 1% of the **full** reference population. Keep actual integer budgets and clipping. The fraction is not recomputed from a smaller window to make its result look comparable.

For each query/view report source-neighbor eligibility coverage C, unconditional recovered mass R, excluded mass 1−C and eligible-but-missed mass C−R. Report conditional R/C only when C>0. The identity

`1 − R = (1 − C) + (C − R)`

separates a routing limit from a geometry limit. A router can increase C while overloading a window; a decoder can increase R at fixed C. Both are useful, but they answer different questions. Report actual mean/p95/p99/max payload, overlap multiplicity and source/boundary cohorts. For a geometry-only contrast with identical query/reference identities, full-source truth and frozen eligibility sets, C must reproduce exactly. Freezing membership includes every upstream transformation used by the membership rule. Density comparisons can change current-neighbor C even under a frozen release. If reporting both a mean of per-query R/C and a ratio of summed masses, label these different estimands.

At increased reference density, retain both current-neighbor truth and the original targets' competition/rank diagnostics. The latter identifies distraction by added records; it does not replace current-neighbor utility. Do not compare a dense medium-2D result with a small-3D result and call it a dimension-only intervention.

## Surrogate improvements need an invariant interpretation

The first independent reviews found several concrete ways to win a proposed mechanism score without achieving its intended effect:

| Surrogate win | Counterexample or alternative explanation | Required interpretation |
| --- | --- | --- |
| Lower latent pair BCE | A uniform scale change lowers the loss while preserving every rank. | Better surrogate calibration unless a rank/coverage endpoint also moves. |
| Lower overlap MSE | A common coordinate shrink reduces residuals while preserving ranks and transition singular values. | Report similarity-invariant error plus absolute movement and radius drift. |
| Lower internal placement energy | A legal contractive correction reverses the correct source-neighbor ordering. | Energy is an implementation/optimization diagnostic, not a quality certificate. |
| Balanced soft router | Nearly uniform probabilities all have the same slightly largest logit. | Inspect hard assignments, margins, empty charts, coverage and load. |
| Accurate spectral replay | Replay uses a desired training row unavailable to the actual query attachment rule. | Test the actual attachment and separate attachment shift from student error. |
| Invertible hidden flow | Projection discards information or the flow changes neighborhood order. | Measure displayed geometry; ambient invertibility alone is insufficient. |

These are constructive limitations on specific inferences. They are not predictions that every learned model will exploit the failure, and they do not reject the architecture families.

## Selection without repeating the earlier narrow screen

An exploration can yield useful routing, local geometry, stable navigation, smaller state, faster placement, an informative negative result, or a diagnosed implementation failure. It need not improve every score to merit a bounded follow-up. Keep implementation validity, mechanism evidence, application utility and promotion as separate decisions.

The existing planning defaults remain 0.5 percentage point tight-recall change, 10% relative mechanism-error reduction and 20% work/byte reduction, applied only to a valid and meaningful endpoint. Each card must prospectively define its harm limits and full contrast family. A claim of improved navigation with retained fidelity requires geometry non-inferiority; an interval merely overlapping zero is not evidence of retention. A navigation/geometry tradeoff or uncertain retention can still be reported as an informative finding. A raw surrogate threshold cannot substitute for the intended scale-invariant or source-order measurement.

At the first checkpoint, a promising mechanism with uncertain utility can receive one bounded diagnostic that names the uncertainty it will resolve. That diagnostic is inside the allocated budget, with the framework's 15% ceiling; it is not automatic extra funding. A comparison with inadequate distinct exposure, an active learning curve, a missing decisive comparator or an infeasible full forecast is respectively underexposed, optimization-limited, attribution-limited or resource-limited. None is a family rejection.

Within-track paired comparisons are primary. Absolute cross-track scores are descriptive unless input information, population, objective, eligible set and work are matched. Query-family intervals condition on the fit, support draw and source roles. One fit cannot establish seed or support robustness. Later selection must acknowledge that it used exposed development results; a protected confirmation role remains separate and is not opened by this planning session.

## Cost accounting before execution

The future program has **48 GPU-stage hours in aggregate**, including failed attempts, compilation/cost qualification charged to GPU, fitting, GPU projections and diagnostics. It is not a promise to finish in 48 wall-clock hours. CPU/search/scoring work, host memory and disk need their own explicit envelopes. No track's conditional deeper request is an entitlement.

A cost-only pilot must forecast the entire mandatory contrast at its declared exposure and scoring scope. It may measure throughput and memory on training/calibration inputs; it must not use development quality to silently change the roster. Reuse a producer once in the resource ledger while attributing its full inherited information to every descendant. Keep all attempted work in the ledger.

The active campaign has little disk headroom near its free-space floors. The eventual execution handoff must recheck final campaign artifacts, leases and available resources, use existing compatible graphs, stream evaluation where possible, and specify per-volume scratch and retention. This research session neither reserves the GPU nor deletes another campaign's artifacts. Final baselines must be refreshed after the currently running universality campaign closes.
