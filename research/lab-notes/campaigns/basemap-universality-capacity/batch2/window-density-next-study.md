# Next investigation: grow the population of the reusable atlas

**Draft only. Not registered, admitted or executed.** This is the next resource review after the wider MONET fit and the currently registered studies release unused reservations. It must not consume resources merely because those reservations are expected to shrink.

The main missing comparison is actual window-map quality at more than262,144 references. H10 measures seams and H11 measures coverage ceilings; neither establishes that a reusable local map retains useful detail at one or four million unseen points. Extending the existing maps is more directly relevant to the population-scaling goal than immediately tuning another placement parameter.

The concrete 33-stage implementation is now prepared in [the one-million study plan](window-population-plan.md), with full bounds of30.856CPU-core hours,0.678GPU-stage hours and0.15GiB. It was subsequently registered as `UC-B2-H12-window-population-v1` after completed stages released enough full reservations. The linked plan records the admission and immutable identity.

## Initial investigation at one million

Keep the H5 native2D overview,16 windows,65,536 training support, local fits and point-placement rules fixed in OpenAlex and MONET. Use the existing density-development subset of1,024 query families, frozen by identity before outcomes. The source truth for all original queries at1M and4M already exists from H6; no new target construction or fit is needed. Its qualified CUDA-FP32 source arithmetic must remain explicit and separate from the neural full-corpus study's CPU-FP64 truth.

Four window-scoped coordinates preserve the main identifiability controls:

1. Original overview coordinates, filtered to the owner window.
2. The same overview training coordinates interpolated through owner-window source anchors.
3. Native local-chart barycenters using those same anchors and weights.
4. The existing H7 attraction-only placement in the same native local chart.

These distinguish candidate restriction, anchor/insertion changes, learned local geometry and the arrival objective. The unfiltered native overview's H6 current1M profile can be reused on exactly the same query subset. Do not compare a1,024-query new profile to its old4,096-query aggregate.

Use the persisted raw native-chart coordinates for the matched barycenter/attraction pair. H5 also stores aligned chart coordinates; changing between raw and aligned frames can alter FP32 ties. Verify the raw-coordinate prefix against retained artifacts and score a small262K bridge where necessary. Do not silently equate real-arithmetic invariance with bitwise rank invariance. Unrestricted distances across raw local frames are undefined here.

Project only the admitted1M prefix initially. Preserve every existing query and the original262K point coordinates exactly, plus order/singleton/mixed/duplicate/reload checks. Freeze both current1M targets and original262K targets under1M competition. Reuse qualified source truth through explicit canonical-ID bindings. Candidate coverage, excluded/eligible-missed mass, all six quality budgets, zeros, inverse-budget tails, source-distance excess, per-window density and cohorts remain mandatory. Report coordinate generation and scoring costs separately from the existing complete serving benchmarks.

A useful initial roster should cost roughly30–35CPU-core hours and less than one GPU-stage hour at full bounds, with about0.15GiB new storage. These are planning estimates, not admission. Exact jobs, calibration formulas, retained global controls, frame bridge and all dependencies must be finalized and forecast together before registration. Existing262K attraction scores took236s in OpenAlex and413s in MONET for4,096 queries; this is evidence for conservative score budgets, not a promise of linear scaling. Timing calibration must never choose a favorable model or query subset.

## Later four-million extension

If time and the complete enrolled budget permit, extend the same maps and query identities to4M references. Compare current4M targets with fixed1M targets, using the already completed H6 truths and matched global controls. Keep the initial262K→1M and subsequent1M→4M fixed-target estimands distinct.

The existing262K timings suggest that4M ranking could be substantial even with1,024 queries. A conservative larger roster may need around100CPU-core hours at full bounds, including calibration guards, plus bounded coordinate generation. It therefore waits for actual released reservations and a concrete deadline/storage forecast. Preserve the1M study as informative if4M cannot be admitted; an unrun4M comparison remains unresolved.

This extension adds candidate density, not more training examples or a new map version. If quality falls at unchanged coverage, it implicates competition and placement/geometry within the available candidates. If coverage changes, retain that contribution separately. A comparison of3D charts in the stronger overview partition remains another independent question; the existing3D arrival results concern source windows and cannot answer it.
