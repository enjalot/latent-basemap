# M3: when does internal diffusion help a fixed 3D map?

**Original numerical and application roster complete, 2026-11-02T16:30:01.741159+00:00. Independent report-inclusive review pending.**

The six-step operator O6 improves useful neighborhoods over the residual MLP on MONET, including the registered tight-budget benefit. Its tight-budget advantage over attention is uncertain. OpenAlex shows almost no B15 separation among the three fresh arms. Neither source meets the registered requirement to beat both controls. This is a completed finite comparison with source- and budget-dependent utility, not a rejection of internal diffusion or persistent global maps.

[Campaign entry](../README.md) · [full descriptive profiles](B-M3-two-source-full-profiles-20261102.md) · [mechanisms and auxiliary geometry](B-M3-mechanism-and-auxiliary-20261102.md) · [remaining-consumer review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m3-remaining-consumers-scientific-review-v1.md).

## What did we test?

O6 performs six input-conditioned nonlinear diffusion steps over 32 private slots, each with 16 channels. A2 mixes the same-information slots through two attention blocks; M256 uses a residual MLP. They share the registered source information, initialization policy, objective and 3D output boundary. Each is a fixed function from one canonical 768D embedding to one 3D coordinate. Placement does not search the reference corpus or fit a layout at query time. The internal slots are computation inside that function, not displayed map dimensions.

All six source/arm fits completed 59,626 successful updates, retaining the original 50,000 and final products, under the unchanged 650,874-update learning-rate schedule. There were 115 skipped AMP attempts across the fits; those attempts are counted in cost. The common policy does not imply identical realized event histories after arm-specific skips. All accepted positive-incident rows and directed graph weight were exposed by both checkpoints; frequencies remain unequal, and this does not establish convergence. [Training and cost record](B-M3-six-fits-complete-20261102.md) · [exposure record](B-M3-exposure-20261102.md).

Each candidate fits 1M existing source embeddings and the existing graph. F0 is the inherited 4M-support, longer-trained context map, not a matched control or teacher. MONET's disjoint inherited 6M PCA makes known candidate/F0 fitting-information unions 7M/10M; OpenAlex's known unions are 1M/4M. Upstream encoder exposure and historical PCA production cost remain unknown.

The primary evaluation uses 4,096 exposed development query families against 1M clean references on each source. Twelve source-truth panels and 24 full profiles also preserve calibration, fitted512 and unseen512 comparisons against clean/training references; unseen512 is a subset of development, not independent confirmation. Source truth uses ordered FP64 L2 on canonical FP32 inputs before the candidates' registered FP16 round trip. Complete exact ties, family/self exclusions and fractional mass are retained. No confirmation or sealed reserve was opened.

## What changed, and how certain are we?

The original 65,536 paired family resamples are complete for every marginal and both contrasts on each source. Intervals below are **pointwise 95%**, conditional on these fitted models, supports and query-family populations. They are not simultaneous, multiplicity-adjusted, seed/support robustness or a pooled two-source conclusion. All 45 mean metrics, nine quantiles and separately labeled differences of marginal quantiles are preserved in the [literal interval export](../figures/m3-full-uncertainty-20261102.csv) and original sample archives.

![Full primary profile and matched contrasts](../figures/m3-primary-quality-20261102.png)

[SVG](../figures/m3-primary-quality-20261102.svg) · [PDF](../figures/m3-primary-quality-20261102.pdf) · [plotted values](../figures/m3-primary-quality-20261102.json). The figure was visually inspected; labels, source rows, F0 context and pointwise bands are readable. It shows the primary population, not all tails or cohorts.

Recovered source-top15 mass, percent; zero is the percentage of queries recovering none at B15:

| Source | Map | B15 | B100 | B250 | B1000 | B2000 | B10000 | Zero B15 |
|---|---|---|---|---|---|---|---|---|
| openalex | O6 | 3.337 | 15.124 | 27.023 | 49.224 | 58.535 | 73.081 | 67.871 |
| openalex | A2 | 3.353 | 14.961 | 26.763 | 48.760 | 58.314 | 72.760 | 68.311 |
| openalex | M256 | 3.330 | 14.803 | 26.418 | 48.115 | 57.695 | 72.829 | 68.164 |
| openalex | F0 | 4.757 | 20.148 | 33.643 | 54.728 | 62.424 | 74.492 | 60.059 |
| monet | O6 | 9.604 | 37.158 | 56.258 | 77.842 | 83.114 | 88.156 | 41.846 |
| monet | A2 | 9.409 | 35.900 | 54.456 | 76.411 | 82.215 | 88.091 | 43.213 |
| monet | M256 | 8.639 | 33.854 | 52.383 | 76.175 | 82.493 | 88.516 | 45.361 |
| monet | F0 | 12.054 | 44.033 | 63.594 | 82.046 | 85.858 | 89.998 | 33.862 |

O6-minus-control changes in percentage points, with pointwise 95% intervals:

| Source | Control | Budget | Difference [interval] |
|---|---|---|---|
| openalex | M256 | 15 | +0.007 [-0.205, +0.220] |
| openalex | M256 | 100 | +0.321 [-0.145, +0.781] |
| openalex | M256 | 250 | +0.605 [+0.044, +1.167] |
| openalex | M256 | 1000 | +1.108 [+0.501, +1.715] |
| openalex | M256 | 2000 | +0.840 [+0.257, +1.426] |
| openalex | M256 | 10000 | +0.252 [-0.264, +0.773] |
| openalex | A2 | 15 | -0.016 [-0.223, +0.192] |
| openalex | A2 | 100 | +0.163 [-0.278, +0.605] |
| openalex | A2 | 250 | +0.260 [-0.280, +0.801] |
| openalex | A2 | 1000 | +0.464 [-0.135, +1.061] |
| openalex | A2 | 2000 | +0.221 [-0.365, +0.809] |
| openalex | A2 | 10000 | +0.321 [-0.213, +0.859] |
| monet | M256 | 15 | +0.965 [+0.602, +1.330] |
| monet | M256 | 100 | +3.304 [+2.594, +4.009] |
| monet | M256 | 250 | +3.875 [+3.132, +4.626] |
| monet | M256 | 1000 | +1.667 [+1.012, +2.319] |
| monet | M256 | 2000 | +0.620 [+0.023, +1.217] |
| monet | M256 | 10000 | -0.360 [-0.889, +0.166] |
| monet | A2 | 15 | +0.195 [-0.166, +0.557] |
| monet | A2 | 100 | +1.258 [+0.570, +1.943] |
| monet | A2 | 250 | +1.802 [+1.068, +2.534] |
| monet | A2 | 1000 | +1.431 [+0.768, +2.096] |
| monet | A2 | 2000 | +0.898 [+0.278, +1.525] |
| monet | A2 | 10000 | +0.065 [-0.509, +0.640] |

MONET O6 passes the complete M256 gate: B15 gain at least 0.5 points with a positive lower interval, both broader-budget noninferiority guards, and the zero-recovery guard. Its A2 B15 difference is +0.195 points [−0.166, +0.557], so the necessary point margin is unmet and the direction remains uncertain. On OpenAlex neither control gate passes. Both B250/B2000 guards pass, but the zero-B15 guard does not; those intervals cross zero and the guard threshold, so unmet noninferiority is not demonstrated harm. The original cheaper-at-equivalent-quality trigger was withdrawn and is not revived by timing results.

MONET's B100–B2000 O6 differences against both controls have pointwise intervals above zero. OpenAlex's B250/B1000/B2000 differences against M256 do too; none of its six differences against A2 excludes zero. All four B10000 intervals cross zero. These conditional observations identify useful operating ranges without claiming uniform dominance.

## Do central gains hide poor tails?

Coverage is one and excluded mass zero for these global maps: this comparison concerns ordering, not window eligibility. O6 has a lower inverse-50% median than both controls on both sources. Its MONET mean and p95 are descriptively worse than M256, but the differences remain uncertain. Every displayed marginal-p95 contrast interval crosses zero.

Below, zero recovery uses percentage points; inverse-50% budgets use candidate counts. The last two columns are **differences of marginal quantiles**, not quantiles of per-query differences.

| Source | Control | Zero B15 delta [CI] | Inverse50 mean delta [CI] | Marginal median delta [CI] | Marginal p95 delta [CI] |
|---|---|---|---|---|---|
| openalex | M256 | -0.293 [-2.051, +1.465] | -1123.4 [-3490.2, +1199.4] | -106.0 [-182.0, -36.0] | -5495.0 [-21209.0, +13807.0] |
| openalex | A2 | -0.439 [-2.148, +1.270] | +1569.9 [-775.3, +3965.6] | -71.0 [-154.0, -1.0] | +10745.0 [-5063.0, +29546.0] |
| monet | M256 | -3.516 [-5.273, -1.733] | +1764.3 [-910.3, +4470.3] | -42.0 [-52.0, -29.0] | +12781.0 [-7304.0, +31543.0] |
| monet | A2 | -1.367 [-3.174, +0.415] | -383.6 [-3407.3, +2639.9] | -19.0 [-29.0, -8.0] | -1927.0 [-25871.0, +18051.0] |

The full profiles retain source-distance excess, normalized excess, all six-budget zero rates, five inverse targets, nine quantiles, 27 cohorts and population counts. [Profile summaries CSV](../figures/m3-full-profile-summaries-20261102.csv). Cohort and fitted/unseen summaries remain descriptive at their recorded scope; a fitted512/unseen512 difference is not a paired causal generalization estimate. This card does not vary reference density; the campaign's separate fixed-map 1M/4M study addresses that question.

## What does the mechanism evidence establish?

On the original 8,192 calibration rows, mean O6 energy falls from 205.719 to 133.364 on OpenAlex and 140.920 to 103.016 on MONET. Slot range checks pass, and the mean residuals are below 1e−7. The final successive-step certificates remain nonzero. Energy averages do not prove every row descends or that six steps converge. Zero-step and collapsed-slot interventions alter output coordinates, establishing conditional dependence of this fitted decoder on the slot computation; they do not establish a training-time necessity or a causal quality gain. Average per-slot effective rank is higher for O6 than the controls, which is not evidence that all of that variation is useful.

The separate 2,048-row auxiliary panel has mixed QNX/RNX/trustworthiness/continuity orderings across sources and neighborhood sizes. It supports neither a uniformly superior metric nor a replacement for the full-million-reference result. [Complete original diagnostic tables](B-M3-mechanism-and-auxiliary-20261102.md).

The bounded initial A2 diagnostic distinguishes a numerical issue from a scientific outcome. At backward scales 1024 and 256, both sources have 32/32 finite sampled parameter-gradient observations, where the old scale 65536 had 24/32 nonfinite observations. Forward losses, radii, fog and objective terms match the old records exactly, with zero optimizer updates. New-scale initial weights/events match one another; the old audit lacks those digests, so old-versus-new identity relies on deterministic construction plus exact saved forward observations. This supports a backward-scaling contribution on those initial packs, not whole-fit conditioning, exact gradient-vector accuracy or an explanation of the final quality difference. All original overflow and skip evidence remains preserved.

## Can the resulting maps be served?

All eight source/map products pass their original canonical-input GPU and CPU serving checks: saved/reloaded outputs, empty/duplicate/reordered batches, the 4,096-row boundary and inserted-prefix composition. The independent FP64 CPU comparison covers 64 calibration points under the registered tolerance; it is not an all-input or derivative proof. Forty separate-population collision scans found no exact output collision between distinct canonical inputs. MONET training has 19 duplicate-address groups per map, all identical canonical inputs; no general injectivity or near-collision conclusion follows.

Warm placement observations include copies, fixed 4,096-row padding and synchronized returned CPU FP32 coordinates. They use 32 different singletons and three 8,192-row batches on this machine; source/PCA, loading, initial compilation, encoder, network and browser work are outside warm timings. First-call compilation and separate interpreter-inclusive stored-source/PCA observations remain in the projection artifacts. Cache state is uncontrolled. CPU singleton cost is strongly affected by padding; these measurements do not establish an intrinsic architectural latency floor.

| Source | Map | CPU singleton median ms | CPU p95 ms | GPU median ms | GPU p95 ms | CPU batch rows/s | GPU batch rows/s |
|---|---|---|---|---|---|---|---|
| openalex | O6 | 381.16 | 385.32 | 2.625 | 2.948 | 10646 | 724526 |
| openalex | A2 | 386.58 | 390.61 | 2.370 | 2.396 | 10482 | 796416 |
| openalex | M256 | 338.80 | 341.18 | 1.965 | 2.016 | 12053 | 757238 |
| openalex | F0 | 210.98 | 212.13 | 0.890 | 0.918 | 19082 | 1059322 |
| monet | O6 | 382.56 | 387.03 | 2.580 | 2.638 | 10526 | 727999 |
| monet | A2 | 399.98 | 402.95 | 2.377 | 2.489 | 10133 | 695864 |
| monet | M256 | 350.65 | 353.74 | 1.970 | 2.037 | 11712 | 883626 |
| monet | F0 | 215.00 | 217.40 | 0.889 | 0.931 | 18837 | 1046742 |

The full application check serialized/reloaded 16 separate full-1M indexes and executed 245,760 six-budget payload roundtrips across the 24 profiles. Actual pass fields preserve top15 IDs/distances, exclusions, requested/actual budgets and complete boundary ties. The saved 3D query enters search after neural placement; these search timings must not be presented as end-to-end input-to-result latency.

| Source | Map | One product files + index MiB | Index build s | B15 search median ms | B15 p95 ms | B10000 median ms | B10000 p95 ms |
|---|---|---|---|---|---|---|---|
| openalex | O6 | 82.48 | 0.225 | 0.055 | 0.067 | 2.786 | 2.997 |
| openalex | A2 | 82.52 | 0.222 | 0.057 | 0.063 | 2.917 | 3.115 |
| openalex | M256 | 83.97 | 0.234 | 0.056 | 0.064 | 2.906 | 3.130 |
| openalex | F0 | 81.47 | 0.224 | 0.055 | 0.062 | 2.861 | 3.105 |
| monet | O6 | 82.48 | 0.226 | 0.055 | 0.061 | 2.833 | 3.184 |
| monet | A2 | 82.52 | 0.223 | 0.055 | 0.061 | 2.820 | 3.135 |
| monet | M256 | 83.98 | 0.216 | 0.054 | 0.061 | 2.783 | 3.119 |
| monet | F0 | 81.47 | 0.228 | 0.054 | 0.061 | 2.817 | 3.204 |

All six budgets retain search/encode/decode median, p95, p99 and maximum observations, and payload mean/median/p95/p99/maximum. Payloads contain 20 bytes per returned row plus their frame header: primary O6/A2/F0 means are about 802–803 bytes at B15 and 200,510–200,511 at B10000; M256's name adds two bytes. Complete boundary ties can exceed a requested budget even though none did in these real observed panels; the tied synthetic case verifies that rule. The per-product union includes model/source files, 3D reference coordinates, IDs/families and one index. It excludes the framework/OS, research optimizer state, graph and high-dimensional cache. MONET's optional pre-canonical PCA is a separate 4,725,250-byte dependency. Serialized indexes were repeatable scratch and retired after checked reload. Aggregate index bytes are not concurrent live memory, a minimal package or a whole-installation measurement. [OpenAlex application](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m3/openalex/index-application-v2/result.json) · [MONET application](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m3/monet/index-application-v2/result.json).

## What did the computation cost, including failures?

Six full fits occupied 4.409445 GPU-stage hours. The complete recorded M3 charge snapshot at 2026-11-02T16:30:01.741159+00:00 is 4.641972 GPU-stage and 11.936747 CPU-core hours, before this publication and its pending final review. These totals preserve historical conservative accounting where present; they are not all directly measured CPU. Qualification, failed attempts, construction, evaluation and administration remain distinct receipt entries, and inherited sources are not charged again. A separate unmeasured external benchmark allowance of 1,800 GPU and 1,800 CPU seconds remains disclosed; it is neither an exact receipt nor a proven upper bound. [Campaign external-cost evidence](../external-speedup-accounting-20261102.md).

Both first uncertainty consumers timed out after preserving four complete marginal distributions. Their 2,597.272661 CPU seconds remain charged. Successors authenticated and reused those complete components, then computed both full original contrasts; partial contrasts were not treated as complete. Both first index consumers failed on a metadata key and cost 8.744708 CPU seconds; the repaired consumers read the existing separate query-identity bindings. Neither failure changed scientific choices or rejected a branch. The unstarted first figure specification is explicitly superseded with no numerical execution. The complete forecast after these repairs remained 24,615.600997 GPU / 74,615.538343 CPU seconds, within the card's 25,200/86,400 caps; forecasts are not spending receipts.

## What remains unanswered, and what would distinguish explanations?

Implementation validity is supported within the tested numerical and serving boundaries. Mechanism evidence establishes active slot mixing, finite-state behavior and conditional coordinate dependence. Application utility is positive against the MONET MLP in several operating ranges, while the required advantage over both controls is unestablished. Promotion readiness remains unassessed; protected confirmation is closed.

A discriminating next experiment would hold a useful trunk, source information, fitting support and display head policy fixed while comparing operator, attention and MLP mixing across both datasets. Persistence of the MONET advantage would support an effect of the tested mixing package conditional on that representation; loss of the advantage would leave representation/training interactions as candidates, without proving which caused it. A step-count comparison with matched successful work and measured full evaluation cost would test whether six steps are a useful compute allocation. Either changes the question and needs a new identity and complete forecast. Neither is silently admitted by this result, and simply extending the current horizon would not isolate these causes.

All original artifacts and reproducible worker commands are bound through [the completion evidence](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-original-roster-complete-v1.json). Earlier interim and progress reviews are reused rather than repeated. Final report-inclusive independent review and the separate campaign resource/artifact synthesis remain outstanding at publication.
