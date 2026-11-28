# Sampling connector cores separately from nearby dense groups

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/axial-core-v1`

**Machine:** GSV. **Date:** September 12, 2026. **Status:** completed CPU diagnosis; no new training, quality gate, or model promotion.

The frozen axial recipe identifies a narrow, supported connector section in the gym case. It abstains on the mixed and clothing cases at its primary setting. The new gym core-bin sample is strongly supported by encoder neighbors, yet the old strict detector flags none of those points. Its straight-probe support condition is the failing component. This separates a sampling/detection problem from a demonstrated mapping error.

## Recipe frozen before this extraction and quality scoring

[`recipe.json`](recipe.json) was written before inspecting axial occupancy or scoring new queries (SHA256 `b299b427e1397959272b8c792084a3f399faafc5fd18f62b92e5d10c7ea8712e`). This is an exploratory recipe within previously selected cases, not a preregistration of the entire research program.

Used the unchanged selecting-head rectangles from support-v2: axial position within ±3 original r32 and transverse position within ±.5 r32. Every original corridor ID is retained. Split each rectangle into 16 equal axial bins. A primary core bin must:

- Exclude the first and last two bins and contain at least 64 rows.
- Have transverse p90−p10 width at most .6 original r32.
- Have a denser occupancy peak on each side, with each peak at least twice its count and at least 128 rows; every intervening bin must contain at least 64 rows.

The comparison groups are those flanking occupancy peaks. Sampled 48 new rows per role, allocating equally across eligible bins before drawing uniformly within each bin. Original 200K reference rows and the historical 288 queries/controls are excluded. These are **bin-balanced descriptive means**, not occupancy-weighted corpus estimates. Sampling is at bin level; it does not certify each selected row as lying on an exact one-dimensional centerline.

Where no primary core exists, sampled the two largest occupancy bins as **context only**. No favorable sensitivity threshold replaces the frozen primary result.

![Frozen occupancy and transverse-width diagnosis](2026-09-12_band-axial-core-extraction.png)

| Case | Primary core bins, zero-based | Core-bin rows | Dense flank/context bins | New sample |
|---|---|---:|---|---|
|3: gym|3, 4, 5|6,465|0, 9|48 core + 48 group|
|4: mixed|none|—|3, 4, context only|48 group|
|10: clothing|none|—|2, 3, context only|48 group|

Gym core bins contain 2,353 / 2,084 / 2,028 rows, versus 6,535 and 5,301 in the two flanking bins. Their transverse widths are .267 / .279 / .288 original r32. This gives a real geometric distinction inside the same frozen window.

The mixed case's low-occupancy interior bins are generally broad transversely at the primary resolution; the clothing window is dominated by a dense group and lacks a qualifying narrow two-flank section under this rule. These are primary-rule abstentions, not findings that no band exists anywhere in either region.

## Geometry sensitivity

Before quality scoring, also computed the frozen geometry-only grid of 12/16/24 bins, occupancy ratios .25/.5/.75, and transverse widths .4/.6/.8. Every result is retained in `extraction.json`.

At the primary ratio .5 and width .6, the numbers of candidate bins are:

| Case | 12 bins | 16 bins, primary | 24 bins |
|---|---:|---:|---:|
|Gym|1|3|5|
|Mixed|2|0|4|
|Clothing|0|0|1|

Gym retains a candidate section across these resolutions. Mixed and clothing are sensitive to bin placement and resolution: some alternatives can capture thin portions or group edges that the primary bins do not. The two excluded edge bins also represent a different physical fraction at different resolutions. No absence or prevalence conclusion follows from their primary zeros. No alternative cohort was scored as a substitute.

## Encoder support and matched-head quality

Scored all 192 new queries against the identical 200K reference using normalized full1536-D DINO neighbors. Original selecting-head coordinates already exist. The three card013 heads reuse their previously completed reference projections; only the new query projections are computed.

For the gym core-bin sample, **97.78% of encoder-k60 mass belongs to the union of the two existing endpoint supports**, including 68.40% shared mass. Dense flanks have 99.13% union support. These support sets originate from map-selected endpoint seeds; they establish representation support around those seeds, not calibrated semantic ambiguity or independent cluster discovery.

| Gym core-bin sample | B15 | B63 | B250 |
|---|---:|---:|---:|
|Original selecting 2M head|.4236|.9403|.9750|
|Card013 baseline|.4750|.8139|.9528|
|Card013 actual radii|.3972|.8778|.9611|
|Card013 shuffled radii|.4111|.8944|.9889|

Within the matched card013 arms, actual radii improve B250 by .83 points against baseline but lose 2.78 points against shuffled. They lower B15 by 7.78 points against baseline while increasing B63 by 6.39 points. This is a budget-dependent tradeoff, not a uniform sharpening benefit. The original 2M head is an operational comparator, not a matched treatment arm.

The context-only samples remain separate: mixed-group B250 is .9014 / .9125 / .8722 for baseline / actual / shuffled; clothing-group values are .9528 / .9556 / .9458. Their encoder-k60 mass outside both old endpoint supports is 99.79% and 100%, respectively. They describe the sampled dense groups; neither is evidence about an unobserved primary connector core.

## Why the old strict detector misses this connector sample

On the original gym head, the new core-bin rows have mean local k32 linearity **.952**. Of 48 rows:

- 44 pass the k32 thinness threshold.
- All 48 pass k96 thinness and the balanced-sides condition.
- 33 pass the denser-probe contrast threshold.
- **Zero pass the ±4r32 straight-probe support test.**

The final strict count is consequently 0/48 for core-bin rows, while it is 19/48 for dense-flank rows. See `strict-detector-breakdown.json`. A zero strict count is uninformative about absence here. This diagnoses which measurement condition fails; it does not yet establish whether curvature, extrapolation distance, or another geometric factor causes the probe misses. No detector threshold was changed.

## Fixed contact panels from existing local thumbnails

Selected 12 evenly spaced axial ranks per sampled role before opening any images. Their original thumbnail byte ranges were already cached in local MONET blobs; **no downloads or network requests** were used. The exact rows, offsets, and byte hashes are retained.

![Gym connector-bin representatives](2026-09-12_band-axial-core-case3-core-contacts.jpg)

The fixed gym-core panel shows gym interiors and equipment. Its flanking panel includes similar rooms and isolated exercise-product photographs. This is consistent with broad thematic continuity, without establishing the meaning of every row or a causal explanation for the band's shape.

- [Gym flanks](case3-group-contacts.jpg)
- [Mixed-case dense groups](case4-group-contacts.jpg): predominantly horses, including statues/art, in the inspected panel.
- [Clothing dense groups](case10-group-contacts.jpg): predominantly people modeling outerwear in the inspected panel.

These are observations of fixed small panels, not validated labels for whole bins. They reinforce why the original spatial endpoint labels should not define the meaning of all content within a corridor window.

## Provenance, limits, and next measurement

The historical 288-row cohort is unchanged. `cohorts.npz` names this new 192-row cohort separately; full corridor IDs, axial/transverse coordinates, bin counts, geometry sensitivity, neighbors, truth, per-query metrics, and projected XY are retained. Recipe/source/input hashes are recorded throughout.

Card013 training membership uses the previously verified mapping from full-corpus positions in the original-pool prefix to that pool's draw positions. **One clothing context query is in training; the other 191 queries are outside training.** Primary results retain the fixed sample rather than silently dropping that row. No unrelated numeric namespaces are joined.

`audit.json` passes **89 checks**, including independent occupancy/rule reconstruction, exact seeded sampling, history exclusion, full aggregate arithmetic, and exhaustive 200K-reference neighbor checks for four representative queries. Checked encoder neighbor sets and ordering match exactly. Scoring peaked at **2.16 GiB RSS**, with two CPU threads and a 4 GiB cap. No shared scorer, runtime, or site was changed. No GPU was used.

The next measurement should trace the occupied connector path and inspect where the fixed straight probes leave it, while keeping these core-bin and flank IDs frozen. That would test the failing geometric condition directly. It should precede treating any strict-count reduction as evidence of band removal. Current results support a coherent gym connector and reveal sensitivity in how other apparent corridors are sampled; they do not identify a universal band mechanism or alter card013's canonical no-promotion result.

## Fixed samples across six existing large heads

The same 192 rows are now scored across all six available large heads, with the same 200K reference and encoder-k15 truth. This extends the descriptive comparison; selection remains frozen in the original selecting-head windows. No new rows were chosen from another head's apparent bands.

For local shape, take each query's nearest 32 or 96 reference points in the head's **actual coordinate dimensionality**, center those neighbors on their own mean, and calculate the largest covariance eigenvalue divided by the covariance trace. A line approaches 1; the isotropic baseline is 1/2 in 2D and 1/3 in 3D. The saved arrays also include `(dimension × ratio − 1)/(dimension − 1)` to make that baseline difference explicit. This neighbor-centered covariance definition is reported separately from the legacy detector's thinness calculation. Neither measure alone is a quality score. Each head has its own nearest map neighbors, so these are not covariances of one fixed neighbor population.

| Gym core-bin sample, n=48 | B15 | B63 | B250 | Median shape k32 | Median shape k96 |
|---|---:|---:|---:|---:|---:|
|2M full, 2D|.4236|.9403|.9750|.9621|.9872|
|6M full, 2D|.3542|.9403|.9903|.9814|.9783|
|6M PCA, 2D|.4264|.9417|.9931|.9704|.9946|
|12M PCA, 2D|.3903|.9222|.9750|.9400|.9857|
|6M PCA, 3D|.4486|.9347|.9736|.9899|.9942|
|12M PCA, 3D|.4486|.9333|.9597|.9771|.9762|

![Same gym samples across six large heads](2026-09-12_band-axial-core-large-head-comparison.png)

The gym core stays strongly line-shaped across the six heads, including the true 3D neighborhoods. The 12M PCA 2D head has lower local concentration than the 6M PCA 2D head on these rows, but its B250 also falls **1.81 percentage points**, from .9931 to .9750. Lower concentration therefore does not establish better neighborhood retrieval. The 3D twins increase B15 on this core relative to their corresponding PCA 2D heads, while decreasing B250; an extra dimension does not automatically remove this connector's line structure.

The context-only samples behave differently. Clothing-group B250 increases from .9306 to .9611 for the 6M PCA 3D twin (**+3.06 points**) and from .9278 to .9514 for the 12M twin (**+2.36 points**). These are dense-group observations, not evidence of a successfully removed clothing connector. Across all six heads, mixed-group B250 ranges from .9236 to .9389. Complete per-query B15/B63/B250 and both shape scales are saved in `large-head-per-query.npz`; `large-head-result.json` includes paired same-row contrasts against each corresponding PCA 2D head and between the PCA 6M/12M heads. Differences are descriptive, without confidence intervals or promotion tests.

Training membership differs across the existing heads:

| Fixed sample, each n=48 | Nominal 2M draw | 6M draw | 12M draw |
|---|---:|---:|---:|
|Gym core|2|5|9|
|Gym flanks|1|3|5|
|Mixed context|2|2|6|
|Clothing context|1|4|4|

PCA and full heads at the same rung, and their 2D/3D twins, use the corresponding draw membership. Membership is joined through verified full-corpus positions, with all 200K existing survey membership labels reproduced before joining the new queries. The original nominal 2M draw actually contains **2,008,321 rows**, as recorded in both its own manifest and the 6M nested-membership manifest. An initial exact-2,000,000 preflight assertion stopped before scoring and was corrected to those manifests; the prior script is preserved. Head size, training coverage, and recipes differ, so these comparisons do not isolate the causal effect of training size or output dimensionality.

`large-head-audit.json` passes **451 checks**, including 24 independent exhaustive 200K-reference map-neighbor order checks and independently computed covariance ratios, all aggregate and paired-contrast summaries, and membership-count arithmetic. Scoring used existing complete coordinate artifacts, no new inference or GPU. Extension scoring peaked at **1.40 GiB RSS**; the independent audit peaked at **1.19 GiB**. The CPU and memory caps stayed unchanged. These small, deliberately selected windows cannot estimate global band prevalence or establish that the 12M head has fewer bands overall.
