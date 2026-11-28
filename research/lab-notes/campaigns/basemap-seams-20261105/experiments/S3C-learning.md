# S3C: radial normalization does not explain the remaining seam jumps

Complete two-source interpretation, 2026-11-06T02:48:08.640727+00:00.

**Holding the original crossing location and pair of heads fixed, unit normalization leaves substantial disagreement on both sources.** Relocating crossings along the normalized path changes some tail summaries, but it also changes locations and occasionally head pairs. Those are distinct effects. The source-support check adds a qualification: selected MONET crossings remain angularly farther from training points than calibration queries; OpenAlex is much closer to its calibration distribution. Neither establishes natural arrival frequency.

[Registration](../registrations/S3C-v1.json) · [OpenAlex full result](/data2/latent-basemap-research/seams-20261105/radial/openalex-complete-summary/result.json) · [MONET full result](/data2/latent-basemap-research/seams-20261105/radial/monet-complete-summary/result.json) · [Original/normalized coarse-profile join](/data2/latent-basemap-research/seams-20261105/radial/complete-profile-supplement/result.json).

## What we tested and held fixed

We reused all 64 selected S3 endpoint pairs per source and all 34 map representations across 2D/3D, without training. The primary radial comparison evaluates the original two heads at the original boundary t, first on the raw chord point and then on its unit-normalized version. A separate traversal relocates the crossing on the normalized path using the same 65 coarse samples, 32 bisections, seven epsilon probes and final bracket. Native FP16 bypass and the saved FP32-bypass control remain distinct.

Source support scans all 2M authorized training vectors. Angular distance is unit-vector Euclidean distance, sqrt(2−2 cos); actual Euclidean proximity is computed separately. Pair-local support uses the original training seam band and the corresponding unordered owner pair. The 1,024 calibration controls exclude the same stable training ID where applicable. Global context, seam-band/nonband controls and sparse pair-matched controls are retained separately. Nearest distance is a descriptive context measure, not proof of manifold membership or adequate local agreement exposure.

## Fixed-pair radial effect

Values are disagreement divided by the frozen root RMS. Each entry is median / p95 across the 64 dependent, purposefully selected paths. No confidence interval or natural-frequency estimator is claimed.

| Source | Head pair | Raw | Normalized, same t/pair | Mean paired change | Paths reduced / 64 |
| --- | --- | --- | --- | --- | --- |
| openalex | O 2D | 0.23513 / 0.55243 | 0.23358 / 0.55646 | -0.00018 | 41 |
| openalex | OC 2D | 0.07191 / 0.38350 | 0.07346 / 0.38384 | +0.00142 | 31 |
| openalex | OCA 2D | 0.07453 / 0.26546 | 0.07373 / 0.26580 | +0.00386 | 24 |
| openalex | O 3D | 0.31588 / 0.62534 | 0.31707 / 0.62215 | -0.00093 | 41 |
| openalex | OC 3D | 0.09875 / 0.37081 | 0.09904 / 0.37102 | -0.00163 | 39 |
| openalex | OCA 3D | 0.07589 / 0.30847 | 0.07598 / 0.30880 | +0.00115 | 29 |
| monet | O 2D | 0.32230 / 0.67992 | 0.31716 / 0.69669 | +0.00432 | 33 |
| monet | OC 2D | 0.08326 / 0.64754 | 0.08278 / 0.74778 | +0.00375 | 32 |
| monet | OCA 2D | 0.09603 / 0.66694 | 0.08776 / 0.61613 | +0.00616 | 26 |
| monet | O 3D | 0.37603 / 0.74233 | 0.37207 / 0.77024 | +0.00880 | 32 |
| monet | OC 3D | 0.15125 / 0.64325 | 0.17169 / 0.74725 | +0.00966 | 31 |
| monet | OCA 3D | 0.11849 / 0.68857 | 0.12589 / 0.69538 | +0.00631 | 34 |

Raw chord norms have medians 0.865 (OpenAlex) and 0.742 (MONET). Removing that radial contraction does not remove the fixed-pair gaps. In MONET, the OC 3D p95 increases from 0.643 to 0.747 under this intervention. The evidence weighs against a simple radial-contraction explanation for the large residual disagreements; it leaves angular extrapolation, local training exposure and insufficiently compatible functions open.

[Fixed-pair scatter](../figures/s3c-fixed-pair-radial-change.png) · [SVG](../figures/s3c-fixed-pair-radial-change.svg). Both figures were visually inspected.

## Relocated crossings and finite-scale motion

All 64 paths cross on both sources before and after normalization. The final normalized brackets change actual owner, have nonzero represented source separation, finite outputs and defined ratios on all 64 paths. Their FP16 bypass values are identical across each final bracket, while the full effective input is not identical. One OpenAlex and three MONET paths change head pair after relocation.

| Source | 3D map | Final-bracket p95: original → normalized | Per-path maximum coarse step p95: original → normalized |
| --- | --- | --- | --- |
| openalex | O hard | 0.62534 → 0.58723 | 0.62587 → 0.63042 |
| openalex | O blend-native | 1.1412e-06 → 1.3884e-06 | 0.29188 → 0.29184 |
| openalex | OC hard | 0.37081 → 0.31402 | 0.37144 → 0.37133 |
| openalex | OC blend-native | 3.7755e-07 → 5.1884e-07 | 0.20442 → 0.19763 |
| openalex | OCA hard | 0.30847 → 0.25544 | 0.33450 → 0.30914 |
| openalex | OCA blend-native | 3.7384e-07 → 4.104e-07 | 0.18704 → 0.17087 |
| monet | O hard | 0.74233 → 0.74318 | 0.82796 → 0.80348 |
| monet | O blend-native | 3.1916e-06 → 1.6356e-06 | 0.68805 → 0.66680 |
| monet | OC hard | 0.64325 → 0.54618 | 0.75536 → 0.73201 |
| monet | OC blend-native | 2.8201e-06 → 1.2076e-06 | 0.63487 → 0.57551 |
| monet | OCA hard | 0.68857 → 0.61906 | 0.74398 → 0.68426 |
| monet | OCA blend-native | 2.9042e-06 → 1.1594e-06 | 0.64485 → 0.67168 |

Relocation lowers OC hard-map final-bracket p95 from 0.371 to 0.314 on OpenAlex and 0.643 to 0.546 on MONET, even though fixed-pair normalization does not do that. Native blending keeps final-bracket gaps very small, while finite-scale maximum motion remains substantial on some paths. The complete artifact retains 2D, C, L0, raw/similarity L1, all precision controls and all epsilon denominators. These sampled observations do not establish mathematical continuity or a global Lipschitz bound.

## Support context and remaining explanations

| Source | Cohort | N | Nearest global angular distance median / p95 | Undefined pair distance |
| --- | --- | --- | --- | --- |
| openalex | raw_original | 64 | 0.87651 / 1.04806 | 0 |
| openalex | normalized_same_t | 64 | 0.87651 / 1.04806 | 0 |
| openalex | normalized_relocated | 64 | 0.89014 / 1.04813 | 0 |
| openalex | calibration_all | 1024 | 0.87252 / 1.03332 | 4 |
| openalex | calibration_band | 152 | 0.85722 / 1.03092 | 0 |
| openalex | calibration_nonband | 872 | 0.87536 / 1.03404 | 4 |
| monet | raw_original | 64 | 0.79980 / 0.94915 | 0 |
| monet | normalized_same_t | 64 | 0.79980 / 0.94915 | 0 |
| monet | normalized_relocated | 64 | 0.80375 / 0.96972 | 0 |
| monet | calibration_all | 1024 | 0.55447 / 0.89242 | 35 |
| monet | calibration_band | 104 | 0.55821 / 0.90501 | 0 |
| monet | calibration_nonband | 920 | 0.55410 / 0.88725 | 35 |

At the same t, angular distance is unchanged by radial normalization apart from represented arithmetic; actual Euclidean distance need not decrease. For a unit training vector v and chord point r·u, ||r·u−v||² = (r−1)² + r||u−v||². A Euclidean change therefore cannot by itself diagnose better support.

All selected crossing pairs have nonempty pair-local training subsets. Calibration pair-matched seam controls range from 1–15 per relocated OpenAlex path and 0–16 per MONET path; two MONET paths have no such controls. Across all calibration queries, pair distance is undefined for 4/1,024 OpenAlex and 35/1,024 MONET queries; neither seam-band cohort has undefined pair distance. Sparse and empty controls are reported, not imputed.

The examples prevent a single support explanation from becoming a conclusion. OpenAlex path 42 moves from pair 13–15 to 8–15, yet its original-pair OC gap remains 0.756 after normalization (0.872 raw). Other OpenAlex paths with pair 8–10 retain gaps around 0.371 while their nearest global angular support lies around the 9th calibration percentile. MONET path 33 (pair 7–10) retains a fixed-pair gap of 0.799, and its relocated point is near the 98th global calibration-distance percentile with only two pair-matched controls. Proximity and aggregate exposure are each insufficient to establish local agreement coverage; these are descriptive examples from the complete retained roster.

[Source-support distributions](../figures/s3c-angular-support-context.png) · [SVG](../figures/s3c-angular-support-context.svg).

## Certainty, cost and what would distinguish the remaining causes

**Implementation validity:** all registered saved-map paths, same-point interventions and complete-support scans finished, with precision/denominator controls retained. **Mechanism:** radial contraction alone does not account for the remaining large fixed-pair jumps; relocating a path can alter its tail by changing the crossing. Angular support remains a plausible contributor, particularly on MONET. **Application utility:** this diagnostic improves interpretation; it creates no better map and measures no natural crossing rate. **Promotion:** none.

Settled S3C job receipts used 48.098 GPU-stage seconds and 44.287 CPU-core seconds, including the two source-scan prefixes; metadata joins and independent reviews are charged separately. Both full scans were cheaper than the conservative 284 GPU-second / 524 CPU-second forecast. No fit, repeated recipe or coefficient sweep was added.

A useful later discriminator would measure disagreement and useful-neighbor recovery on naturally occurring unseen queries near router boundaries, stratified by source support and pair-specific local exposure. That would distinguish synthetic angular extrapolation from a more general compatibility failure; observational strata alone would still not establish causation. For this tranche, the higher-value admitted studies are F4 shared-function detail and S5 plane-only anchoring. The current evidence does not justify more unqualified smoothing-loss tuning.
