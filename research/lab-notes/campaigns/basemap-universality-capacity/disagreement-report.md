# Can disagreement between maps warn about unreliable queries?

Updated 2026-10-29T13:03:21.625711+00:00. [Campaign](README.md) · [Exact support warning](support-reliability-report.md) · [Approximate source lookup](approx-support-report.md)

**8/8 fixed cells complete.** Each full-horizon small or medium model uses the other width at the same support as its peer. Every cell in both spaces is reported. This exploratory continuation follows exposed development results; it is not confirmation.

The feature is one minus the overlap fraction of the two saved map top-15 lists, using their original exact map distances and stable-ID cutoff-tie selection. It measures disagreement between two operational candidate lists. Both a shared failure and a harmless geometric rearrangement can weaken its predictive value.

Disagreement alone and the original four features plus disagreement use the original fixed Ridge(alpha=1) recipe: standardize and fit on 512 calibration queries, check on the next 512, evaluate on 4,096 development queries. The original combined and exact-support predictors are reused unchanged and must reproduce their earlier profiles. There is no head-pair, feature-subset or threshold tuning.

## Warning ordering and retained-query utility

AUC below predicts whether B15 recovery is zero. These are descriptive point estimates, without AUC differences, calibration-fit or neural-fit uncertainty. AUC is distinct from prediction calibration and from practical fallback quality.

| Space | Support / width | Original AUC | Disagreement only | Combined + disagreement | Combined + exact support |
|---|---|---:|---:|---:|---:|
| monet | 1M / 1024 | 0.6880 | 0.7548 | 0.7880 | 0.7692 |
| monet | 1M / 2048 | 0.7293 | 0.7338 | 0.7922 | 0.7881 |
| monet | 4M / 1024 | 0.6466 | 0.7162 | 0.7584 | 0.7438 |
| monet | 4M / 2048 | 0.6446 | 0.7134 | 0.7476 | 0.7348 |
| openalex | 1M / 1024 | 0.6004 | 0.6205 | 0.6669 | 0.6892 |
| openalex | 1M / 2048 | 0.6193 | 0.6198 | 0.6675 | 0.6879 |
| openalex | 4M / 1024 | 0.5872 | 0.6452 | 0.6834 | 0.6508 |
| openalex | 4M / 2048 | 0.5835 | 0.6079 | 0.6435 | 0.6602 |

| Space | Support / width | Original / disagreement-only / combined+disagreement / exact-support B15 at 50% retention (%) | Same order: zero-B15 fractions (%) |
|---|---|---|---|
| monet | 1M / 1024 | 11.992 / 13.757 / 14.160 / 13.691 | 31.01 / 23.05 / 22.02 / 24.22 |
| monet | 1M / 2048 | 14.053 / 15.059 / 15.872 / 15.654 | 27.00 / 23.78 / 21.09 / 21.39 |
| monet | 4M / 1024 | 11.924 / 13.285 / 13.955 / 13.551 | 34.08 / 27.98 / 24.66 / 26.22 |
| monet | 4M / 2048 | 13.838 / 15.023 / 15.651 / 15.645 | 30.52 / 24.27 / 22.90 / 23.44 |
| openalex | 1M / 1024 | 2.718 / 3.044 / 3.161 / 3.389 | 71.78 / 71.68 / 69.58 / 67.09 |
| openalex | 1M / 2048 | 3.535 / 3.695 / 3.932 / 4.261 | 66.31 / 67.53 / 64.31 / 62.70 |
| openalex | 4M / 1024 | 3.288 / 3.714 / 3.949 / 3.773 | 67.29 / 64.50 / 62.40 / 64.40 |
| openalex | 4M / 2048 | 3.988 / 4.424 / 4.623 / 4.835 | 63.53 / 62.35 / 59.67 / 58.50 |

All six retained-query coverages retain six-budget recovery, lower tails, zero fractions, eligible/excluded coverage, source-distance excess and inverse-budget distributions. Each retained subset has conditional family intervals; subsets selected by different predictors are not a paired conditional-mean comparison. The 50% row is a fixed registered coverage, not a selected operating threshold.

## Calibration by prediction and source region

The regression target is **1 minus B15 recovery**, not a probability of zero recovery. Predictions remain unclipped. Five prediction-bin boundaries are frozen from the calibration-fit predictions. The 64 source regions were defined from source calibration vectors alone. Neither development bins nor regional outcomes are used to recalibrate a predictor.

| Space | Support / width | Predictor | Dev mean prediction / target | Signed bias (percentage points; conditional 95% interval) | MAE | Regions with ≥30 queries / covered dev queries |
|---|---|---|---|---|---:|---|
| monet | 1M / 1024 | Original combined | 0.9169 / 0.9124 | +0.444 [+0.114, +0.784] | 0.0788 | 57/64 / 3943 |
| monet | 1M / 1024 | Disagreement only | 0.9176 / 0.9124 | +0.514 [+0.228, +0.796] | 0.0697 | 57/64 / 3943 |
| monet | 1M / 1024 | Combined + disagreement | 0.9168 / 0.9124 | +0.434 [+0.153, +0.703] | 0.0658 | 57/64 / 3943 |
| monet | 1M / 1024 | Combined + exact support | 0.9160 / 0.9124 | +0.357 [+0.052, +0.659] | 0.0722 | 57/64 / 3943 |
| monet | 1M / 2048 | Original combined | 0.8962 / 0.9008 | -0.469 [-0.836, -0.081] | 0.0900 | 57/64 / 3943 |
| monet | 1M / 2048 | Disagreement only | 0.8974 / 0.9008 | -0.347 [-0.677, -0.008] | 0.0829 | 57/64 / 3943 |
| monet | 1M / 2048 | Combined + disagreement | 0.8964 / 0.9008 | -0.444 [-0.753, -0.127] | 0.0766 | 57/64 / 3943 |
| monet | 1M / 2048 | Combined + exact support | 0.8958 / 0.9008 | -0.501 [-0.843, -0.147] | 0.0828 | 57/64 / 3943 |
| monet | 4M / 1024 | Original combined | 0.9134 / 0.9118 | +0.154 [-0.197, +0.505] | 0.0820 | 57/64 / 3943 |
| monet | 4M / 1024 | Disagreement only | 0.9131 / 0.9118 | +0.124 [-0.181, +0.420] | 0.0730 | 57/64 / 3943 |
| monet | 4M / 1024 | Combined + disagreement | 0.9129 / 0.9118 | +0.109 [-0.170, +0.380] | 0.0684 | 57/64 / 3943 |
| monet | 4M / 1024 | Combined + exact support | 0.9124 / 0.9118 | +0.060 [-0.249, +0.387] | 0.0743 | 57/64 / 3943 |
| monet | 4M / 2048 | Original combined | 0.8941 / 0.8959 | -0.185 [-0.573, +0.199] | 0.0934 | 57/64 / 3943 |
| monet | 4M / 2048 | Disagreement only | 0.8953 / 0.8959 | -0.063 [-0.433, +0.288] | 0.0862 | 57/64 / 3943 |
| monet | 4M / 2048 | Combined + disagreement | 0.8939 / 0.8959 | -0.207 [-0.559, +0.129] | 0.0808 | 57/64 / 3943 |
| monet | 4M / 2048 | Combined + exact support | 0.8936 / 0.8959 | -0.230 [-0.583, +0.119] | 0.0852 | 57/64 / 3943 |
| openalex | 1M / 1024 | Original combined | 0.9730 / 0.9774 | -0.440 [-0.590, -0.291] | 0.0360 | 62/64 / 4046 |
| openalex | 1M / 1024 | Disagreement only | 0.9739 / 0.9774 | -0.350 [-0.490, -0.213] | 0.0329 | 62/64 / 4046 |
| openalex | 1M / 1024 | Combined + disagreement | 0.9738 / 0.9774 | -0.360 [-0.499, -0.224] | 0.0324 | 62/64 / 4046 |
| openalex | 1M / 1024 | Combined + exact support | 0.9725 / 0.9774 | -0.491 [-0.637, -0.350] | 0.0343 | 62/64 / 4046 |
| openalex | 1M / 2048 | Original combined | 0.9697 / 0.9719 | -0.214 [-0.383, -0.030] | 0.0410 | 62/64 / 4046 |
| openalex | 1M / 2048 | Disagreement only | 0.9700 / 0.9719 | -0.185 [-0.350, -0.004] | 0.0393 | 62/64 / 4046 |
| openalex | 1M / 2048 | Combined + disagreement | 0.9702 / 0.9719 | -0.166 [-0.330, +0.014] | 0.0386 | 62/64 / 4046 |
| openalex | 1M / 2048 | Combined + exact support | 0.9690 / 0.9719 | -0.287 [-0.455, -0.117] | 0.0384 | 62/64 / 4046 |
| openalex | 4M / 1024 | Original combined | 0.9738 / 0.9732 | +0.061 [-0.107, +0.229] | 0.0380 | 62/64 / 4046 |
| openalex | 4M / 1024 | Disagreement only | 0.9735 / 0.9732 | +0.035 [-0.117, +0.188] | 0.0347 | 62/64 / 4046 |
| openalex | 4M / 1024 | Combined + disagreement | 0.9736 / 0.9732 | +0.040 [-0.111, +0.193] | 0.0344 | 62/64 / 4046 |
| openalex | 4M / 1024 | Combined + exact support | 0.9737 / 0.9732 | +0.049 [-0.114, +0.212] | 0.0364 | 62/64 / 4046 |
| openalex | 4M / 2048 | Original combined | 0.9601 / 0.9657 | -0.562 [-0.765, -0.361] | 0.0480 | 62/64 / 4046 |
| openalex | 4M / 2048 | Disagreement only | 0.9596 / 0.9657 | -0.609 [-0.801, -0.424] | 0.0458 | 62/64 / 4046 |
| openalex | 4M / 2048 | Combined + disagreement | 0.9599 / 0.9657 | -0.576 [-0.764, -0.385] | 0.0451 | 62/64 / 4046 |
| openalex | 4M / 2048 | Combined + exact support | 0.9602 / 0.9657 | -0.552 [-0.750, -0.355] | 0.0458 | 62/64 / 4046 |

![monet fixed prediction-bin calibration](figures/disagreement-calibration-monet.svg)

![openalex fixed prediction-bin calibration](figures/disagreement-calibration-openalex.svg)

[Every calibration-check and development bin/region](disagreement-calibration.csv) retains counts, mean prediction and target, MAE, out-of-range fractions and signed-bias intervals where at least 30 queries are available. Empty/small groups remain explicit.

Intervals condition on fixed models, predictors and group assignments. They exclude fit, calibration-fit, reference-draw and simultaneous uncertainty. Regional calibration is descriptive under the observed population; it does not establish reliability under shift.

## Cost and decision scope

The analysis reuses saved profiles, requiring no additional GPU inference or source lookup. Future operation needs two models and two map searches. Each artifact lists both serialized model sizes, two FP32 1M coordinate tables and one shared stable-ID table; this known-state subtotal excludes the two serving indexes, preprocessing and runtime overhead. Separate warm model timings do not establish joint per-query latency.

Validity checks align common targets, query/family identities, unique candidate lists, source regions and unchanged baseline profiles. Mechanism evidence concerns predictive information in disagreement. Utility requires considering both retained-query quality and extra dependencies. Actual fallback, shifted calibration and cold serving remain unmeasured. **Promotion is not assessed.**

- [disagreement-reliability-monet-n1000000-w1024-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/disagreement-reliability-monet-n1000000-w1024-v1.json) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.
- [disagreement-reliability-monet-n1000000-w2048-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/disagreement-reliability-monet-n1000000-w2048-v1.json) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.
- [disagreement-reliability-monet-n4000000-w1024-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/disagreement-reliability-monet-n4000000-w1024-v1.json) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.
- [disagreement-reliability-monet-n4000000-w2048-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/disagreement-reliability-monet-n4000000-w2048-v1.json) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.
- [disagreement-reliability-openalex-n1000000-w1024-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/disagreement-reliability-openalex-n1000000-w1024-v1.json) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.
- [disagreement-reliability-openalex-n1000000-w2048-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/disagreement-reliability-openalex-n1000000-w2048-v1.json) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.
- [disagreement-reliability-openalex-n4000000-w1024-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/disagreement-reliability-openalex-n4000000-w1024-v1.json) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.
- [disagreement-reliability-openalex-n4000000-w2048-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/disagreement-reliability-openalex-n4000000-w2048-v1.json) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.
