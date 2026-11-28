# MONET / full DINO — teacher

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-teacher-monet-dino-full-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

[Complete source-truth scope audit](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/teacher-truth-scope-monet-dino-full.json)

| Population | Local teacher − native B15, pp (95% CI) | Full-reference teacher − native B15, pp (95% CI) |
|---|---:|---:|
|dev_idw|-2.76 [-6.51, +0.99]|-15.57 [-19.79, -11.46]|
|fitted|+4.69 [+2.76, +6.60]|-8.72 [-11.09, -6.35]|

Training coverage: 81.5%. Overlap coordinate RMS / native RMS: 0.315. A separate complete identity audit proves identical source top15 and actualB15 in every local/full context. At B15, adding outside references therefore isolates a ranking-interference effect at fixed query/context coordinates. Broader and scaled local budgets can saturate; their direct differences retain different actual budgets. This later audit supersedes the conservative, unverified local-truth warning in synthesis-v2.

| Student | Dev B15 | Dev B250 | Dev B2000 | B15 vs matched native, pp (original 99.5% CI) | B15 vs frozen parent, pp (95% CI) |
|---|---:|---:|---:|---:|---:|
|anchor|0.064|0.363|0.666|-0.22 [-1.26, +0.90]|-29.10 [-30.61, -27.66]|
|frame|0.059|0.318|0.629|-0.66 [-1.81, +0.49]|-29.54 [-31.04, -28.05]|
|frame_anchor|0.058|0.315|0.633|-0.80 [-1.91, +0.33]|-29.68 [-31.20, -28.19]|
|native|0.066|0.401|0.767|+0.00 [+0.00, +0.00]|-28.88 [-30.33, -27.48]|
|relational|0.072|0.362|0.643|+0.59 [-0.57, +1.78]|-28.29 [-29.80, -26.82]|

Both development reference panels and all training panels are retained in the evidence. The original registration did not designate one unique primary reference panel; no panel was chosen retrospectively. Supplemental 20-endpoint intervals are sensitivity results, not replacement gates.

| Stitch control population | Teacher-average codebook − native codebook B15, pp (95% CI) |
|---|---:|
|dev_queries--ref_heldout|-13.89 [-15.20, -12.61]|
|dev_queries--train_2m|-17.98 [-19.60, -16.44]|
|train_2m--ref_heldout|-21.67 [-24.51, -18.91]|
|train_2m--train_2m|-22.73 [-25.55, -19.90]|

The stitch control holds source-aware interpolation fixed. It is an explanatory codebook comparison, with fitted training coordinates and inserted development/reference coordinates; it is not a compact learned projector.
