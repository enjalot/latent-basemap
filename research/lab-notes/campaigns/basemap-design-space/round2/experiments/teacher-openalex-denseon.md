# OpenAlex — teacher

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-teacher-openalex-denseon-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

[Complete source-truth scope audit](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/teacher-truth-scope-openalex-denseon.json)

| Population | Local teacher − native B15, pp (95% CI) | Full-reference teacher − native B15, pp (95% CI) |
|---|---:|---:|
|dev_idw|-6.30 [-9.01, -3.54]|-10.52 [-12.86, -8.23]|
|fitted|+3.53 [+2.01, +5.04]|-5.20 [-6.61, -3.78]|

Training coverage: 77.0%. Overlap coordinate RMS / native RMS: 0.342. A separate complete identity audit proves identical source top15 and actualB15 in every local/full context. At B15, adding outside references therefore isolates a ranking-interference effect at fixed query/context coordinates. Broader and scaled local budgets can saturate; their direct differences retain different actual budgets. This later audit supersedes the conservative, unverified local-truth warning in synthesis-v2.

| Student | Dev B15 | Dev B250 | Dev B2000 | B15 vs matched native, pp (original 99.5% CI) | B15 vs frozen parent, pp (95% CI) |
|---|---:|---:|---:|---:|---:|
|anchor|0.009|0.103|0.419|-0.29 [-0.66, +0.07]|-13.05 [-13.95, -12.17]|
|frame|0.008|0.083|0.349|-0.38 [-0.75, -0.01]|-13.14 [-14.04, -12.27]|
|frame_anchor|0.008|0.084|0.354|-0.46 [-0.83, -0.10]|-13.22 [-14.13, -12.35]|
|native|0.012|0.091|0.333|+0.00 [+0.00, +0.00]|-12.76 [-13.67, -11.88]|
|relational|0.013|0.104|0.399|+0.07 [-0.42, +0.61]|-12.70 [-13.57, -11.84]|

Both development reference panels and all training panels are retained in the evidence. The original registration did not designate one unique primary reference panel; no panel was chosen retrospectively. Supplemental 20-endpoint intervals are sensitivity results, not replacement gates.

| Stitch control population | Teacher-average codebook − native codebook B15, pp (95% CI) |
|---|---:|
|dev_queries--ref_heldout|-2.15 [-2.72, -1.61]|
|dev_queries--train_2m|-3.28 [-3.96, -2.66]|
|train_2m--ref_heldout|-6.95 [-8.31, -5.68]|
|train_2m--train_2m|-13.02 [-14.71, -11.41]|

The stitch control holds source-aware interpolation fixed. It is an explanatory codebook comparison, with fitted training coordinates and inserted development/reference coordinates; it is not a compact learned projector.
