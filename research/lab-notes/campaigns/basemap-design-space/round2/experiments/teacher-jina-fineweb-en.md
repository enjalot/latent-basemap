# FineWeb — teacher

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-teacher-jina-fineweb-en-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

[Complete source-truth scope audit](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/teacher-truth-scope-jina-fineweb-en.json)

| Population | Local teacher − native B15, pp (95% CI) | Full-reference teacher − native B15, pp (95% CI) |
|---|---:|---:|
|dev_idw|-8.12 [-11.35, -4.90]|-14.74 [-18.07, -11.56]|
|fitted|+2.45 [+0.78, +4.13]|-9.60 [-11.30, -7.89]|

Training coverage: 80.3%. Overlap coordinate RMS / native RMS: 0.371. A separate complete identity audit proves identical source top15 and actualB15 in every local/full context. At B15, adding outside references therefore isolates a ranking-interference effect at fixed query/context coordinates. Broader and scaled local budgets can saturate; their direct differences retain different actual budgets. This later audit supersedes the conservative, unverified local-truth warning in synthesis-v2.

| Student | Dev B15 | Dev B250 | Dev B2000 | B15 vs matched native, pp (original 99.5% CI) | B15 vs frozen parent, pp (95% CI) |
|---|---:|---:|---:|---:|---:|
|anchor|0.009|0.107|0.448|-0.05 [-0.45, +0.33]|-18.15 [-19.21, -17.10]|
|frame|0.009|0.090|0.378|-0.06 [-0.42, +0.31]|-18.16 [-19.21, -17.11]|
|frame_anchor|0.008|0.089|0.380|-0.15 [-0.51, +0.23]|-18.25 [-19.30, -17.20]|
|native|0.010|0.103|0.413|+0.00 [+0.00, +0.00]|-18.10 [-19.15, -17.04]|
|relational|0.014|0.115|0.418|+0.38 [-0.08, +0.87]|-17.71 [-18.75, -16.68]|

Both development reference panels and all training panels are retained in the evidence. The original registration did not designate one unique primary reference panel; no panel was chosen retrospectively. Supplemental 20-endpoint intervals are sensitivity results, not replacement gates.

| Stitch control population | Teacher-average codebook − native codebook B15, pp (95% CI) |
|---|---:|
|dev_queries--ref_heldout|-4.14 [-4.81, -3.48]|
|dev_queries--train_2m|-5.64 [-6.52, -4.77]|
|train_2m--ref_heldout|-10.13 [-11.80, -8.49]|
|train_2m--train_2m|-17.89 [-19.95, -15.83]|

The stitch control holds source-aware interpolation fixed. It is an explanatory codebook comparison, with fitted training coordinates and inserted development/reference coordinates; it is not a compact learned projector.
