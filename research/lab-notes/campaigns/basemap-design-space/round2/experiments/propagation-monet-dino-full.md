# MONET / full DINO — propagation

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-propagation-monet-dino-full-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

| Arm / level | Fitted KL / constant | Original dev KL / constant | Matched-time dev KL / constant | Fitted mechanism margin met |
|---|---:|---:|---:|---|
|cal_average_bias / t16|1.059|1.708|2.898|False|
|cal_average_bias / t1|1.059|1.706|2.896|False|
|cal_distinct / t16|1.130|4.718|5.100|False|
|cal_distinct / t1|2.281|2.056|2.817|False|
|cal_distinct_bias / t16|0.712|2.389|2.609|True|
|cal_distinct_bias / t1|1.386|1.398|1.886|False|
|native / t16|26.139|7.322|8.939|False|
|native / t1|30.469|1.983|5.755|False|
|raw_distinct / t16|6.053|20.576|23.272|False|
|raw_distinct / t1|99.736|0.517|127.536|False|

These are descriptive fixed-pair means; pairs share endpoints. The native control did not optimize calibrated propagation KL. Changing the validation target does not change source retrieval.

| Free-coordinate arm / level | Final fitted KL / constant | Source B15 | Source B250 | Source B2000 |
|---|---:|---:|---:|---:|
|bounded / t16|0.511|0.009|0.119|0.557|
|bounded / t1|1.099|0.008|0.082|0.408|
|unbounded / t16|0.490|0.007|0.112|0.537|
|unbounded / t1|1.047|0.007|0.074|0.382|

Free-coordinate disposition: two registeredfree-coordinate armsadmitted

The bounded/unbounded contrast removes the pointwise function constraint. It does not isolate architecture from optimizer choice, and neither arm provides unseen-row inference. Full student source retrieval, distinct-versus-average effects, actual scale disagreement, bias effects and both development reference populations are linked in the evidence.
