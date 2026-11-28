# OpenAlex — propagation

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-propagation-openalex-denseon-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

| Arm / level | Fitted KL / constant | Original dev KL / constant | Matched-time dev KL / constant | Fitted mechanism margin met |
|---|---:|---:|---:|---|
|cal_average_bias / t16|1.563|1.533|3.767|False|
|cal_average_bias / t1|1.563|1.533|3.767|False|
|cal_distinct / t16|1.720|3.190|4.108|False|
|cal_distinct / t1|1.967|1.672|2.438|False|
|cal_distinct_bias / t16|1.279|2.093|2.663|False|
|cal_distinct_bias / t1|1.537|1.331|2.124|False|
|native / t16|19.761|3.059|4.225|False|
|native / t1|15.580|1.528|3.179|False|
|raw_distinct / t16|18.983|33.469|40.454|False|
|raw_distinct / t1|243.709|1.487|336.812|False|

These are descriptive fixed-pair means; pairs share endpoints. The native control did not optimize calibrated propagation KL. Changing the validation target does not change source retrieval.

| Free-coordinate arm / level | Final fitted KL / constant | Source B15 | Source B250 | Source B2000 |
|---|---:|---:|---:|---:|
|bounded / t16|0.607|0.003|0.060|0.282|
|bounded / t1|0.910|0.004|0.044|0.223|
|unbounded / t16|0.480|0.003|0.046|0.226|
|unbounded / t1|0.771|0.003|0.029|0.173|

Free-coordinate disposition: two registeredfree-coordinate armsadmitted

The bounded/unbounded contrast removes the pointwise function constraint. It does not isolate architecture from optimizer choice, and neither arm provides unseen-row inference. Full student source retrieval, distinct-versus-average effects, actual scale disagreement, bias effects and both development reference populations are linked in the evidence.
