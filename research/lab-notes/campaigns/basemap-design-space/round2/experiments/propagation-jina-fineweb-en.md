# FineWeb — propagation

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-propagation-jina-fineweb-en-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

| Arm / level | Fitted KL / constant | Original dev KL / constant | Matched-time dev KL / constant | Fitted mechanism margin met |
|---|---:|---:|---:|---|
|cal_average_bias / t16|1.457|1.565|4.109|False|
|cal_average_bias / t1|1.457|1.566|4.111|False|
|cal_distinct / t16|1.744|4.008|5.041|False|
|cal_distinct / t1|2.021|1.784|2.578|False|
|cal_distinct_bias / t16|1.205|2.364|2.911|False|
|cal_distinct_bias / t1|1.454|1.339|2.055|False|
|native / t16|21.129|4.116|5.421|False|
|native / t1|18.070|1.692|3.434|False|
|raw_distinct / t16|11.119|18.264|21.785|False|
|raw_distinct / t1|171.729|1.469|247.426|False|

These are descriptive fixed-pair means; pairs share endpoints. The native control did not optimize calibrated propagation KL. Changing the validation target does not change source retrieval.

| Free-coordinate arm / level | Final fitted KL / constant | Source B15 | Source B250 | Source B2000 |
|---|---:|---:|---:|---:|
|bounded / t16|0.655|0.003|0.050|0.326|
|bounded / t1|0.914|0.005|0.045|0.249|
|unbounded / t16|0.544|0.002|0.039|0.257|
|unbounded / t1|0.784|0.004|0.029|0.185|

Free-coordinate disposition: two registeredfree-coordinate armsadmitted

The bounded/unbounded contrast removes the pointwise function constraint. It does not isolate architecture from optimizer choice, and neither arm provides unseen-row inference. Full student source retrieval, distinct-versus-average effects, actual scale disagreement, bias effects and both development reference populations are linked in the evidence.
