# FineWeb — serving

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-serving-jina-fineweb-en-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

| Width / endpoint | B15 | B250 | B2000 | Complete MB | Balanced p95 ms | p95 ratio vs flat FP32 (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
|32 / flat-fp32|0.287|0.768|0.953|194.7|3.84|1.000 [1.000, 1.000]|
|32 / flat-sq8|0.287|0.768|0.953|98.7|4.52|1.176 [1.170, 1.193]|
|32 / ivf128-sq8|0.287|0.768|0.951|106.8|1.28|0.333 [0.319, 0.361]|
|32 / ivf32-sq8|0.286|0.759|0.925|106.8|0.88|0.228 [0.217, 0.238]|
|96 / flat-fp32|0.578|0.980|0.999|450.7|9.37|1.000 [1.000, 1.000]|
|96 / flat-sq8|0.579|0.979|0.999|162.7|7.52|0.802 [0.788, 0.808]|
|96 / ivf128-sq8|0.579|0.978|0.997|171.1|1.59|0.170 [0.162, 0.178]|
|96 / ivf32-sq8|0.577|0.961|0.976|171.1|1.01|0.107 [0.102, 0.113]|

Display coordinates remain bitwise identical. Complete serving bytes include native query model, code/index, IDs, PCA and display cache. Warm index latency excludes embedding, transfer and UI. The full profiles retain original co-running timings, balanced timing samples, candidate truth coverage, zero tails, density cohorts, source excess, censored inverse recovery and all six budgets. Original 32-probe gates remain intact; 128 probes is a separate fixed continuation.
