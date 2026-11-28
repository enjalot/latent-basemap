# MONET / full DINO — serving

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-serving-monet-dino-full-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

| Width / endpoint | B15 | B250 | B2000 | Complete MB | Balanced p95 ms | p95 ratio vs flat FP32 (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
|32 / flat-fp32|0.302|0.751|0.896|197.3|3.62|1.000 [1.000, 1.000]|
|32 / flat-sq8|0.301|0.751|0.896|101.3|4.52|1.249 [1.161, 1.275]|
|32 / ivf128-sq8|0.301|0.750|0.894|109.4|1.23|0.339 [0.306, 0.355]|
|32 / ivf32-sq8|0.300|0.743|0.876|109.4|0.81|0.225 [0.207, 0.243]|
|96 / flat-fp32|0.509|0.930|0.981|453.3|9.15|1.000 [1.000, 1.000]|
|96 / flat-sq8|0.509|0.930|0.981|165.3|6.59|0.721 [0.711, 0.732]|
|96 / ivf128-sq8|0.509|0.928|0.976|173.7|1.56|0.171 [0.162, 0.178]|
|96 / ivf32-sq8|0.508|0.922|0.963|173.7|1.00|0.109 [0.100, 0.119]|

Display coordinates remain bitwise identical. Complete serving bytes include native query model, code/index, IDs, PCA and display cache. Warm index latency excludes embedding, transfer and UI. The full profiles retain original co-running timings, balanced timing samples, candidate truth coverage, zero tails, density cohorts, source excess, censored inverse recovery and all six budgets. Original 32-probe gates remain intact; 128 probes is a separate fixed continuation.
