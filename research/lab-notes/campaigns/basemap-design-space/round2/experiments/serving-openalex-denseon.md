# OpenAlex — serving

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

[Full numerical evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/synthesis-serving-openalex-denseon-v2.json)

Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.

| Width / endpoint | B15 | B250 | B2000 | Complete MB | Balanced p95 ms | p95 ratio vs flat FP32 (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
|32 / flat-fp32|0.203|0.608|0.875|190.7|5.74|1.000 [1.000, 1.000]|
|32 / flat-sq8|0.203|0.608|0.876|94.7|4.52|0.788 [0.777, 0.802]|
|32 / ivf128-sq8|0.203|0.607|0.874|102.8|1.23|0.215 [0.209, 0.222]|
|32 / ivf32-sq8|0.202|0.598|0.841|102.8|0.86|0.150 [0.144, 0.155]|
|96 / flat-fp32|0.480|0.939|0.996|446.7|9.90|1.000 [1.000, 1.000]|
|96 / flat-sq8|0.480|0.940|0.996|158.7|7.55|0.762 [0.754, 0.771]|
|96 / ivf128-sq8|0.480|0.935|0.989|167.1|1.72|0.174 [0.170, 0.176]|
|96 / ivf32-sq8|0.476|0.908|0.950|167.1|0.99|0.100 [0.096, 0.103]|

Display coordinates remain bitwise identical. Complete serving bytes include native query model, code/index, IDs, PCA and display cache. Warm index latency excludes embedding, transfer and UI. The full profiles retain original co-running timings, balanced timing samples, candidate truth coverage, zero tails, density cohorts, source excess, censored inverse recovery and all six budgets. Original 32-probe gates remain intact; 128 probes is a separate fixed continuation.
