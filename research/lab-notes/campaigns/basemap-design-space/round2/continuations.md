# Bounded mechanism continuations

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

## Does the zero-move ID atom spoil short-time propagation?

The lazy operator retains `2^-t` of the original stable-ID one-hot group. Removing exactly that component is an analytical target intervention. It leaves return paths and the remaining 128-group approximation in place; it does not refit any graph, calibration or student.

![Propagation identity decomposition](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/propagation-id-atom-v1.png)

| Dataset / time | Same hash in original top15 | Same hash in source top15 | Same hash after removal | B15 before → after | B250 before → after | B2000 before → after |
|---|---:|---:|---:|---:|---:|---:|
|OpenAlex / 1|100.00%|0.62%|0.89%|0.0013 → 0.0099|0.0047 → 0.0328|0.0784 → 0.1070|
|OpenAlex / 16|1.20%|0.62%|1.20%|0.2281 → 0.2281|0.3263 → 0.3263|0.4091 → 0.4091|
|FineWeb / 1|99.97%|0.83%|0.89%|0.0005 → 0.0161|0.0073 → 0.0375|0.0760 → 0.0997|
|FineWeb / 16|1.22%|0.83%|1.22%|0.2740 → 0.2742|0.3594 → 0.3594|0.4396 → 0.4396|
|MONET / full DINO / 1|99.95%|1.02%|0.91%|0.0018 → 0.0221|0.0104 → 0.0451|0.0854 → 0.1198|
|MONET / full DINO / 16|1.09%|1.02%|1.09%|0.3596 → 0.3596|0.5135 → 0.5135|0.5901 → 0.5901|

All 256 queries are historically fitted rows against 65,536 training references. Paired row-bootstrap intervals, zero/inverse tails, source excess, density, complete ties and fixed-pair strata are retained in the evidence. Counterfactual prevalence with the original offset is reported; no new target is asserted to be calibrated.

- [OpenAlex identity evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/propagation-id-atom-openalex-denseon.json)
- [FineWeb identity evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/propagation-id-atom-jina-fineweb-en.json)
- [MONET / full DINO identity evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/propagation-id-atom-monet-dino-full.json)

## Does compact growth state also run faster?

![Balanced growth cost](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/growth-balanced-cost-v1.png)

| Dataset / implementation | Median 256-update seconds | Ratio vs dense (95% interval) | Parameters + gradients + Adam MB | Peak allocation increment MB |
|---|---:|---:|---:|---:|
|OpenAlex / compact_where|0.2187|1.207 [1.196, 1.239]|2.10|3.19|
|OpenAlex / dense_mask|0.1820|1.000 [1.000, 1.000]|66.10|100.45|
|OpenAlex / compact_concat|0.1817|0.998 [0.979, 1.014]|2.10|35.16|
|FineWeb / compact_where|0.2087|1.212 [1.206, 1.216]|2.10|3.19|
|FineWeb / dense_mask|0.1728|1.000 [1.000, 1.000]|66.10|100.45|
|FineWeb / compact_concat|0.1726|0.998 [0.989, 1.007]|2.10|35.16|
|MONET / full DINO / compact_where|0.2188|1.211 [1.187, 1.224]|2.10|3.19|
|MONET / full DINO / dense_mask|0.1800|1.000 [1.000, 1.000]|66.10|100.45|
|MONET / full DINO / compact_concat|0.1810|1.007 [1.000, 1.026]|2.10|35.16|

The concat prototype is qualified for numerical parity on these fixed blocks. It has not replaced or rescored a production map. Timing includes sampling and updates; source loading, graph construction, checkpointing and scoring stay in the original job receipts. Intervals describe temporal blocks on this workload, not hardware or fit-seed variation.

- [OpenAlex cost evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/growth-balanced-cost-openalex-denseon.json)
- [FineWeb cost evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/growth-balanced-cost-jina-fineweb-en.json)
- [MONET / full DINO cost evidence](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/growth-balanced-cost-monet-dino-full.json)
