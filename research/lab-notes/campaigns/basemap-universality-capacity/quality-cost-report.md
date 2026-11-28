# Quality, model cost and candidate requirements

Updated 2026-10-29T13:03:21.466641+00:00. [Campaign](README.md) · [All profiles and costs](capacity-table.csv) · [Plan coverage](plan-coverage.md) · [Density profiles](density-report.md)

These comparisons use completed650,874-update endpoints, the same4096 dev queries and clean1M references. Model-only inference time, training fit time, stored model bytes and candidate inspection budget are different costs. They are displayed separately; none is an end-to-end service measurement. All models and completed output dimensions are shown, without selecting a winner or imposing a product threshold.

| Space / support / model | Parameters | FP32 weights (MiB) | Serialized model (MiB) | Fit hours | Warm batch1 p95 (ms) | B15 (%) | B250 (%) | Median candidates for50% recovery | Query p90 candidates for90% recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| monet / 1M / w1024 / d2 | 3,545,346 | 13.52 | 13.53 | 1.276 | 0.3240 | 8.757 | 57.645 | 174.5 | 212,125.5 |
| monet / 1M / w2048 / d2 | 12,595,714 | 48.05 | 48.06 | 2.900 | 0.3252 | 9.915 | 59.985 | 155.0 | 162,244.0 |
| monet / 4M / w1024 / d2 | 3,545,346 | 13.52 | 13.53 | 1.122 | 0.3516 | 8.817 | 58.706 | 177.0 | 166,294.5 |
| monet / 4M / w1024 / d16 | 3,559,696 | 13.58 | 13.59 | 1.366 | 0.3251 | 13.538 | 64.714 | 127.0 | 97,677.5 |
| monet / 4M / w2048 / d2 | 12,595,714 | 48.05 | 48.06 | 2.867 | 0.3594 | 10.405 | 61.683 | 152.0 | 165,700.0 |
| openalex / 1M / w1024 / d2 | 3,545,346 | 13.52 | 13.53 | 1.189 | 0.3327 | 2.256 | 24.613 | 1,111.0 | 392,842.0 |
| openalex / 1M / w2048 / d2 | 12,595,714 | 48.05 | 48.06 | 2.939 | 0.3266 | 2.812 | 26.502 | 1,038.0 | 339,938.0 |
| openalex / 4M / w1024 / d2 | 3,545,346 | 13.52 | 13.53 | 1.119 | 0.6279 | 2.682 | 26.916 | 953.5 | 362,459.5 |
| openalex / 4M / w1024 / d16 | 3,559,696 | 13.58 | 13.59 | 1.177 | 0.3255 | 6.906 | 37.441 | 570.0 | 223,641.5 |
| openalex / 4M / w2048 / d2 | 12,595,714 | 48.05 | 48.06 | 2.863 | 0.6405 | 3.433 | 30.755 | 817.0 | 363,020.0 |

Fit time includes the fit's registered diagnostics but excludes separately charged graph/source preparation and downstream projection/scoring. The resource ledger reports complete GPU-stage occupancy and CPU charges. The weight payload excludes optimizer, preprocessing, activations and search/index state; serialized inference bytes are measured separately. Warm FP32 GPU timings include synchronization but exclude decoding/PCA, transfer, candidate search and request handling. Small timing differences are observations from this timing protocol, not a demonstrated service speedup.

![B15 quality versus model costs](figures/quality-cost-B15.svg)
![B250 quality versus model costs](figures/quality-cost-B250.svg)

The error bars are conditional query-family intervals for quality. They do not quantify timing, training-draw or fit-seed uncertainty. Native16D points, when complete, represent retrieval codes with additional coordinate/storage costs; they do not provide a2D display. The large-width Wshort probes are reported in the paired comparison and full CSV, and are excluded from these full-horizon figures.

![Inverse requirement curves](figures/inverse-budget-requirements.svg)

A low median required budget can coexist with a very large budget in the difficult-query tail. The full table retains10/25/50/75/90% recovery requirements, query quantiles and unreachable fractions. Missing values remain unmeasured; the lines connect the registered requirement grid without fitting a scaling law. Candidate counts are not converted into latency because a complete candidate-search and inspection service has not been measured.

**Validity:** identical query/reference roles and registered budgets; numerical qualification remains in the source profiles. **Mechanism:** capacity, dimension and support contrasts remain separate, with matched work and paired analyses. **Utility:** these observed operating points and tails support downstream requirements discussion. **Promotion:** not assessed; no application acceptance threshold or smallest universally sufficient model is claimed.

The next cost observation is a frozen end-to-end pipeline with preprocessing, actual index/search state, realistic query batches and any fallback. The current table cannot price omitted stages by treating them as zero.
