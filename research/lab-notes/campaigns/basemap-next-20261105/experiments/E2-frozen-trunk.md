# Does the M3 mixing-head difference survive a shared frozen trunk?

Updated November 05, 2026, 04:24 AM EST.

This is exploratory evidence on previously exposed development queries. It is not confirmation or a promotion decision.

All six frozen-trunk fits completed 59,626 updates on 2M support. MONET O6−M256 gains 0.994 pp B15 (95% [0.762, 1.227]) and passes the broad-budget and zero-recovery guards; OpenAlex gains 0.368 pp [0.220, 0.518], below the unchanged 0.5 pp point margin. O6 does not meet that margin against A2 on either source. Broad-budget gains coexist with substantial zero recovery, and 4M fixed-budget losses reverse at proportional budgets. This supports the complete O6 head allocation on fixed inputs, not an isolated operator effect or a causal explanation of historical joint training. The next discriminators are mixer-by-decoder allocation and matched frozen/joint contrasts at the same 2M support, with measured cost: O6 updates cost roughly 2.1–2.25× M256. Promotion and deployment performance remain unassessed.

[Question-level learning record](../experiments/E2-learning.md) · [Independent scientific review](../reviews/E2-scientific-claims-review-v1.md).

All three heads use the same inherited 2M-support, width-1024, seed-42 control trunk per source, frozen after 650,874 updates. O6, A2 and M256 have approximately 1.076 million effective trainable parameters; decoder widths differ to match counts. Outputs are 3D. MONET also inherits a separately fitted 6M PCA, with an 8M known PCA/trunk training union.

This identifies differences among complete matched head designs conditional on a shared representation. It does not isolate the operator from the decoder allocation. The earlier M3 fits had different support and joint training, so disappearance of an old gap would not establish that joint training caused it.

## What ran

The cost rule retained **59,626 successful updates per fit**. Complete-path forecast: 4.780 GPU-stage hours.

- monet-A2-fit: complete; successful updates 59,626; [saved result](/data2/latent-basemap-research/next-20261105/e2/monet-A2-fit/result.json).
- monet-M256-fit: complete; successful updates 59,626; [saved result](/data2/latent-basemap-research/next-20261105/e2/monet-M256-fit/result.json).
- monet-O6-fit: complete; successful updates 59,626; [saved result](/data2/latent-basemap-research/next-20261105/e2/monet-O6-fit/result.json).
- openalex-A2-fit: complete; successful updates 59,626; [saved result](/data2/latent-basemap-research/next-20261105/e2/openalex-A2-fit/result.json).
- openalex-M256-fit: complete; successful updates 59,626; [saved result](/data2/latent-basemap-research/next-20261105/e2/openalex-M256-fit/result.json).
- openalex-O6-fit: complete; successful updates 59,626; [saved result](/data2/latent-basemap-research/next-20261105/e2/openalex-O6-fit/result.json).

| Full-fit stage | GPU-stage h | CPU-core h | Peak allocated VRAM GiB | Retained GiB |
| --- | --- | --- | --- | --- |
| monet-A2-fit | 0.704 | 0.703 | 18.46 | 0.895 |
| monet-M256-fit | 0.307 | 0.305 | 16.52 | 0.895 |
| monet-O6-fit | 0.679 | 0.677 | 16.52 | 0.895 |
| openalex-A2-fit | 0.705 | 0.703 | 18.43 | 0.862 |
| openalex-M256-fit | 0.307 | 0.306 | 16.38 | 0.862 |
| openalex-O6-fit | 0.631 | 0.630 | 16.38 | 0.862 |

These are full-fit stages after the separately charged 2,000-update E2 or 32-update-per-window E1 probes. Study accounting also includes probes, target construction, exports, evaluation and preparation. Peak allocated memory excludes driver/reserved memory.

## Primary contrasts

| Source | Contrast | 2M B15 (pp; 95% CI) | 4M B15 (pp; 95% CI) | Per-source 2M B15 screen |
| --- | --- | --- | --- | --- |
| openalex | O6-A2 | -0.090 [-0.249, 0.070] | -0.033 [-0.166, 0.101] | benefit margin not met in this comparison |
| openalex | O6-M256 | 0.368 [0.220, 0.518] | 0.225 [0.101, 0.352] | benefit margin not met in this comparison |
| monet | O6-A2 | 0.291 [0.054, 0.531] | 0.090 [-0.114, 0.295] | benefit margin not met in this comparison |
| monet | O6-M256 | 0.994 [0.762, 1.227] | 0.757 [0.560, 0.955] | benefit margin met |

## Full quality and density profile

All differences below are percentage points with pointwise 95% intervals. The bootstrap resamples 4,096 distinct development query families 65,536 times, paired across arms and densities. It is conditional on these fitted models and supports; it does not measure seed or support variation and is not a simultaneous familywise claim. At 2M references, B2000 and 0.1% coincide. Benefit decisions use unrounded values.

The 4M−2M contrast combines denser competition with changes in the exact source-neighbor target set; proportional budgets also grow. It is a population-specific operating-range observation, not an isolated causal effect of crowding.

| Source | Contrast | B15 | B250 | B2000 | 0.01% | 0.1% | 1% | Per-source 2M B15 screen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| openalex | O6-A2-2000000 | -0.090 [-0.249, 0.070] | -0.171 [-0.521, 0.177] | -0.067 [-0.335, 0.202] | -0.138 [-0.472, 0.197] | -0.067 [-0.335, 0.202] | 0.228 [-0.054, 0.509] | benefit margin not met in this comparison |
| openalex | O6-A2-4000000 | -0.033 [-0.166, 0.101] | -0.317 [-0.659, 0.021] | -0.187 [-0.518, 0.142] | -0.174 [-0.539, 0.187] | -0.072 [-0.348, 0.207] | 0.306 [0.026, 0.588] | secondary descriptive contrast |
| openalex | O6-M256-2000000 | 0.368 [0.220, 0.518] | 2.311 [1.981, 2.640] | 1.825 [1.562, 2.087] | 2.238 [1.919, 2.555] | 1.825 [1.562, 2.087] | 0.651 [0.409, 0.897] | benefit margin not met in this comparison |
| openalex | O6-M256-4000000 | 0.225 [0.101, 0.352] | 2.131 [1.812, 2.451] | 2.507 [2.187, 2.826] | 2.471 [2.129, 2.812] | 1.857 [1.592, 2.122] | 0.632 [0.397, 0.871] | secondary descriptive contrast |
| openalex | density-A2 | -0.889 [-1.017, -0.763] | -6.099 [-6.450, -5.745] | -8.081 [-8.511, -7.653] | 2.005 [1.725, 2.288] | 2.756 [2.430, 3.086] | 1.683 [1.395, 1.973] | secondary descriptive contrast |
| openalex | density-M256 | -0.688 [-0.801, -0.578] | -6.064 [-6.411, -5.716] | -8.883 [-9.329, -8.434] | 1.737 [1.463, 2.013] | 2.718 [2.381, 3.055] | 1.781 [1.493, 2.070] | secondary descriptive contrast |
| openalex | density-O6 | -0.832 [-0.957, -0.706] | -6.245 [-6.592, -5.897] | -8.201 [-8.638, -7.767] | 1.969 [1.688, 2.253] | 2.751 [2.422, 3.081] | 1.761 [1.476, 2.048] | secondary descriptive contrast |
| monet | O6-A2-2000000 | 0.291 [0.054, 0.531] | 0.428 [0.067, 0.791] | 0.226 [0.023, 0.433] | 0.296 [-0.075, 0.667] | 0.226 [0.023, 0.433] | 0.332 [0.133, 0.535] | benefit margin not met in this comparison |
| monet | O6-A2-4000000 | 0.090 [-0.114, 0.295] | 0.239 [-0.156, 0.635] | 0.304 [0.070, 0.539] | 0.199 [-0.184, 0.583] | 0.267 [0.073, 0.462] | 0.283 [0.094, 0.474] | secondary descriptive contrast |
| monet | O6-M256-2000000 | 0.994 [0.762, 1.227] | 2.476 [2.106, 2.845] | 0.461 [0.264, 0.664] | 2.425 [2.043, 2.811] | 0.461 [0.264, 0.664] | 0.146 [-0.018, 0.311] | benefit margin met |
| monet | O6-M256-4000000 | 0.757 [0.560, 0.955] | 2.668 [2.274, 3.065] | 1.086 [0.854, 1.318] | 2.424 [2.048, 2.801] | 0.503 [0.314, 0.697] | 0.184 [0.011, 0.355] | secondary descriptive contrast |
| monet | density-A2 | -2.342 [-2.550, -2.132] | -11.595 [-12.039, -11.151] | -5.897 [-6.289, -5.514] | 2.614 [2.290, 2.941] | 0.802 [0.573, 1.032] | 0.272 [0.088, 0.456] | secondary descriptive contrast |
| monet | density-M256 | -2.306 [-2.513, -2.101] | -11.976 [-12.437, -11.519] | -6.444 [-6.844, -6.051] | 2.518 [2.204, 2.832] | 0.801 [0.573, 1.030] | 0.186 [0.005, 0.365] | secondary descriptive contrast |
| monet | density-O6 | -2.544 [-2.762, -2.326] | -11.784 [-12.246, -11.322] | -5.819 [-6.211, -5.436] | 2.516 [2.192, 2.840] | 0.843 [0.614, 1.074] | 0.223 [0.039, 0.405] | secondary descriptive contrast |

![E2 primary-contrasts](/data2/latent-basemap-research/next-20261105/reports/E2-figures/retained/primary-contrasts.svg)

![E2 quality-density](/data2/latent-basemap-research/next-20261105/reports/E2-figures/retained/quality-density.svg)

**openalex saved-map projection batch:** query: 6,656 rows in 2.445 s, reference: 4,000,000 rows in 7.681 s. The batch shares one trunk evaluation across all retained heads, includes coordinate writes and (for E1 queries) the second-window seam projections; final file hashing is outside this batch timing. This is not an isolated per-head latency benchmark.

### openalex

- A2, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/openalex-A2-2000000-score/result.json).
- A2, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/openalex-A2-4000000-score/result.json).
- M256, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/openalex-M256-2000000-score/result.json).
- M256, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/openalex-M256-4000000-score/result.json).
- O6, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/openalex-O6-2000000-score/result.json).
- O6, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/openalex-O6-4000000-score/result.json).

| Map | References | B15 % | B250 % | B2000 % | Coverage % | Zero B15 % |
| --- | --- | --- | --- | --- | --- | --- |
| A2 | 2,000,000 | 2.534 | 21.549 | 53.651 | 100.000 | 74.341 |
| A2 | 4,000,000 | 1.646 | 15.451 | 45.570 | 100.000 | 82.520 |
| M256 | 2,000,000 | 2.077 | 19.067 | 51.759 | 100.000 | 77.881 |
| M256 | 4,000,000 | 1.388 | 13.003 | 42.876 | 100.000 | 84.546 |
| O6 | 2,000,000 | 2.445 | 21.379 | 53.584 | 100.000 | 75.220 |
| O6 | 4,000,000 | 1.613 | 15.133 | 45.382 | 100.000 | 83.130 |

**monet saved-map projection batch:** query: 6,656 rows in 2.458 s, reference: 4,000,000 rows in 7.300 s. The batch shares one trunk evaluation across all retained heads, includes coordinate writes and (for E1 queries) the second-window seam projections; final file hashing is outside this batch timing. This is not an isolated per-head latency benchmark.

### monet

- A2, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/monet-A2-2000000-score/result.json).
- A2, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/monet-A2-4000000-score/result.json).
- M256, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/monet-M256-2000000-score/result.json).
- M256, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/monet-M256-4000000-score/result.json).
- O6, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/monet-O6-2000000-score/result.json).
- O6, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e2/monet-O6-4000000-score/result.json).

| Map | References | B15 % | B250 % | B2000 % | Coverage % | Zero B15 % |
| --- | --- | --- | --- | --- | --- | --- |
| A2 | 2,000,000 | 7.015 | 47.886 | 80.129 | 100.000 | 50.464 |
| A2 | 4,000,000 | 4.673 | 36.291 | 74.232 | 100.000 | 60.645 |
| M256 | 2,000,000 | 6.312 | 45.838 | 79.894 | 100.000 | 53.687 |
| M256 | 4,000,000 | 4.006 | 33.862 | 73.451 | 100.000 | 63.940 |
| O6 | 2,000,000 | 7.306 | 48.314 | 80.355 | 100.000 | 49.756 |
| O6 | 4,000,000 | 4.762 | 36.530 | 74.536 | 100.000 | 60.498 |

## Validity, utility and readiness

Completion record: **complete**. Implementation witnesses: **witnesses_pass**. Scientific claim review: **passed_scoped_scientific_claims_review**. [Audit artifacts](/data2/latent-basemap-research/next-20261105/reports/E2-completion-audit).


B15 benefit, broad-budget noninferiority, zero-recovery changes, seam costs and serving costs are separate decisions. The original utility guard asks whether B250/B2000 lower intervals exceed −1 pp and whether the zero-B15 upper interval is below +1 pp. Passing B15 alone is not application utility. Promotion is unassessed. Incomplete or budget-limited comparisons remain unresolved; they do not reject a technique family.

| Source | Contrast | B250 lower bound (pp) | B2000 lower bound (pp) | Zero-B15 upper bound (pp) | Broader utility screen |
| --- | --- | --- | --- | --- | --- |
| openalex | O6-A2-2000000 | -0.521 | -0.335 | 2.344 | one or more margins not met |
| openalex | O6-A2-4000000 | -0.659 | -0.518 | 1.929 | one or more margins not met |
| openalex | O6-M256-2000000 | 1.981 | 1.562 | -1.245 | all three margins met |
| openalex | O6-M256-4000000 | 1.812 | 2.187 | -0.146 | all three margins met |
| monet | O6-A2-2000000 | 0.067 | 0.023 | 0.732 | all three margins met |
| monet | O6-A2-4000000 | -0.156 | 0.070 | 1.367 | one or more margins not met |
| monet | O6-M256-2000000 | 2.106 | 0.264 | -2.515 | all three margins met |
| monet | O6-M256-4000000 | 2.274 | 0.854 | -2.002 | all three margins met |

Source-distance excess is a secondary map-top15 cosine diagnostic, using FP32 CPU cosine against CUDA FP32 source-truth cutoffs. Unreachable inverse budgets stay infinite. Zero-coverage conditional recall stays undefined; no affected queries are dropped. The five query panels are development (4,096), fitted A/B/C (512 each), and calibration (1,024). Development and fitted B/C points were unseen by the A2M trunk and head.

[Registration](../registrations/E2-v1.json), [resource accounting](/data2/latent-basemap-research/next-20261105/reports/resource-accounting.json), [learning journal](../journal.md).
