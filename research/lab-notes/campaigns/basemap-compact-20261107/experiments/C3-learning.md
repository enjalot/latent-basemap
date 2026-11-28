# C3 — Does sibling positive supervision repair dense teachers?

Headline quality comparisons and recovery/retention tables below use **fine level 64, global visibility, and the development panel**, crossing OpenAlex/MONET with 2M/4M references. Route-agreement panels and request timing samples are identified separately.

All intervals are pointwise 95% whole-family bootstrap intervals over the original 4,096 exposed development families (8,192 draws), conditional on these fitted instances. Other fitted/calibration panels and original-A/added-A/outside-A strata remain in per-profile summary.json. They do not measure seed uncertainty, simultaneous confirmation, upstream encoder exposure or navigation success. Recovery and teacher-retention percentages use the full target mass 15. Zero-B15 incidence and route agreement are percentages of queries. Differences are percentage points.


Both continuations start from the same dense fine native 2D layout and complete 8,192 updates, 33,554,432 positive events. OWN has owned positives and same-parent repulsion. SIB substitutes an available sibling for the registered 25% event slots. Both retain the same coordinate anchor, original insertion kernel and fixed frames. Native A ownership defines training relationships; query/reference insertion ownership defines evaluation.

| Dataset / refs | Arm | B15 | B250 | B2000 | 0.01% | 0.1% | 1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex / 2M | BASE | 6.597 [6.265, 6.945] | 26.086 [25.334, 26.895] | 36.986 [36.079, 37.913] | 24.447 [23.719, 25.231] | 36.986 [36.079, 37.913] | 45.197 [44.250, 46.143] |
| openalex / 2M | OWN | 5.668 [5.364, 5.983] | 25.233 [24.482, 26.037] | 36.862 [35.960, 37.804] | 23.477 [22.749, 24.251] | 36.862 [35.960, 37.804] | 45.179 [44.237, 46.128] |
| openalex / 2M | SIB | 5.599 [5.293, 5.916] | 25.021 [24.279, 25.819] | 36.911 [36.003, 37.852] | 23.319 [22.594, 24.093] | 36.911 [36.003, 37.852] | 45.340 [44.395, 46.286] |
| openalex / 4M | BASE | 4.907 [4.629, 5.195] | 23.708 [22.964, 24.497] | 36.753 [35.841, 37.695] | 27.314 [26.528, 28.158] | 39.277 [38.351, 40.243] | 47.075 [46.126, 48.049] |
| openalex / 4M | OWN | 4.108 [3.849, 4.364] | 22.235 [21.512, 23.022] | 36.338 [35.431, 37.282] | 26.094 [25.314, 26.934] | 39.183 [38.254, 40.142] | 47.067 [46.117, 48.031] |
| openalex / 4M | SIB | 4.092 [3.835, 4.355] | 22.087 [21.374, 22.861] | 36.322 [35.407, 37.254] | 25.801 [25.029, 26.637] | 39.185 [38.255, 40.145] | 47.257 [46.305, 48.232] |
| monet / 2M | BASE | 12.639 [12.169, 13.108] | 47.275 [46.185, 48.328] | 59.521 [58.371, 60.654] | 44.838 [43.763, 45.865] | 59.521 [58.371, 60.654] | 64.748 [63.607, 65.866] |
| monet / 2M | OWN | 10.446 [10.018, 10.872] | 44.909 [43.841, 45.938] | 59.338 [58.190, 60.485] | 42.048 [40.999, 43.062] | 59.338 [58.190, 60.485] | 64.792 [63.660, 65.911] |
| monet / 2M | SIB | 10.790 [10.354, 11.237] | 44.839 [43.768, 45.874] | 59.424 [58.289, 60.552] | 41.958 [40.921, 42.974] | 59.424 [58.289, 60.552] | 64.875 [63.745, 65.996] |
| monet / 4M | BASE | 9.283 [8.900, 9.668] | 42.163 [41.136, 43.161] | 58.818 [57.671, 59.943] | 47.594 [46.507, 48.643] | 61.021 [59.880, 62.137] | 65.868 [64.743, 66.971] |
| monet / 4M | OWN | 7.450 [7.095, 7.811] | 38.499 [37.507, 39.482] | 58.055 [56.917, 59.172] | 44.572 [43.498, 45.609] | 60.814 [59.683, 61.930] | 65.905 [64.787, 67.000] |
| monet / 4M | SIB | 7.561 [7.209, 7.915] | 38.509 [37.510, 39.494] | 58.037 [56.895, 59.154] | 44.536 [43.477, 45.576] | 60.910 [59.779, 62.030] | 65.965 [64.845, 67.065] |

## SIB minus OWN at fixed target categories

| Dataset / refs | Same-window B15 | Sibling B15 | Total B15 | Same-window B2000 | Sibling B2000 | Total B2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex / 2M | -0.069 [-0.243, 0.107] | 0.000 [0.000, 0.000] | -0.069 [-0.243, 0.107] | -0.081 [-0.160, 0.000] | 0.130 [0.080, 0.186] | 0.049 [-0.046, 0.145] |
| openalex / 4M | -0.016 [-0.173, 0.138] | 0.000 [0.000, 0.000] | -0.016 [-0.173, 0.138] | -0.091 [-0.200, 0.020] | 0.075 [0.039, 0.116] | -0.016 [-0.133, 0.101] |
| monet / 2M | 0.341 [0.060, 0.631] | 0.003 [0.000, 0.010] | 0.345 [0.064, 0.636] | 0.023 [-0.052, 0.098] | 0.063 [0.015, 0.124] | 0.086 [-0.005, 0.184] |
| monet / 4M | 0.109 [-0.154, 0.376] | 0.002 [0.000, 0.005] | 0.110 [-0.152, 0.377] | -0.062 [-0.195, 0.073] | 0.044 [0.003, 0.096] | -0.018 [-0.158, 0.122] |

All same-window/sibling/outside-parent components, six budgets, owned/global views, absolute baseline and both continuation-minus-baseline contrasts are retained in the full CSV and source scalar JSON. A sibling gain only counts as full registered success if its B2000 paired lower bound is above zero and same-window B15 lower bound is above −0.5 pp in all four cells.

| Dataset | A anchors with sibling edges | Actual substituted events | Native/query-like A child disagreements | Mean OWN / SIB normalized movement |
| --- | ---: | ---: | ---: | --- |
| openalex | 1,609,751 /2,000,000 | 6,561,543 | 29,453 | 0.01622 / 0.01719 |
| monet | 952,267 /2,000,000 | 3,692,882 | 21,436 | 0.00890 / 0.01007 |

Smaller seam disagreement is not a result criterion and was not used to select this recipe. These layouts are training targets, not a proposed request-time product. Any native gain would still require successful compact distillation. No extra seeds, horizons or coefficients were tried.

Generated November 06, 2026, 10:22 PM EST.

## Relative success versus retaining the original teacher

All four SIB−OWN cells meet the registered interval-supported sibling-B2000 gain and same-window-B15 margin. Total B2000 changes remain unresolved in all four cells; only MONET/2M has a resolved total B15 increase versus OWN. This is a small relational improvement over the matched continuation, not improved overall teacher quality.

| Dataset / refs | SIB minus original teacher B15, pp [95% interval] |
| --- | ---: |
| openalex / 2M | -0.998 [-1.209, -0.788] |
| openalex / 4M | -0.815 [-1.011, -0.620] |
| monet / 2M | -1.848 [-2.156, -1.541] |
| monet / 4M | -1.722 [-2.011, -1.432] |

Both OWN and SIB lose B15 against the original teacher in all four cells. The original dense teacher therefore remains the preferred tight-detail target. Lower agreement was not used as a substitute for recovery.
