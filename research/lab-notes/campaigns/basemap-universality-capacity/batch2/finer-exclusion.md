# Why do finer windows lose recovery?

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-finer-exclusion-v1.json) · [Support-by-partition study](finer-support.md) · [Original finer windows](finer-atlas.md) · [Synthesis](window-synthesis.md)

This diagnostic reconstructs the completed 16→64 window quality changes from stored per-target ranks. Every neighbor eligible in a finer window must also be eligible in its coarse parent. The difference in full-source recovery is therefore the gain on retained targets, minus losses on retained targets, minus coarse-map recovery lost when targets become excluded. Fractional map ties are included exactly.

The retained-target term combines changes in fitted geometry and the competing candidate pool. This accounting identity does not isolate those causes. Newly excluded source mass also includes neighbors the coarse map had already missed; only previously recovered mass contributes to the measured exclusion penalty. Original quality gates and full-source denominators stay fixed.

## OpenAlex

### r1000000-a262144

Shared eligible source mass: +44.434 [+42.597, +46.328]%; newly excluded mass: +21.432 [+20.124, +22.767]%.

| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |
|---|---|---|---|---|
| B15 | +4.310 [+3.926, +4.733] | +2.441 [+2.148, +2.741] | +1.764 [+1.471, +2.090] | +0.104 [-0.430, +0.651] |
| B250 | +7.161 [+6.595, +7.748] | +2.669 [+2.357, +3.001] | +8.893 [+8.021, +9.740] | -4.401 [-5.501, -3.229] |
| B2000 | +4.206 [+3.724, +4.759] | +1.549 [+1.270, +1.842] | +14.824 [+13.698, +15.970] | -12.168 [-13.470, -10.801] |

[Per-query terms, all six budgets, original boundary cohorts and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-exclusion-v1/complete.json). Identity and nesting checks passed.

### r1000000-a65536

Shared eligible source mass: +44.434 [+42.597, +46.328]%; newly excluded mass: +21.432 [+20.124, +22.767]%.

| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |
|---|---|---|---|---|
| B15 | +3.216 [+2.858, +3.587] | +2.214 [+1.901, +2.533] | +0.827 [+0.645, +1.009] | +0.176 [-0.293, +0.638] |
| B250 | +7.188 [+6.621, +7.773] | +4.219 [+3.743, +4.714] | +6.510 [+5.775, +7.246] | -3.542 [-4.655, -2.363] |
| B2000 | +5.143 [+4.596, +5.723] | +3.379 [+2.943, +3.841] | +13.307 [+12.240, +14.421] | -11.543 [-13.008, -10.150] |

[Per-query terms, all six budgets, original boundary cohorts and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-exclusion-v1/complete.json). Identity and nesting checks passed.

### r4000000-a262144

Shared eligible source mass: +47.936 [+46.041, +49.805]%; newly excluded mass: +20.749 [+19.433, +22.162]%.

| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |
|---|---|---|---|---|
| B15 | +2.708 [+2.396, +3.034] | +1.810 [+1.543, +2.077] | +0.820 [+0.664, +0.996] | +0.078 [-0.339, +0.482] |
| B250 | +8.079 [+7.428, +8.783] | +3.639 [+3.275, +4.049] | +5.625 [+4.980, +6.302] | -1.185 [-2.233, -0.052] |
| B2000 | +6.549 [+5.911, +7.188] | +2.565 [+2.214, +2.943] | +11.693 [+10.690, +12.767] | -7.708 [-9.036, -6.361] |

[Per-query terms, all six budgets, original boundary cohorts and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-exclusion-v1/complete.json). Identity and nesting checks passed.

### r4000000-a65536

Shared eligible source mass: +47.936 [+46.041, +49.805]%; newly excluded mass: +20.749 [+19.433, +22.162]%.

| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |
|---|---|---|---|---|
| B15 | +1.784 [+1.530, +2.038] | +1.126 [+0.931, +1.322] | +0.404 [+0.267, +0.566] | +0.254 [-0.085, +0.579] |
| B250 | +7.682 [+7.038, +8.340] | +4.303 [+3.828, +4.792] | +3.229 [+2.767, +3.711] | +0.150 [-0.820, +1.198] |
| B2000 | +6.979 [+6.354, +7.656] | +5.085 [+4.551, +5.638] | +9.395 [+8.477, +10.339] | -7.500 [-8.874, -6.068] |

[Per-query terms, all six budgets, original boundary cohorts and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-exclusion-v1/complete.json). Identity and nesting checks passed.

## MONET

### r1000000-a262144

Shared eligible source mass: +64.382 [+62.168, +66.674]%; newly excluded mass: +10.742 [+9.668, +11.914]%.

| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |
|---|---|---|---|---|
| B15 | +6.556 [+6.055, +7.051] | +4.661 [+4.232, +5.111] | +1.992 [+1.647, +2.344] | -0.098 [-0.788, +0.625] |
| B250 | +4.766 [+4.232, +5.339] | +1.999 [+1.693, +2.350] | +7.513 [+6.614, +8.464] | -4.746 [-5.879, -3.633] |
| B2000 | +1.543 [+1.159, +1.999] | +0.697 [+0.514, +0.911] | +9.577 [+8.555, +10.697] | -8.730 [-9.922, -7.539] |

[Per-query terms, all six budgets, original boundary cohorts and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-exclusion-v1/complete.json). Identity and nesting checks passed.

### r1000000-a65536

Shared eligible source mass: +64.382 [+62.168, +66.674]%; newly excluded mass: +10.742 [+9.668, +11.914]%.

| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |
|---|---|---|---|---|
| B15 | +5.586 [+5.091, +6.061] | +5.052 [+4.531, +5.547] | +1.178 [+0.931, +1.439] | -0.645 [-1.348, +0.052] |
| B250 | +7.038 [+6.367, +7.780] | +5.638 [+4.967, +6.367] | +5.996 [+5.124, +6.875] | -4.596 [-6.061, -3.170] |
| B2000 | +2.057 [+1.680, +2.493] | +2.246 [+1.810, +2.741] | +8.698 [+7.682, +9.733] | -8.887 [-10.176, -7.617] |

[Per-query terms, all six budgets, original boundary cohorts and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-exclusion-v1/complete.json). Identity and nesting checks passed.

### r4000000-a262144

Shared eligible source mass: +66.973 [+64.746, +69.160]%; newly excluded mass: +10.488 [+9.427, +11.621]%.

| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |
|---|---|---|---|---|
| B15 | +4.818 [+4.401, +5.254] | +3.854 [+3.431, +4.271] | +1.029 [+0.794, +1.276] | -0.065 [-0.664, +0.528] |
| B250 | +7.884 [+7.207, +8.581] | +4.121 [+3.646, +4.616] | +5.358 [+4.648, +6.088] | -1.595 [-2.767, -0.410] |
| B2000 | +3.099 [+2.598, +3.685] | +1.784 [+1.419, +2.168] | +8.470 [+7.500, +9.473] | -7.155 [-8.379, -5.937] |

[Per-query terms, all six budgets, original boundary cohorts and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-exclusion-v1/complete.json). Identity and nesting checks passed.

### r4000000-a65536

Shared eligible source mass: +66.973 [+64.746, +69.160]%; newly excluded mass: +10.488 [+9.427, +11.621]%.

| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |
|---|---|---|---|---|
| B15 | +3.223 [+2.878, +3.581] | +3.158 [+2.773, +3.542] | +0.501 [+0.358, +0.684] | -0.436 [-0.938, +0.098] |
| B250 | +8.932 [+8.203, +9.694] | +8.008 [+7.233, +8.776] | +3.717 [+3.145, +4.323] | -2.793 [-4.180, -1.374] |
| B2000 | +4.701 [+4.121, +5.358] | +4.486 [+3.848, +5.156] | +7.292 [+6.328, +8.242] | -7.077 [-8.568, -5.612] |

[Per-query terms, all six budgets, original boundary cohorts and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-exclusion-v1/complete.json). Identity and nesting checks passed.

Validity is established by identity, nested eligibility and exact recall reconstruction. The result explains a scoped tradeoff; it supplies no new map improvement or promotion. Intervals do not include fit/draw variability or simultaneous inference.
