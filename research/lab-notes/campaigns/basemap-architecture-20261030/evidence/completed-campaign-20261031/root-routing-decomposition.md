# The root repair changes visibility more than broad ranking

[Prospective design](root-routing-decomposition-plan.md) · [Complete root-repair result](tapered-root-bulk.md) · [Window synthesis](window-synthesis.md)

H49 explains the existing H48 quality changes without a new fit, source query or ranking pass. Every source target is classified as visible in both versions, newly visible, removed or invisible in both. At each budget, new-target gains minus removed-target losses plus common-target gains minus common-target losses exactly reconstruct the measured change.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-root-routing-decomposition-v1.json). Bounds: **0.450 CPU-core hours, zero GPU-stage hours,0.017GiB**. All old source weights, target identities and actual clipped budgets remain fixed to their original profiles.

## OpenAlex

| Windows | Common visible mass, % | Newly visible, % | Removed, % | Invisible in both, % |
|---|---:|---:|---:|---:|
| 16 | 57.858 | 7.038 | 8.008 | 27.096 |
| 64 | 35.794 | 10.228 | 8.639 | 45.339 |

| Windows / budget | Newly visible recovery | Removed recovery | Common-target gain | Common-target loss | Net change |
|---|---|---|---|---|---|
| 16 / B15 | +0.794 [+0.599, +0.996] | +0.716 [+0.553, +0.892] | +0.189 [+0.124, +0.260] | +0.423 [+0.286, +0.586] | -0.156 [-0.443, +0.117] |
| 16 / B2000 | +5.267 [+4.544, +5.990] | +5.684 [+4.909, +6.465] | +0.273 [+0.169, +0.397] | +0.182 [+0.111, +0.260] | -0.326 [-1.322, +0.677] |
| 64 / B15 | +1.842 [+1.549, +2.155] | +1.296 [+1.074, +1.523] | +0.326 [+0.221, +0.443] | +0.618 [+0.469, +0.768] | +0.254 [-0.150, +0.651] |
| 64 / B2000 | +9.102 [+8.184, +9.993] | +7.018 [+6.289, +7.747] | +0.163 [+0.104, +0.228] | +0.182 [+0.098, +0.273] | +2.064 [+0.970, +3.164] |

All entries are source-mass percentage points with conditional95% family intervals. Removed/common losses are displayed as positive magnitudes and are subtracted in the identity. Their intervals cannot be added as independent effects.

[Every budget, per-query term and original source/overview cohort](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/root-routing-decomposition-v1/analysis.json).

| Windows | Query owner unchanged | Query owner changed | Exact common-target coordinate witnesses |
|---|---:|---:|---:|
| 16 | 879 | 145 | 8,639 |
| 64 | 748 | 276 | 5,240 |

For unchanged-owner queries, the query and every common-visible target have exactly the same native coordinates. Their common-target rank changes therefore reflect changed eligible competitors. For changed-owner queries, geometry and competition remain bundled. These owner-change cohorts are descriptive post-intervention subsets.

## MONET

| Windows | Common visible mass, % | Newly visible, % | Removed, % | Invisible in both, % |
|---|---:|---:|---:|---:|
| 16 | 71.237 | 5.853 | 3.887 | 19.023 |
| 64 | 59.902 | 7.643 | 4.479 | 27.975 |

| Windows / budget | Newly visible recovery | Removed recovery | Common-target gain | Common-target loss | Net change |
|---|---|---|---|---|---|
| 16 / B15 | +1.543 [+1.217, +1.901] | +0.944 [+0.710, +1.211] | +0.332 [+0.208, +0.475] | +0.885 [+0.684, +1.107] | +0.046 [-0.391, +0.469] |
| 16 / B2000 | +5.397 [+4.544, +6.276] | +3.431 [+2.838, +4.102] | +0.091 [+0.039, +0.150] | +0.078 [+0.026, +0.143] | +1.979 [+1.029, +3.021] |
| 64 / B15 | +2.389 [+2.005, +2.806] | +1.452 [+1.159, +1.784] | +0.475 [+0.319, +0.658] | +1.120 [+0.872, +1.387] | +0.293 [-0.221, +0.827] |
| 64 / B2000 | +7.305 [+6.387, +8.294] | +4.245 [+3.646, +4.942] | +0.065 [+0.020, +0.117] | +0.046 [+0.013, +0.085] | +3.079 [+2.018, +4.128] |

All entries are source-mass percentage points with conditional95% family intervals. Removed/common losses are displayed as positive magnitudes and are subtracted in the identity. Their intervals cannot be added as independent effects.

[Every budget, per-query term and original source/overview cohort](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/root-routing-decomposition-v1/analysis.json).

| Windows | Query owner unchanged | Query owner changed | Exact common-target coordinate witnesses |
|---|---:|---:|---:|
| 16 | 909 | 115 | 10,655 |
| 64 | 822 | 202 | 8,776 |

For unchanged-owner queries, the query and every common-visible target have exactly the same native coordinates. Their common-target rank changes therefore reflect changed eligible competitors. For changed-owner queries, geometry and competition remain bundled. These owner-change cohorts are descriptive post-intervention subsets.

**Validity:** every source-membership, coverage and six-budget identity passes. **Mechanism:** visibility and common-target ranking contributions are separated; a restricted coordinate-identity control identifies competition effects for unchanged-owner queries. **Utility:** inherited H48 outcomes and gates are unchanged. **Promotion:** not assessed.

This does not establish a general smooth router, universal transfer, natural seam frequency or a better default map. The root change remains a promising bounded direction with unresolved tight-tail and population tradeoffs.
