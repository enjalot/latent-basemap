# Do broader targets lose detail in the fit or during insertion?

[Design](locality-roundtrip-plan.md) · [Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-locality-roundtrip-v1.json) · [Unseen target comparison](locality-target.md) · [Synthesis](window-synthesis.md)

H35 compares the existing fixed-15, fixed-64 and capped-radius native 3D fits on the same 512 training probes: 32 distinct-family probes in each of 16 windows. Each probe is scored both at its fitted position and after attraction reinsertion with its own stable ID excluded. The fitted reference coordinates, source-neighbor truth and window assignments match within each target condition.

**The fine-detail loss already appears in fitted coordinates.** Relative to fixed-15 targets, the two broader targets lose roughly 3–5 percentage points of budget-15 source recovery at fitted training positions in both datasets. The target-by-placement interaction does not establish an additional worsening insertion gap. Several interactions are positive. This supports a fitted-neighborhood tradeoff in this diagnostic; it does not prove a sole cause for the separate unseen-population result.

These probes influenced their fits. They are equal-window training diagnostics, not heldout or population-weighted estimates. Other family members may remain among references. Conditional family intervals describe these fixed fits and probes; they do not measure fit variation or a causal training advantage. No training-probe promotion gate is applied.

![Target effects on unseen and separate training populations](figures/locality-fit-insertion-v2.svg)

## OpenAlex

| Target / placement | B15, % | B250, % | B2000, % | Zero B15, % |
|---|---:|---:|---:|---:|
| [fixed15 / fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d3_fitted.json) | 16.328 | 47.487 | 58.242 | 16.406 |
| [fixed15 / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d3_attraction.json) | 15.729 | 47.565 | 58.177 | 18.750 |
| [fixed64 / fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-roundtrip-v1/fixed64_fitted.json) | 12.747 | 46.836 | 58.854 | 22.070 |
| [fixed64 / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-roundtrip-v1/fixed64_attraction.json) | 12.982 | 47.122 | 58.997 | 23.633 |
| [radius64 / fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-roundtrip-v1/radius64_fitted.json) | 13.164 | 46.940 | 58.789 | 22.656 |
| [radius64 / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-roundtrip-v1/radius64_attraction.json) | 13.568 | 47.682 | 58.646 | 22.852 |

The linked profiles retain all six budgets, tails, coverage, inverse reachability, source-distance excess, density and owner cohorts.

| Paired training-probe change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| fixed64_minus_fixed15_fitted | -3.581 [-4.466, -2.721] | -0.651 [-1.289, -0.026] | +0.612 [+0.039, +1.198] |
| fixed64_minus_fixed15_attraction | -2.747 [-3.477, -1.979] | -0.443 [-1.068, +0.208] | +0.820 [+0.234, +1.445] |
| fixed64_attraction_minus_fitted | +0.234 [-0.404, +0.885] | +0.286 [-0.196, +0.781] | +0.143 [-0.104, +0.378] |
| fixed64_placement_interaction | +0.833 [-0.013, +1.693] | +0.208 [-0.339, +0.756] | +0.208 [-0.130, +0.586] |
| radius64_minus_fixed15_fitted | -3.164 [-4.062, -2.279] | -0.547 [-1.185, +0.078] | +0.547 [+0.078, +1.055] |
| radius64_minus_fixed15_attraction | -2.161 [-2.904, -1.393] | +0.117 [-0.417, +0.664] | +0.469 [-0.026, +1.016] |
| radius64_attraction_minus_fitted | +0.404 [-0.286, +1.094] | +0.742 [+0.273, +1.224] | -0.143 [-0.352, +0.026] |
| radius64_placement_interaction | +1.003 [+0.104, +1.901] | +0.664 [+0.117, +1.263] | -0.078 [-0.326, +0.182] |
| radius64_minus_fixed64_fitted | +0.417 [-0.273, +1.120] | +0.104 [-0.495, +0.664] | -0.065 [-0.456, +0.326] |
| radius64_minus_fixed64_attraction | +0.586 [-0.013, +1.172] | +0.560 [+0.039, +1.107] | -0.352 [-0.756, +0.039] |

The placement interaction is `(new attraction − new fitted) − (old attraction − old fitted)`. A negative interaction would indicate an added loss from reinsertion in this matched training scope. Positive values indicate a smaller gap, even when both fitted and reinserted fine-detail quality decline.

[All paired intervals and window cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-roundtrip-v1/contrasts.json). Scientific status: **complete**.

| Target | Mean displacement / window RMS | Fitted top15 retention, % | Median displacement / fitted15 radius |
|---|---:|---:|---:|
| fixed64 | 0.04378 | 48.828 | 0.775 |
| radius64 | 0.04690 | 47.865 | 0.793 |

[Full displacement tails and window cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-roundtrip-v1/mechanics.json). Source recovery and fitted-map neighbor retention are different readouts; a smaller source-recovery gap does not imply exact reconstruction of the fitted map.

## MONET

| Target / placement | B15, % | B250, % | B2000, % | Zero B15, % |
|---|---:|---:|---:|---:|
| [fixed15 / fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d3_fitted.json) | 25.703 | 69.870 | 73.932 | 9.375 |
| [fixed15 / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d3_attraction.json) | 27.604 | 69.661 | 74.154 | 9.180 |
| [fixed64 / fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-roundtrip-v1/fixed64_fitted.json) | 20.924 | 69.948 | 74.557 | 15.234 |
| [fixed64 / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-roundtrip-v1/fixed64_attraction.json) | 24.167 | 70.143 | 74.648 | 10.547 |
| [radius64 / fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-roundtrip-v1/radius64_fitted.json) | 21.615 | 69.766 | 74.336 | 13.086 |
| [radius64 / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-roundtrip-v1/radius64_attraction.json) | 24.492 | 69.896 | 74.661 | 9.180 |

The linked profiles retain all six budgets, tails, coverage, inverse reachability, source-distance excess, density and owner cohorts.

| Paired training-probe change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| fixed64_minus_fixed15_fitted | -4.779 [-5.859, -3.685] | +0.078 [-0.534, +0.703] | +0.625 [+0.091, +1.159] |
| fixed64_minus_fixed15_attraction | -3.437 [-4.531, -2.344] | +0.482 [-0.273, +1.341] | +0.495 [+0.026, +0.990] |
| fixed64_attraction_minus_fitted | +3.242 [+2.344, +4.115] | +0.195 [-0.196, +0.586] | +0.091 [-0.013, +0.247] |
| fixed64_placement_interaction | +1.341 [+0.208, +2.448] | +0.404 [-0.104, +0.951] | -0.130 [-0.469, +0.156] |
| radius64_minus_fixed15_fitted | -4.089 [-5.157, -2.995] | -0.104 [-0.690, +0.495] | +0.404 [+0.052, +0.781] |
| radius64_minus_fixed15_attraction | -3.112 [-4.102, -2.109] | +0.234 [-0.404, +0.964] | +0.508 [+0.117, +0.951] |
| radius64_attraction_minus_fitted | +2.878 [+1.979, +3.763] | +0.130 [-0.286, +0.534] | +0.326 [+0.052, +0.703] |
| radius64_placement_interaction | +0.977 [-0.117, +2.031] | +0.339 [-0.091, +0.781] | +0.104 [-0.221, +0.456] |
| radius64_minus_fixed64_fitted | +0.690 [-0.326, +1.667] | -0.182 [-0.729, +0.326] | -0.221 [-0.651, +0.182] |
| radius64_minus_fixed64_attraction | +0.326 [-0.664, +1.276] | -0.247 [-0.977, +0.391] | +0.013 [-0.234, +0.299] |

The placement interaction is `(new attraction − new fitted) − (old attraction − old fitted)`. A negative interaction would indicate an added loss from reinsertion in this matched training scope. Positive values indicate a smaller gap, even when both fitted and reinserted fine-detail quality decline.

[All paired intervals and window cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-roundtrip-v1/contrasts.json). Scientific status: **complete**.

| Target | Mean displacement / window RMS | Fitted top15 retention, % | Median displacement / fitted15 radius |
|---|---:|---:|---:|
| fixed64 | 0.01911 | 50.469 | 0.791 |
| radius64 | 0.01660 | 51.263 | 0.805 |

[Full displacement tails and window cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-roundtrip-v1/mechanics.json). Source recovery and fitted-map neighbor retention are different readouts; a smaller source-recovery gap does not imply exact reconstruction of the fitted map.

**Validity:** all seven stages completed, eight full profiles and twenty matched contrasts passed source/identity review. **Mechanism:** the fitted neighborhood changes contribute to the observed training-probe fine-detail decline. **Utility:** assessed on separate unseen profiles in H33, not on these training probes. **Promotion:** not assessed.

[Completed integrity review](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/hierarchy-locality-roundtrip-v1-completed-review-v1.json) · [Resource accounting](resource-accounting.md)
