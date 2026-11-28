# Global and local maps on the same unseen population

[Prospective design](global-window-bridge-plan.md) · [Full-population global results](capacity-full-corpus.md) · [Native local results](local-support.md) · [Synthesis](window-synthesis.md)

**Population scope update:** the later [matched4M/full comparison](global-window-full.md) finds that MONET’s broad window penalty becomes unresolved at69.72M, while OpenAlex retains a resolved broad loss. The visibility-only mechanism below remains specific to1M; it does not establish a universal system ranking.

H45 creates a paired comparison at one million unseen references using exactly the same1,024 exposed query families, source targets and evaluation arithmetic. The global map is the existing full-horizon width2048 3D function trained on4M examples. Local maps use the existing262k native support,16/64 windows and fixed overview. This compares systems with different training and serving costs.

The three new evaluations reuse identical global coordinates: all references, only the16-window candidates, and only the64-window candidates. Native profiles are reused after exact identity checks. Restricting global candidates isolates visibility. Replacing those coordinates with native charts then changes fitting, support, geometry and insertion together. Each per-query decomposition is checked.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-global-window-bridge-v1.json). New work is CPU-only, bounded by **4.250 CPU-core hours and 0.035 GiB**, with no fitting or coordinate reconstruction. [Actual and inherited costs](resource-accounting.md).

## OpenAlex

| Map / visible references | B15, % | B250, % | B2000, % | Coverage, % | Zero B15, % |
|---|---:|---:|---:|---:|---:|
| [global_all](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/global-window-bridge-v1/global_all.json) | 6.081 | 37.552 | 63.236 | 100.000 | 55.762 |
| [global_16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/global-window-bridge-v1/global_16.json) | 6.185 | 32.116 | 49.518 | 65.866 | 56.055 |
| [native_16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 65.866 | 52.930 |
| [global_64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/global-window-bridge-v1/global_64.json) | 5.801 | 25.859 | 37.617 | 44.434 | 56.934 |
| [native_64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/1000000-dense.json) | 7.129 | 28.001 | 39.473 | 44.434 | 50.195 |

| Paired change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| native_16_minus_global | +0.944 [+0.280, +1.621] | -5.150 [-6.706, -3.620] | -11.595 [-13.275, -9.857] |
| visibility_16 | +0.104 [-0.247, +0.430] | -5.436 [-6.445, -4.434] | -13.717 [-15.104, -12.396] |
| local_geometry_bundle_16 | +0.840 [+0.195, +1.472] | +0.286 [-0.860, +1.354] | +2.122 [+1.126, +3.047] |
| native_64_minus_global | +1.048 [+0.306, +1.778] | -9.551 [-11.179, -7.832] | -23.763 [-25.612, -21.816] |
| visibility_64 | -0.280 [-0.729, +0.176] | -11.693 [-13.073, -10.306] | -25.618 [-27.324, -23.880] |
| local_geometry_bundle_64 | +1.328 [+0.729, +1.895] | +2.142 [+1.289, +3.034] | +1.855 [+1.152, +2.533] |

[All paired cohorts, original utility guards and exact decomposition checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/global-window-bridge-v1/contrasts.json). Every linked profile retains the full six-budget/tail/zero/coverage/excluded/missed/inverse/source-excess/density/collision assessment. Fractions use the full declared reference population and are clipped by eligibility.

Primary guard results: B2000_guard: not passed; useful_B15: not passed; zero_B15_guard: passed / B2000_guard: not passed; useful_B15: not passed; zero_B15_guard: passed.

## MONET

| Map / visible references | B15, % | B250, % | B2000, % | Coverage, % | Zero B15, % |
|---|---:|---:|---:|---:|---:|
| [global_all](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/global-window-bridge-v1/global_all.json) | 14.186 | 66.615 | 85.820 | 100.000 | 29.004 |
| [global_16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/global-window-bridge-v1/global_16.json) | 14.082 | 58.008 | 70.781 | 75.124 | 29.199 |
| [native_16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 75.124 | 27.051 |
| [global_64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/global-window-bridge-v1/global_64.json) | 13.704 | 52.174 | 62.389 | 64.382 | 29.102 |
| [native_64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/1000000-dense.json) | 14.668 | 52.689 | 62.585 | 64.382 | 27.637 |

| Paired change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| native_16_minus_global | +0.579 [-0.326, +1.550] | -9.180 [-10.931, -7.448] | -14.505 [-16.289, -12.734] |
| visibility_16 | -0.104 [-0.566, +0.319] | -8.607 [-9.948, -7.318] | -15.039 [-16.550, -13.489] |
| local_geometry_bundle_16 | +0.684 [-0.156, +1.543] | -0.573 [-1.693, +0.508] | +0.534 [-0.221, +1.309] |
| native_64_minus_global | +0.482 [-0.456, +1.471] | -13.926 [-15.814, -12.057] | -23.236 [-25.202, -21.386] |
| visibility_64 | -0.482 [-1.035, +0.065] | -14.440 [-16.068, -12.793] | -23.431 [-25.287, -21.575] |
| local_geometry_bundle_64 | +0.964 [+0.124, +1.823] | +0.514 [-0.384, +1.439] | +0.195 [-0.312, +0.684] |

[All paired cohorts, original utility guards and exact decomposition checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/global-window-bridge-v1/contrasts.json). Every linked profile retains the full six-budget/tail/zero/coverage/excluded/missed/inverse/source-excess/density/collision assessment. Fractions use the full declared reference population and are clipped by eligibility.

Primary guard results: B2000_guard: not passed; useful_B15: not passed; zero_B15_guard: not passed / B2000_guard: not passed; useful_B15: not passed; zero_B15_guard: not passed.

![Matched visibility and local geometry effects](figures/global-window-bridge-v1.svg)

**Validity:** same query/family/reference/source-target identities, qualified exact ranks and eligibility controls. **Mechanism:** visibility is isolated; native geometry remains a system bundle. **Utility:** modest tight-detail gains can coexist with large broader-neighborhood losses. **Promotion:** not assessed.

This result uses retained canonical GPU-FP32 global coordinates at1M. It does not turn earlier unmatched full-population means into paired evidence. Existing global and native performance reports have different timing scopes; no causal speed ratio is inferred. Coordinates remain fixed, and no displacement between unrelated coordinate frames is compared.

Intervals condition on fixed fits and exposed development families. No seed/draw replication, confirmation, transfer or universality claim is made. A failed guard does not reject local layouts as a family.
