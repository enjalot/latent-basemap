# Does 3D detail help a reusable window?

[Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-native3d-detail-v1.json) · [Atlas controls](hierarchy-atlas-report.md) · [Insertion cost](insertion-performance.md) · [Seams](seam-report.md)

The existing 2D overview stays fixed. This comparison fits native 3D detail charts on the same training support, source graphs and sixteen windows as the 2D atlas. The same frozen training anchors insert every unseen point independently. A matched global 3D layout provides a dimension control; it does not replace the overview.

Output dimension is the only recipe parameter changed. Random initialization has a different shape and the optimizer follows a different realized stream. Equal epochs do not mean equal floating-point work. Each pair must have identical fuzzy graph edges and total weight. These are exploratory fixed-fit comparisons in OpenAlex and MONET, without seed or draw replication.

The full new bounds are 22.556 CPU-core hours, 0.167 GPU-stage hours, and 0.20 GiB retained storage. These are admission ceilings, not spending targets.

## openalex

Global fit: 23.09 seconds; exact matched fuzzy graph work verified. [Fit and chart identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/global-fit.json).

Local fit: 23.96 seconds; exact matched fuzzy graph work verified. [Fit and chart identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/local-fit.json).

| Population / view | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| fitted / root_all | +6.016 [+5.091, +6.901] | +8.490 [+7.083, +9.870] | +5.260 [+3.854, +6.680] | -21.680 [-26.562, -16.797] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/fitted-contrasts.json) |
| fitted / local_window | +3.411 [+2.643, +4.219] | +0.729 [-0.039, +1.484] | +1.706 [+1.003, +2.422] | -8.984 [-12.305, -5.664] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/fitted-contrasts.json) |
| 65536 / root_all | +3.439 [+3.187, +3.706] | +14.289 [+13.683, +14.906] | +17.523 [+16.810, +18.281] | -20.874 [-22.485, -19.335] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/65536-contrasts.json) |
| 65536 / local_window | +2.876 [+2.642, +3.114] | +5.646 [+5.216, +6.038] | +1.444 [+1.221, +1.657] | -15.332 [-16.846, -13.770] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/65536-contrasts.json) |
| 262144 / root_all | +2.088 [+1.904, +2.272] | +11.060 [+10.514, +11.595] | +18.807 [+18.107, +19.552] | -16.455 [-17.896, -15.112] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/262144-contrasts.json) |
| 262144 / local_window | +1.948 [+1.756, +2.135] | +6.808 [+6.391, +7.222] | +5.037 [+4.616, +5.430] | -13.940 [-15.381, -12.451] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/262144-contrasts.json) |
| 262144-fixed65536 / root_all | +1.247 [+1.094, +1.385] | +8.255 [+7.832, +8.695] | +16.751 [+16.069, +17.430] | -11.279 [-12.598, -9.960] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / local_window | +1.077 [+0.938, +1.213] | +5.184 [+4.814, +5.545] | +4.852 [+4.458, +5.241] | -10.913 [-12.207, -9.473] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/262144-fixed65536-contrasts.json) |

The 65,536 and 262,144 rows are clean heldout reference populations. The fixed-target row keeps the original 65,536-source targets while increasing competing references. Fitted512 support queries are a separate population and cannot identify an insertion penalty on their own. Coverage and candidate payload must remain exactly equal within each dimension pair.

| Alignment frame | Root-to-child median / root RMS | Sibling median / root RMS |
|---|---|---|
| native3d | 0.3226 | 0.4591 |
| overview2d_plane | 0.4167 | 0.4516 |

[Boundary cohorts, planar/height components and raw movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/native3d-detail-v1/movement.json). Training-only alignment to a2Dplane leaves out-of-plane reflection unidentified. These measurements describe same-point view disagreement, not a continuous pan or an identified shared3Daxis.

## monet

Global fit: 43.74 seconds; exact matched fuzzy graph work verified. [Fit and chart identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/global-fit.json).

Local fit: 23.05 seconds; exact matched fuzzy graph work verified. [Fit and chart identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/local-fit.json).

| Population / view | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| fitted / root_all | +8.828 [+7.448, +10.248] | +3.203 [+1.810, +4.688] | +2.331 [+0.807, +3.789] | -6.055 [-9.180, -2.930] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/fitted-contrasts.json) |
| fitted / local_window | +1.810 [+0.964, +2.552] | +1.224 [+0.495, +1.966] | +1.185 [+0.547, +1.888] | -0.977 [-3.125, +0.977] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/fitted-contrasts.json) |
| 65536 / root_all | +6.053 [+5.521, +6.562] | +12.759 [+11.940, +13.571] | +10.379 [+9.563, +11.275] | -15.552 [-16.968, -14.160] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/65536-contrasts.json) |
| 65536 / local_window | +3.626 [+3.301, +3.953] | +3.644 [+3.208, +4.079] | +0.583 [+0.386, +0.783] | -10.107 [-11.353, -8.838] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/65536-contrasts.json) |
| 262144 / root_all | +4.110 [+3.701, +4.505] | +12.463 [+11.650, +13.290] | +12.669 [+11.795, +13.504] | -15.088 [-16.479, -13.721] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/262144-contrasts.json) |
| 262144 / local_window | +3.024 [+2.736, +3.298] | +5.356 [+4.868, +5.827] | +2.069 [+1.711, +2.430] | -12.207 [-13.526, -10.815] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/262144-contrasts.json) |
| 262144-fixed65536 / root_all | +2.150 [+1.912, +2.386] | +10.768 [+10.041, +11.576] | +12.238 [+11.383, +13.077] | -13.843 [-15.259, -12.378] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / local_window | +1.506 [+1.310, +1.703] | +4.422 [+3.994, +4.842] | +2.332 [+1.958, +2.721] | -9.399 [-10.815, -8.057] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/262144-fixed65536-contrasts.json) |

The 65,536 and 262,144 rows are clean heldout reference populations. The fixed-target row keeps the original 65,536-source targets while increasing competing references. Fitted512 support queries are a separate population and cannot identify an insertion penalty on their own. Coverage and candidate payload must remain exactly equal within each dimension pair.

| Alignment frame | Root-to-child median / root RMS | Sibling median / root RMS |
|---|---|---|
| native3d | 0.6404 | 0.3225 |
| overview2d_plane | 0.6330 | 0.2257 |

[Boundary cohorts, planar/height components and raw movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/native3d-detail-v1/movement.json). Training-only alignment to a2Dplane leaves out-of-plane reflection unidentified. These measurements describe same-point view disagreement, not a continuous pan or an identified shared3Daxis.

## Interpretation limits

Validity, mechanism, utility and promotion remain separate. Passing numerical identity checks validates the comparison. Quality and movement then determine a scoped tradeoff; no outcome promotes a model or rejects the local-chart family. Full source-neighbor mass remains the denominator, including neighbors outside the selected window. Reused anchor arrays reduce experiment cost but do not constitute a new end-to-end insertion benchmark.
