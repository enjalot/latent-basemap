# How much seam error can chart translations remove?

[Scientific plan](frame-translation-plan.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-frame-translations-v1.json) · [Earlier taper tradeoff](seam-taper.md) · [Resources](resource-accounting.md)

The existing16overview-window charts keep their shapes, scales, source15 interpolation, owner assignment and2D overview. Only one constant translation per chart is fitted. The free arm solves the best globally consistent training offset fit; the guarded arm adds a fixed penalty for movement from the original overview frame. Training correspondences use reserved training records near every shared leaf boundary. No development quality selects those records or the penalty.

A constant offset preserves each chart’s internal geometry in real arithmetic. It can still change inter-chart crowding, sampled boundary jumps and the location of a whole window. FP32 rounding and exact ranking effects remain measured. This diagnoses the translation component of seams; it is not joint geometry training, visible overlap membership, or a continuous-navigation guarantee.

The47-stage roster has full bounds of32.300 CPU-core hours,1.033 GPU-stage hours and0.15GiB retained storage. Complete enrolled forecast at admission:123.391/232 CPU-core hours before closeout reserve,16.608/24 GPU-stage hours. Work begins after both wide3D fits are archived; post-capacity storage forecast is4.289GiB. Earlier fit peak and all36-hour limits remain unchanged.

[Numerical qualification](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-frame-translations-qualification-v1.json): **passed**.

The guarded translation fit is a more promising seam tradeoff than the earlier coordinate taper at the tested populations. It reduces held-out adjacent-view disagreement and mean maximum sampled path jumps while preserving every measured owner-window recovery value. It moves whole charts without changing their internal shapes. This is a mechanism and tradeoff result; no perceptual threshold or promotion was registered.

The free offset fit removes much more seam error but badly crowds the shared frame: at 262,144 references, all-candidate B15 falls 1.341pp in OpenAlex and 1.663pp in MONET; B2000 falls 12.528pp and 7.804pp. Owner-window ranks remain identical. That directly separates inter-chart competition from damage to within-chart geometry.

With the fixed overview guard, all-candidate B15 changes −0.008pp [−0.026,+0.007] in OpenAlex and exactly zero in MONET. OpenAlex retains a small B250 loss of 0.059pp [0.018,0.103] and a small increase in source-distance excess. Both guarded comparisons pass the original B2000 and zero-B15 harm margins; neither passes the positive B15 useful-effect margin. No gate is reinterpreted as a quality improvement.

Mean maximum sampled path jumps fall 0.413→0.286 overview RMS in OpenAlex and 0.305→0.184 in MONET. MONET’s median stays 0.0256, avoiding the earlier taper’s increase on quieter paths. These are 64 synthetic paths with 65 samples each, not a continuous or perceptual guarantee. The guarded fit moves points between map versions by about 0.24 overview RMS on average; mean disagreement with the root view rises descriptively from 0.235→0.295 in OpenAlex and 0.290→0.326 in MONET. Better agreement between adjacent charts therefore does not settle parent/child transitions.

![Chart translations: seam and shared-frame quality tradeoff](figures/frame-translation-tradeoff.svg)

Horizontal bars are conditional intervals for 64 sampled paths; vertical bars are paired family intervals for 4,096 development queries. These are separate estimands, not joint confidence regions. The full six-budget, tail, root/child and cost profiles below remain part of the decision.

## openalex

Fitting used33 adjacent chart pairs,8,448 point incidences and7,521 distinct reserved training records. Same points may participate in several edges; fitting weights edges equally. The original aligned interpolation is bitwise preserved before offsets. [Roster and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/prepare.json).

| Training quantity | Mean squared seam / overview RMS² |
|---|---|
| Original frames | 0.420943 |
| Independent-edge variance lower bound | 0.015947 |
| free | 0.020084 |
| guarded | 0.174765 |

The within-edge variance is3.79% of the baseline squared error. This is training evidence at fixed chart rotations/scales/shapes; it is not a held-out bound or a limit on all seam techniques. The gap above that bound includes incompatible offsets around chart cycles. [Quadratic solution, per-edge residuals, offsets, radius and covariance checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/fit.json).

| Held-out comparison | Nearest-adjacent distance change / overview RMS [95% CI] | Original sibling distance change |
|---|---|---|
| free | -0.4062 [-0.4118, -0.4006] | -0.3865 [-0.3898, -0.3832] |
| guarded | -0.1425 [-0.1465, -0.1385] | -0.1513 [-0.1531, -0.1496] |

[All squared-error profiles, boundary cohorts, tail quantiles, edge coverage and exact alternate-chart identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/same-point.json). The4,096 exposed development queries receive two named chart alternatives; these are diagnostic extrapolations, not new visible memberships.

| Coordinates | Mean maximum sampled jump / overview RMS [95% CI] | Median maximum jump |
|---|---|---|
| root | +0.0769 [+0.0651, +0.0891] | 0.071051 |
| aligned | +0.4125 [+0.3428, +0.4866] | 0.436348 |
| free | +0.1045 [+0.0854, +0.1254] | 0.092159 |
| guarded | +0.2864 [+0.2386, +0.3366] | 0.308111 |

48/64 original synthetic paths cross a window. All paths remain included. Maximum observed within-chart jump change from FP32 arithmetic is3.14e-08 overview RMS. [Paired path effects, crossings, tails and original endpoint identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/trajectory.json). The65samples per path do not establish a supremum or perceptual threshold.

| Reference population / comparison | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| 65536 / free_all | -2.7507 [-2.9313, -2.5749] | -11.7660 [-12.2217, -11.2842] | -9.7786 [-10.2816, -9.2740] | +15.8691 [+14.6973, +16.9922] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/65536-contrasts.json) |
| 65536 / free_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/65536-contrasts.json) |
| 65536 / guarded_all | -0.0277 [-0.0521, -0.0049] | -0.0472 [-0.0765, -0.0195] | +0.2035 [+0.1204, +0.2995] | +0.0244 [-0.0488, +0.1221] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/65536-contrasts.json) |
| 65536 / guarded_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/65536-contrasts.json) |
| 262144 / free_all | -1.3411 [-1.4616, -1.2207] | -8.9909 [-9.4108, -8.5693] | -12.5277 [-13.0259, -11.9938] | +10.5225 [+9.5703, +11.4752] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-contrasts.json) |
| 262144 / free_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-contrasts.json) |
| 262144 / guarded_all | -0.0081 [-0.0260, +0.0065] | -0.0586 [-0.1026, -0.0179] | -0.0228 [-0.0553, +0.0098] | -0.0244 [-0.0977, +0.0488] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-contrasts.json) |
| 262144 / guarded_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-contrasts.json) |
| 262144-fixed65536 / free_all | -0.8659 [-0.9554, -0.7780] | -7.4268 [-7.7832, -7.0409] | -12.3942 [-12.8743, -11.9124] | +8.3252 [+7.4463, +9.2041] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / free_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / guarded_all | -0.0081 [-0.0195, +0.0000] | -0.0618 [-0.1042, -0.0244] | -0.0293 [-0.0570, -0.0016] | +0.0732 [+0.0000, +0.1709] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / guarded_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/262144-fixed65536-contrasts.json) |

[Fixed-target competition versus changing targets](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/density-contrasts.json).

[Version movement and retained-overview residual](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/movement.json).

Complete insertion: fresh-worker guarded first point3.803s; source support192.0MiB, root+aligned chart coordinates1.000MiB, both offset arms512bytes. [All raw cold/warm request components and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/frame-translations-v1/performance.json).

| Rule / request rows | Median warm request, ms | Observed min–max, ms |
|---|---|---|
| aligned / 1 | 144.738 | 73.674–165.458 |
| aligned / 32 | 193.212 | 158.731–232.814 |
| aligned / 256 | 186.533 | 183.486–286.944 |
| aligned / 1024 | 202.072 | 173.412–339.665 |
| free / 1 | 97.597 | 90.220–107.729 |
| free / 32 | 141.485 | 126.071–183.626 |
| free / 256 | 151.180 | 146.455–162.042 |
| free / 1024 | 183.564 | 159.859–196.446 |
| guarded / 1 | 91.281 | 85.683–91.417 |
| guarded / 32 | 163.061 | 144.073–178.325 |
| guarded / 256 | 183.950 | 177.491–185.686 |
| guarded / 1024 | 165.943 | 156.054–205.167 |

The guarded offset itself takes a median 5.99 microseconds for one point and 15.04 microseconds for 1,024 points. Complete requests still take 91.3ms and 165.9ms respectively: source preparation and anchor lookup dominate this measured pipeline. The seam intervention adds little arithmetic, but does not remove those insertion costs.

The measured pipeline includes existing embedding/PCA, both source lookups, routing, interpolation and offsets. Encoder, map-neighbor ranking, networking and rendering are excluded. Shared host/order and three observations do not establish latency tails or causal speedup.

## monet

Fitting used33 adjacent chart pairs,8,448 point incidences and7,673 distinct reserved training records. Same points may participate in several edges; fitting weights edges equally. The original aligned interpolation is bitwise preserved before offsets. [Roster and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/prepare.json).

| Training quantity | Mean squared seam / overview RMS² |
|---|---|
| Original frames | 0.437433 |
| Independent-edge variance lower bound | 0.007047 |
| free | 0.008442 |
| guarded | 0.171517 |

The within-edge variance is1.61% of the baseline squared error. This is training evidence at fixed chart rotations/scales/shapes; it is not a held-out bound or a limit on all seam techniques. The gap above that bound includes incompatible offsets around chart cycles. [Quadratic solution, per-edge residuals, offsets, radius and covariance checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/fit.json).

| Held-out comparison | Nearest-adjacent distance change / overview RMS [95% CI] | Original sibling distance change |
|---|---|---|
| free | -0.4898 [-0.4939, -0.4856] | -0.5596 [-0.5617, -0.5575] |
| guarded | -0.1713 [-0.1752, -0.1675] | -0.2480 [-0.2492, -0.2468] |

[All squared-error profiles, boundary cohorts, tail quantiles, edge coverage and exact alternate-chart identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/same-point.json). The4,096 exposed development queries receive two named chart alternatives; these are diagnostic extrapolations, not new visible memberships.

| Coordinates | Mean maximum sampled jump / overview RMS [95% CI] | Median maximum jump |
|---|---|---|
| root | +0.0435 [+0.0329, +0.0543] | 0.040222 |
| aligned | +0.3048 [+0.2282, +0.3808] | 0.025583 |
| free | +0.0403 [+0.0296, +0.0518] | 0.015149 |
| guarded | +0.1841 [+0.1362, +0.2303] | 0.025583 |

31/64 original synthetic paths cross a window. All paths remain included. Maximum observed within-chart jump change from FP32 arithmetic is1.14e-08 overview RMS. [Paired path effects, crossings, tails and original endpoint identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/trajectory.json). The65samples per path do not establish a supremum or perceptual threshold.

| Reference population / comparison | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| 65536 / free_all | -3.4814 [-3.7354, -3.2404] | -8.7581 [-9.2644, -8.2698] | -4.9951 [-5.4785, -4.5573] | +9.6191 [+8.7402, +10.5469] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/65536-contrasts.json) |
| 65536 / free_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/65536-contrasts.json) |
| 65536 / guarded_all | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0098 [-0.0049, +0.0309] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/65536-contrasts.json) |
| 65536 / guarded_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/65536-contrasts.json) |
| 262144 / free_all | -1.6634 [-1.8197, -1.5186] | -8.3203 [-8.8118, -7.8514] | -7.8044 [-8.2911, -7.3502] | +7.5439 [+6.7383, +8.3496] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-contrasts.json) |
| 262144 / free_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-contrasts.json) |
| 262144 / guarded_all | +0.0000 [+0.0000, +0.0000] | -0.0130 [-0.0358, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-contrasts.json) |
| 262144 / guarded_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-contrasts.json) |
| 262144-fixed65536 / free_all | -0.9928 [-1.0840, -0.9049] | -7.5977 [-8.0209, -7.1663] | -7.9867 [-8.4686, -7.5520] | +7.2510 [+6.5186, +8.0078] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / free_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / guarded_all | +0.0000 [+0.0000, +0.0000] | -0.0130 [-0.0374, +0.0000] | -0.0016 [-0.0049, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / guarded_window | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | [Full profiles and cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/262144-fixed65536-contrasts.json) |

[Fixed-target competition versus changing targets](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/density-contrasts.json).

[Version movement and retained-overview residual](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/movement.json).

Complete insertion: fresh-worker guarded first point21.805s; source support192.0MiB, root+aligned chart coordinates1.000MiB, both offset arms512bytes. [All raw cold/warm request components and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/frame-translations-v1/performance.json).

| Rule / request rows | Median warm request, ms | Observed min–max, ms |
|---|---|---|
| aligned / 1 | 207.571 | 186.508–331.049 |
| aligned / 32 | 275.117 | 266.294–309.910 |
| aligned / 256 | 284.852 | 270.082–352.501 |
| aligned / 1024 | 285.643 | 261.057–488.006 |
| free / 1 | 202.361 | 183.852–202.699 |
| free / 32 | 286.053 | 278.531–293.992 |
| free / 256 | 242.721 | 212.233–274.230 |
| free / 1024 | 255.214 | 246.415–269.307 |
| guarded / 1 | 178.827 | 175.536–187.323 |
| guarded / 32 | 271.920 | 253.161–272.084 |
| guarded / 256 | 247.950 | 243.257–352.025 |
| guarded / 1024 | 267.201 | 247.167–270.479 |

The guarded offset itself takes a median 5.45 microseconds for one point and 14.66 microseconds for 1,024 points. Complete requests still take 178.8ms and 267.2ms respectively: source preparation and anchor lookup dominate this measured pipeline. The seam intervention adds little arithmetic, but does not remove those insertion costs.

The measured pipeline includes existing embedding/PCA, both source lookups, routing, interpolation and offsets. Encoder, map-neighbor ranking, networking and rendering are excluded. Shared host/order and three observations do not establish latency tails or causal speedup.

Validity, mechanism, utility and promotion are reported separately. A training seam reduction is guaranteed by the fitted quadratic objective and is insufficient evidence of utility. No promotion is assessed. Original quality margins stay fixed; unresolved or resource-limited cells do not reject the translation family, let alone hierarchy or local maps.
