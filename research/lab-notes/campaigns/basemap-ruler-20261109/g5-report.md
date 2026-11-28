# Gate G5: Part E report

Part E ran on November 12 from 10:10 AM to about 12:45 PM Eastern. Pages: `e1-learning.md`, `e2-learning.md`, `e3-learning.md`, `e4-learning.md`. E0's record is `gsv:/data2/latent-basemap-research/ruler-20261109/e/E0.json`.

**E0.**
- **Disk.** /data had 537 GiB free and /data2 265 GiB, so outputs went to /data2 with no overflow. /data2 now has 382 GiB free.
- **Inputs.** All 157 Part E inputs and their symlinks resolve to NVMe. None was archived or missing.
- **Gates** use three-seed means.

## E1: no arm passes; the named arm is net3

At 4M references; seed means for the tiles and refit arms.

| Arm | Topic retention | R1% | Within 3 points of tiles? | R1% ≥ 77? | Pass |
| --- | ---: | ---: | --- | --- | --- |
| tiles (comparison) | 75.9 | 64.4 | | | |
| net2 | 74.7 | 71.7 | yes | no | no |
| **net3** | **75.8** | **71.9** | yes | no | no |
| mean3 | 74.9 | 70.4 | yes | no | no |
| refit2 | 75.0 | 68.7 | yes | no | no |
| refit3 | 75.1 | 69.5 | yes | no | no |
| `UC_W2048_D3` alone | 62.6 | 79.5 | | | |

- **Dropping the tiles costs at most 1.2 points of topic retention and recovers 4 to 8 points of R1%.** None of the arms reaches the network's 79.5.
- **The named arm is net3** (the no-tile arm with the highest topic retention). It is 3D, so E3 and E4 use it as is.
- **net3 keeps the network's overview.** A placed query lands a median 5 network radii from the network's own position for it. The refits rearrange the map: a median 86 to 247 radii even after alignment.

**Retention against references per centroid, redrawn without tiles** (net3, OpenAlex topic retention; references per centroid in parentheses):

| Centroids (training rows per centroid) | 1M refs | 2M refs | 4M refs | 8M refs |
| --- | --- | --- | --- | --- |
| 65,536 (31) | 73.6 (15) | 74.1 (31) | 74.4 (61) | 72.0 (122) |
| 262,141 (7.6) | 70.9 (3.8) | 73.8 (7.6) | 75.8 (15) | 74.8 (31) |
| 982,537 (2.0) | 69.0 (1.0) | 71.9 (2.0) | 71.3 (4.1) | 71.3 (8.1) |
| *C1 with tiles, for reference* | | | *75–76 at 4–8, 73–75 at 15, 73 at 31, 71–72 at 61, 69–70 at 122* | |

- **Without tiles the curve is flatter and peaks in the middle,** at 15 to 60 references per centroid.
- **Very few references per centroid (1 to 4) costs 4 to 7 points.**
- **Two training rows per centroid is clearly too few.**

## E2: what sets the ceiling

Tiles arm at 4M; paired gains in topic retention.

| Cell | Change | Topic retention | Gain [95%] | R1% |
| --- | --- | ---: | --- | ---: |
| a | tiles arm | 75.6 | | 64.4 |
| b | October's exact-anchor routing | 80.2 | +4.6 [+2.6, +6.6] | 73.8 |
| c | full centroid vectors, not pq32 | **85.7** | **+10.1 [+7.3, +12.8]** | 70.3 |
| d | centroids at their members' mean position | 77.2 | +1.6 [+0.1, +3.2] | 64.5 |
| e | 262K real training points, not centroids | 76.9 | +1.3 [−1.7, +4.4] | 62.1 |
| f | exact frozen-support cell | 83.6 | +8.0 [+5.2, +10.9] | 73.9 |
| net3 | no tiles, pq32 | 75.8 | | 71.9 |
| net3 + c | no tiles, full vectors | **86.2** | **+10.4 [+7.7, +13.0]** | **76.8** |
| net3 + e | no tiles, real points | 75.4 | −0.4 [−3.5, +2.6] | 68.9 |

- **The 32-byte codes set the ceiling.** Full vectors alone recover more than the 8-point gap.
- **Routing is next,** and it is where the tiles arm lost its broad recall.
- **The centroid layout and the use of centroids** instead of real points cost about 1 to 2 points.
- **The cells interact.** Their gains add to 17.6, more than twice the gap.
- **The best cell measured in the campaign is net3 with full vectors:** 86.2 topic retention, 85.2 top 0.1%, 14.1 B15 and 76.8 R1% (at the 77 line).

## E3: MONET with net3. Fail on one condition

At 262K centroids and 4M references, against `UC_W2048_D3` (paired):

| Measure | Network | pq32 layer | Exact layer | pq32 share of exact gain |
| --- | ---: | --- | --- | ---: |
| Top 0.1% | 76.6 | 87.8 (+11.2 [+10.4, +12.0]) | 93.2 (+16.5) | 68% (pass) |
| CLIP retention | 76.5 | 82.3 (+5.7 [+5.2, +6.3]) | 87.5 (+11.0) | **52% (fail)** |
| B15 | 6.5 | 10.8 | 18.4 | |
| R0.1% | 84.7 | 73.4 | 81.4 | |
| R1% | 90.9 | 86.0 | 89.5 | |

- **The layer beats the network on both pass measures.** But pq32 keeps under two thirds of the exact gain on CLIP.
- **It cuts R0.1% by 11 points with pq32,** and by 3 with exact vectors.
- **Full population (69.7M) was not run.** Its forecast was 30 to 44 CPU-core hours, over the 30-hour gate. Staging its vectors would also take 107 GB.
- **Prediction, from E1's table:** about 69% topic retention at 266 references per centroid. It is a statement about shape, since MONET has no topic labels. The prediction stays unchecked.

## E4: the viewer

- **Link:** `http://gsv.local:5302/?dataset=openalex-ruler-net3-4m-512-20261112` (staging, LAN only, systemd units `ruler-e4-vite` and `ruler-e4-data`).
- **What it shows.** The 4M references at their net3 positions. Fields appear as sources, with exact field mixes per voxel, titles in the reader, and the net2 minimap.
- **Load.** 0.85 MB of ranged data at boot and 1.8 MB after flying out of the cloud.
- **D3's levels are computed but not drawn,** because drawing them needs viewer code. The options run from labels on the minimap (about 100 lines) to far-field 3D labels (about 300 lines). Screenshots and details are in `e4-learning.md`.

## Decision at G5: plan a 100M MiniLM build?

**The design the evidence points to:** the network (`UC_W2048_D3`-type, 3D) plus a global e-means centroid file. Each point is placed against its 15 nearest centroids by `micro_source10`. There are no tiles, no partition, no floorplan and no centroid layout.

**The open choice is the code.** pq32 keeps about 76% of topic accuracy on OpenAlex and fails E3's CLIP condition. Full vectors keep 86%, but cost 26 times pq32's bytes in float16, or 52 times in float32. A middle code (pq64, pq96, 8-bit scalar) is untested. It is the measurement to make before choosing; at 4M on OpenAlex it would take about 2 CPU-hours per code.

**Forecast for 100M points, from Part E measurements.** These are linear scalings with brute-force GPU search; an IVF-assisted search would cut the larger counts. The network row is from G3.

| Stage | Measured on | 2^18 centroids | 2^21 | 2^23 |
| --- | --- | ---: | ---: | ---: |
| Network fit and projection | G3 | about 3 GPU-h + 5 core-h | same | same |
| Global e-means, 3 epochs | D2 (2^18, 2^21 on 100M MiniLM); 2^23 scaled ×4 | 0.21 GPU-h | 0.74 GPU-h | about 3 GPU-h |
| Centroid positions (project through the network) | E1 | seconds | seconds | about 1 core-min |
| Search, 15 nearest over all centroids | E1: 15.6 s per million points at 262K, 85 s at 982K | 0.43 GPU-h | about 5 GPU-h | about 20 GPU-h |
| Placement, `micro_source10` | E1: 8M in 270 s on 8 processes | about 8 core-h | about 8 core-h | about 8 core-h |
| **Total** | | **about 3.7 GPU-h, 13 core-h** | **about 9 GPU-h, 13 core-h** | **about 26 GPU-h, 13 core-h** |
| Bytes per request, pq32 (code + 3 × float64 position + codebook) | | 15.5 MB | 118 MB | 470 MB |
| Bytes, float16 full vectors | | 409 MB | 3.3 GB | 13 GB |

The design is cheaper than G3's tiled forecast: there is no layout, and placement drops from 31 to about 8 core-hours.

**Expected OpenAlex-like topic retention at 100M**, read from E1's no-tile table (pq32). Training rows per centroid would equal references per centroid if the fit sees all 100M rows.

| Centroids | References per centroid | Expected | Basis |
| --- | ---: | --- | --- |
| 2^18 | 381 | about 68 | Extrapolated 1.6 doublings past the last measured point: 65K centroids give 72.0 at 122 per centroid and fall 2.4 points per doubling. |
| 2^21 | 48 | about 74 to 75 | Inside the measured peak: 74.1 to 74.4 at 31 to 61 per centroid, and 74.8 at 31. |
| 2^23 | 12 | about 75 to 76 | Near the best measured cell: 75.8 at 15 per centroid with 7.6 training rows per centroid. The 1M-centroid row (71 to 72 at 4 to 8 per centroid) shows a risk if the e-means fit is undertrained per centroid. |

With full vectors, E2 suggests about 10 points more at each size, measured at one size only.

**How far E3 supports this: not at all at full population,** since that check did not run. E3 shows the design carrying to a second space at 4M, with the same code penalty. The 100M numbers also assume MiniLM behaves like OpenAlex DenseOn, which none of Part E tested.

**Owner decisions.**
1. **Whether to plan the 100M build with this design.**
2. **Which code:** run the middle-code test first, or accept pq32 or full vectors.
3. **Centroid count:** 2^21 is the measured sweet spot. 2^23 may add a point at about three times the GPU cost.
4. **Whether to fund the E3 full-population check** (30 to 44 core-hours) before trusting the extrapolation.
5. **Whether to add level labels to the viewer** (option A or C in `e4-learning.md`).

## Resources used in Part E

| Resource | Used | Ceiling |
| --- | --- | --- |
| GPU | about 0.5 GPU-stage hours: E1 0.35 (searches, graphs, the 1M fit; one out-of-memory retry), E2 0.06, E3 0.1 | 4 |
| CPU | about 33 core-hours, summed from the systemd units: E1 28, E2 3, E3 1.4, E4 under 0.5 | 150 |
| New storage | about 21 GiB: `e/` 18 GiB, including the 7.2 GB viewer inputs and pack, plus the rebuilt 2.9 GB MONET training cache | 80 GiB |

**Incidents.**
- The 1M-centroid GPU step ran out of memory in D1's training assignment (a 61 GiB score block). The block was capped at 1 GiB and the step rerun.
- Four queue units ended "failed" because their shared script was edited while they ran. Bash hit a parse error at the final `echo`, after every cell and score had completed. Every expected score file was checked present: 45 L0 files for E1 and E2, 12 R1 MONET files for E3, and 4 for the D2 network.
- Nothing was moved, deleted or archived.
