# H2: MONET at full size

**Why.** MONET at full size had only been scored with E3's 262K centroids (Q4), which is 266 references per centroid, far past the B15 peak. H2 builds the 69.7M MONET map the way T1 built MiniLM: a better network, centroids fitted on the population at three counts, exact placement, and T1's tiered instrument.

**Setup.**
- **Population and queries.** Q4's 69,722,800 clean references (float16 PCA768 DINO, role order) and R1's 4,096 development queries. No query is a reference.
- **Network (N6).** T2's recipe: width 2048, 3D, seed 42, 650,874 updates. It trains on the first 6M rows of a seeded permutation (seed 20261115) of MONET's free stream rows. 18,998,464 free rows were counted, as Q12 did. All role checks are zero; confirmation-set ids were read as ids only. Graph 0.59 GPU-h, fit 3.08 GPU-h. `model-u650874.pt` and the population coordinates (`network.f32.npy`) are persisted.
- **Centroids**, e-means, 3 epochs, spherical, on the 69.7M:
  - 2^18 flat (803 s, 4.4 GB peak).
  - 2^20 flat (2,095 s, 16.4 GB peak) and 2^20 in parts (`20p`).
  - 2^21 in parts (`21p`): 1,024 coarse cells with largest-remainder allocation by mass, fitted in grouped sequential passes (about 20 min for both part fits).
  - References per centroid: 266, 66 and 33. Empty centroids: 9, 196 and 380.
- **Placement.** One exact float32 pass gives the top 15 of every reference at 2^18, 2^20 and 2^21p, plus 2^20p for the 16M tier: 4.18 GPU-h, 113 s per 0.5M-row chunk. `micro_source10` runs at N6's centroid positions, about 22 min per count on 12 processes. Neighbor ids, offsets and layers are saved.
- **Truth.** Exact on the GPU at 1M, 4M and 16M (prefixes of one seeded permutation, 95 s), and Q4's context at 69.7M (same population, queries and role order).
- **Queries.** Exact top 15, and d50: a pq32 shortlist of 50 with C2's MONET codebook, reranked by float16 vectors.
- **Containers.** Q10's rule at one centroid per 500 rows (139,446 centroids, e-means 5 epochs on 2M training rows). Leiden CPM and mass-weighted k-means, two seeds each.
- Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/h2.py`. Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/h/h2/` (`report.json`, `clip.json`, `occupancy/`, `q10/monet/leiden.json`).

## Result at 69.7M

| Map | Top 0.1% | B15 | B2000 | R0.1% | R1% | CLIP kept | In leaves > 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| network (N6) | 77.3 | 1.3 | 40.9 | 87.5 | 92.1 | 69.9% | 93.8% |
| UC_W2048_D3 network | 76.8 | 1.3 | 39.9 | 86.8 | 91.9 | 69.8% | 93.5% |
| Q4 (E3 262K layer, d50) | 98.1 | 5.6 | 48.2 | 83.0 | 90.5 | 83.1% | 60.2% |
| 2^18 exact | 98.9 | 7.7 | 55.3 | 86.0 | 91.9 | 85.1% | 58.5% |
| 2^18 d50 | 98.9 | 6.9 | 52.2 | 84.9 | 91.4 | 84.4% | |
| 2^20 exact | 99.4 | 13.4 | 53.0 | 86.4 | 91.9 | 88.9% | 68.6% |
| **2^20 d50** | **99.3** | **10.8** | **46.4** | **84.8** | **91.3** | **87.2%** | |
| 2^21p exact | 99.1 | 16.6 | 50.7 | 86.5 | 91.8 | 89.9% | 72.7% |
| 2^21p d50 | 98.7 | 13.0 | 43.2 | 84.4 | 91.1 | 87.7% | |

Occupancy belongs to the reference layer, so it is shown once per count. "CLIP kept" is R1's second opinion: the CLIP similarity of a map's 15 above random, as a share of the true 15's.

**Pass line** at 69.7M: d50 beats the network on top 0.1% with a paired interval above zero, keeps ≥ 95% of the exact layer's gain, and loses ≤ 2 points of R0.1%.

| d50 count | Top 0.1% vs network | Share of exact gain kept | R0.1% vs network | Passes |
| --- | --- | ---: | --- | --- |
| 2^18 | +21.5 (+20.7, +22.4) | 100% | −2.6 (−3.2, −1.9) | no (interval reaches the line) |
| 2^20 | +22.0 (+21.1, +22.8) | 99% | −2.7 (−3.3, −2.0) | no |
| 2^21p | +21.4 (+20.4, +22.3) | 98% | −3.1 (−3.7, −2.4) | no |

**H2 fails its pass line on R0.1%.** The local gain is large and the client path keeps it. But the d50 maps lose 2.6 to 3.1 points of R0.1% against the network, against an allowance of 2.
- **The loss is mostly in the lookup, not the layer.** The exact layers lose only 1.0 to 1.4 points of R0.1% (all within the line).
- **On MONET, d50 finds a different 15.** Its 15 nearest centroids share only 72% (2^18), 57% (2^20) and 49% (2^21p) with the exact 15. On MiniLM, d50 equals exact at full size.
- **The cost shows in B15 and B2000 too** (2^20: B15 10.8 against 13.4, B2000 46.4 against 53.0).
- **What would close the gap:** a longer shortlist (d100, d200), a better MONET codebook than C2's (fitted on 2M training rows at 262K), or float16 vectors for the client. None of these was run in H2.
- Against Q4's 262K layer, every new count's d50 map is better on top 0.1%, B15 (+1.3 to +7.4) and R0.1% (+1.4 to +1.9). On B2000, 2^18 is better (+4.0) but 2^20 and 2^21p are lower (−1.8, −5.0). The N6 network is level with UC on top 0.1% (+0.5, interval crossing zero) and +0.7 on R0.1%.

## How many centroids for MONET

Paired differences between counts, d50, in points:

| References | 2^20 − 2^18: top 0.1% / B15 / B2000 | 2^21p − 2^20: top 0.1% / B15 / B2000 |
| --- | --- | --- |
| 1M | −2.7 / −4.9 / +0.3 | −0.4 / −1.2 / +0.5 |
| 4M | −10.9 / −6.2 / −0.7 | −2.0 / −3.3 / +0.1 |
| 16M | −3.9 / +3.8 / −2.7 | −6.0 / −1.8 / −1.0 |
| **69.7M** | **+0.4 (+0.3, +0.6) / +3.9 / −5.8** | **−0.6 (−0.8, −0.4) / +2.2 / −3.2** |

R0.1% and R1% differ by less than 0.5 points between counts at every tier.

- **At 69.7M, 2^20 is best on top 0.1% and CLIP kept** (87.2% against 84.4% at 2^18). It gives up B2000 to 2^18. 2^21p has the highest B15 but loses top 0.1% and B2000 to 2^20.
- **Recommended MONET count: 2^20 with d50.** Its client file is 46.9 MB (codes 33.6 MB, positions 12.6 MB, codebook 0.8 MB), and each query fetches 76.8 KB of float16 vectors. 2^18 is 12.3 MB and 2^21p is 93.1 MB.
- **MiniLM's rule (15 to 40 references per centroid) does not hold for top 0.1% on images.**
  - On MONET, top 0.1% wants about 60 references per centroid or more. At 16M, 2^18 (61 per centroid) is 98.6 against 94.7 for 2^20 (15 per centroid). At 69.7M, 2^20 (66) beats 2^21p (33).
  - B15 still peaks at few references per centroid, as on MiniLM. Each count's best tier: 2^18 at 4M (15 per centroid) gives 22.3, 2^20 at 16M (15) gives 20.1, and 2^21p at 16M (8) gives 18.8.
  - The rule for images is about 60 references per centroid for top 0.1%, and 8 to 15 if B15 is what matters.
- **Flat against parts at 2^20** (16M, where both were searched): exact flat − parts is −0.6 (−1.1, −0.1) on top 0.1%, +0.7 on B15, and within 0.6 on the rest. d50: within 0.4 everywhere. **Fitting in parts costs nothing material**, so 2^21p is a fair test of 2^21.

## H1's arm on this build (refine-200, min_dist 0.5, seed 42)

The arm was refined on the 2^21p and 2^18 centroids (refinement 218 s at 2^18). It was re-placed from the saved ids and paired against the same count at network positions.

| 69.7M, paired with same count at base | Top 0.1% | B15 | B2000 | R0.1% | R1% | In leaves > 300 (base) | Inside containers (base) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2^21p d50 | −0.1 (−0.2, 0.0) | +0.7 | +0.2 | −2.1 (−2.7, −1.4) | **+2.9** (+2.4, +3.3) | **17.5%** (72.7%) | 69.3% (82.1%) |
| 2^21p exact | −0.1 | +0.9 | +0.1 | −1.7 | +3.1 | | |
| 2^18 d50 | 0.0 | +1.0 | −1.2 | −2.4 (−3.0, −1.9) | +2.1 | 24.3% (58.5%) | 36.2% (57.9%) |
| 2^18 exact | +0.2 | +1.3 | −1.2 | −2.5 | +2.0 | | |

- **At 69.7M and 2^21p the arm meets H1's line on MONET.** 17.5% of rows are in leaves over 300, top 0.1% −0.1, B15 +0.7, and R1% +2.9. At 4M dev it missed (22.5%, −1.6). At 2^18 it misses on occupancy (24.3%). CLIP kept rises slightly (87.7% to 88.0% at 2^21p d50).
- **The cost is again R0.1%, about 2 points.** Combined with d50's own loss, the arm's d50-2^21p map is 5.1 points of R0.1% below the network, so H2's pass line fails by more with the arm than without it.
- **Small tiers lose heavily**, as on MiniLM. At 2^21p, top 0.1% falls 20.5 points at 1M, 17.0 at 4M and 7.0 at 16M. A MONET-sized client file used for a small collection should keep network positions.

## Containers (Q10 rule, 69.7M)

| Target | Leiden: k / true-15 share / top 0.1% share / largest (rows) | k-means over centroids: true-15 / top 0.1% / largest |
| --- | --- | --- |
| 150 | 158 to 161 / 88.6 / 66.6 / 1.04M | 86.8 / 65.5 / 1.14 to 1.30M |
| 512 | 540 to 548 / 84.8 / 56.1 / 363K | 83.7 / 56.8 / 506 to 532K |
| 2,048 | 2,166 to 2,196 / 78.9 / 32.0 / 79K | 77.9 / 34.5 / 144 to 203K |

Mean of two seeds; the seeds differ by at most 0.2 points. Leiden keeps more of a query's true 15 in its container (+1.8, +1.1 and +1.0 points) and caps the largest container lower, as at 19M (Q10). At 2,048, k-means keeps more of the top 0.1% (+2.5). Median container sizes are 396 to 417K, 114 to 118K and 28 to 29K rows; Gini is 0.27 to 0.29.

## Resources

- **GPU:** about 9.9 GPU-stage hours. Network 3.7; e-means 1.0; search 4.2; truth, queries, H1's 16-NN and Q10 about 0.6.
- **CPU:** about 45 core-hours, mostly placement (six full placements at 12 processes) and scoring.
- **Storage:** 131 GiB. This includes the 73 GiB lossless tail staging of the population (`ref-tail.f16.npy`) and 4.9 GiB of float16 client vector files.
