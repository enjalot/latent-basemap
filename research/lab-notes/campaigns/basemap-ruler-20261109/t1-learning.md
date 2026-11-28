# T1: the 100M MiniLM map

**Why.** G6 passed the design on three spaces at 4M to 69.7M references. T1 builds the 100M MiniLM map:
- F5's network;
- D2's global centroid files at 2^21 and 2^18;
- every reference placed exactly against its 15 nearest centroids at build time;
- the d50 lookup for queries.

It then scores the map at full size against the network alone, and decides between the two centroid counts.

## Population

- **Source.** D2's 100M rows: the first 33,333,334 of fineweb-edu and 33,333,333 each of RedPajama-V2 and the Pile, from the benchmark's ordered vector manifest.
- **Exclusions.** These follow the minilm-mix roles-v5 allocation's own eligibility rule.
  - The allocation kept no eligibility mask, so it was recomputed from the bound inputs: identity components over equal stable ids, family keys and exact-vector digests, and the protected closure.
  - The recomputation matches the allocation's receipt exactly:
    - 343,306,976 eligible rows;
    - 33,150,949 external family matches;
    - 1,002,875 external vector matches;
    - dev and test query component ids identical.
- **Owner decision, November 14.** The sealed `test_queries` role was opened as row ids only (`source_rows`, `identity_components`) to exclude its components. No test vectors, truth or results were read.

| Rule, in order | Rows removed |
| --- | ---: |
| D2 rows | 100,000,000 |
| zero-norm rows (already outside D2's fits) | 3,128 |
| invalid-vector quarantine | 0 (already zero-norm) |
| prior held-out registries | 71,976 |
| other registered protected rows | 0 |
| protected component closure (the eligibility rule) | 15,197,786 |
| identity component shared with dev or test queries | 52,537 |
| **population** | **84,674,573** |

- **Queries.** The 4,096 dev queries, in two groups:
  - **inside:** 1,206 are inside D2's 100M rows, so D2's centroid fits saw them;
  - **outside:** 2,890 are not. This is the clean group, and the tables below are on it.
- **Sealed test queries:** 1,196 are inside D2's rows and 2,900 outside. This count comes from the opened row ids.
- **Tiers.** Prefixes of one seeded permutation: proj_8m's 2,380,191 rows that are in the population, in proj_8m order, then the rest shuffled (seed 20261114). Tiers are 1M, 4M, 8M, 32M and the full 84.7M.

## Build

- **Centroids.**
  - **2^21:** Q1's file, unchanged.
  - **2^18:** D2 had already fitted it (e-means, 3 epochs, on the same 100M rows), so it was reused rather than refitted.
  - Population masses:
    - 2^21: median 37, 12,992 empty, largest 496, Gini 0.32;
    - 2^18: median 312, 69 empty, largest 2,346, Gini 0.21.
- **The 99,405-row centroid** (Q1's largest, centroid 16703).
  - All 20 sampled chunks are the same line of dashes (`- - - - …`), at cosine 0.999999 to the centroid.
  - The protected closure removed all but 8 of those rows. As duplicates of protected text they share identity components.
  - It holds no population mass under the exact assignment. The file keeps it, as the plan said.
- **Search.** Exact float32 top 15 for all 100M rows at both counts: one GPU pass of 2.11 hours (80 s per 1M chunk). Float32 fit the forecast, so TF32 was not used.
  - Saved: neighbor ids (`top15-k{21,18}.i32.npy`, 6 GB each), top-1 cosine, and every row's F5-network position.
- **Placement.** micro_source10 against the exact 15 nearest centroids at network positions, 12 processes: 20.5 min at 2^21 and 18.6 min at 2^18.
  - The source-chart offsets are saved (`offset-k*.f16.npy`; position = center + radius × offset).
  - A new network can re-place all 100M rows from the saved neighbor ids without a new search.
- **Queries.** Exact top 15, and the pq32 shortlist of 50 reranked with fetched float16 vectors (d50). pq32 was fitted on 500K population rows.
  - d50 agrees with the exact top 15 on 80.8% of centroids at 2^21 and 88.7% at 2^18.
- **Truth.** Exact float32 neighbors of the queries in the population at every tier: one GPU pass of 7.3 minutes.

**Client file.**

| | 2^21 | 2^18 |
| --- | ---: | ---: |
| pq32 codes | 67.1 MB | 8.4 MB |
| float32 positions | 25.2 MB | 3.1 MB |
| codebook | 0.39 MB | 0.39 MB |
| **client file** | **92.7 MB** | **11.9 MB** |
| float16 centroid vectors, range-read, separate | 1.61 GB | 201 MB |
| fetched per query (50 × 768 B) | 38.4 KB | 38.4 KB |

## Scores, outside queries (2,890)

| References | Map | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | network | 39.1 | 4.9 | 56.4 | 49.1 | 70.1 |
| | d50, 2^21 | 39.3 | 6.9 | 53.0 | 46.1 | 66.5 |
| | d50, 2^18 | 52.0 | 12.4 | 54.0 | 47.6 | 66.7 |
| 4M | network | 40.0 | 1.9 | 44.6 | 53.2 | 73.5 |
| | d50, 2^21 | 47.5 | 7.9 | 45.3 | 52.8 | 71.8 |
| | d50, 2^18 | 82.9 | 14.9 | 48.6 | 55.2 | 72.4 |
| 8M | network | 39.7 | 1.3 | 37.7 | 54.9 | 74.8 |
| | d50, 2^21 | 57.2 | 9.9 | 40.8 | 55.6 | 73.8 |
| | d50, 2^18 | 91.6 | 12.5 | 45.1 | 58.1 | 74.5 |
| 32M | network | 39.7 | 0.6 | 21.7 | 57.7 | 76.8 |
| | d50, 2^21 | 89.8 | 13.0 | 32.6 | 60.7 | 77.0 |
| | d50, 2^18 | 93.4 | 6.7 | 39.3 | 62.4 | 76.8 |
| **84.7M** | network | 39.3 | 0.3 | 13.3 | 59.0 | 77.6 |
| | exact, 2^21 | 97.1 | 10.0 | 30.9 | 64.0 | 79.1 |
| | **d50, 2^21** | **97.2** | **9.9** | 30.8 | **64.1** | **79.1** |
| | exact, 2^18 | 93.6 | 4.1 | 38.0 | 64.1 | 77.7 |
| | d50, 2^18 | 93.7 | 4.0 | **38.0** | 64.2 | 77.8 |

Inside queries (1,206) at 84.7M are within 2 points of the outside group on every measure, and slightly lower:
- network 35.4 top 0.1%;
- d50 at 2^21 96.6;
- d50 at 2^18 93.8.

Having been seen by the centroid fit did not inflate any score.

**Paired, outside queries, 84.7M** (mean and 95% interval):

| | 2^21 | 2^18 |
| --- | --- | --- |
| d50 − network, top 0.1% | +57.9 (+56.7, +58.9) | +54.4 (+53.3, +55.5) |
| d50 − network, R1% | +1.5 (+0.7, +2.4) | +0.2 (−0.7, +1.0) |
| d50 share of the exact layer's top 0.1% gain | 100.1% (99.9, 100.3) | 100.2% (99.9, 100.6) |

**Pass, at both counts.** At the full population the d50 layer beats the network on top 0.1% with a paired interval well above zero, and keeps all of the exact layer's gain, on the outside queries.

## 2^18 against 2^21

Paired d50 differences, outside queries (2^18 minus 2^21):

| References | Top 0.1% | B15 | B2000 | R1% |
| ---: | --- | --- | --- | --- |
| 1M | +12.8 (+11.9, +13.7) | +5.5 | +1.0 | +0.3 |
| 4M | +35.4 (+34.3, +36.3) | +7.0 | +3.3 | +0.6 |
| 8M | +34.4 (+33.4, +35.4) | +2.6 | +4.2 | +0.8 |
| 32M | +3.6 (+2.9, +4.2) | −6.3 | +6.7 | −0.2 |
| **84.7M** | **−3.5 (−3.8, −3.1)** | **−5.9 (−6.3, −5.4)** | **+7.2 (+6.2, +8.2)** | **−1.3 (−2.1, −0.6)** |

- **The better count depends on how many references each centroid holds.**
  - 2^18 wins by a wide margin up to 8M, where 2^21 has 0.5 to 4 references per centroid.
  - Between 32M and 84.7M (15 to 40 per centroid at 2^21) the order turns. At full size 2^21 wins on top 0.1%, B15 and R1%, and 2^18 wins only on B2000.
  - This is Q4's finding (more references per centroid help) seen from the other side.
- **The decision at 100M** (a recommendation; the owner decides at G7):
  - **2^21:** 3.5 points of top 0.1%, 5.9 of B15 and 1.3 of R1% for an 8-times-larger client file (92.7 MB against 11.9 MB). It is the only count that beats the network on R1% at full size.
  - **2^18:** the choice where client size matters more than local precision. It gives up those points and gains 7.2 of B2000.
  - Both keep 100% of the exact gain through d50.
- **R1% at full size.** The 1 to 3 point R1% cost seen at 4M through 69.7M becomes a gain at 84.7M with 2^21 (+1.5). T3 found that no placement setting recovers it at 4M. Population size does.

## Occupancy

These are Q7's leaf measures:
- **Full map:** a 20M-row sample of the population.
- **Containers:** 20 of a 150-container e-means over the 2^18 centroids weighted by mass. Container sizes are 103K to 1.31M rows (median 526K).

| Map | Full map: in leaves > 300 | Largest leaf | Containers: in leaves > 300 | Largest leaf, median |
| --- | ---: | ---: | ---: | ---: |
| network | 72.7% | 35,405 | 83.6% | 74,339 |
| layer, 2^21 | 69.4% | 27,992 | 82.0% | 55,713 |
| layer, 2^18 | 51.1% | 16,384 | 49.6% | 3,017 |

- **The 100M map is clumpy**, as Q7 found at 4M. The layer at 2^18 is the evenest of the three. Inside containers, about half its members are in leaves over 300, against 82 to 84% for the others.
- **For hunt-lab:** containers of 0.1M to 1.3M members need a third level (Q9) and an interior refinement (T4).

**Cost.**
- **GPU: 2.37 hours.** Search 2.11 (including a 4-minute probe), queries about 5 minutes, truth 7.3 minutes, plus waits on the lease held by T3.
- **CPU: about 16 core-hours.**
  - placement: 12 processes × 39 minutes;
  - eligibility recomputation: 9 minutes, single process, about 40 GB;
  - scoring: 25 cells, 0.5 to 15.5 minutes each on 12 threads;
  - occupancy and the client file.
- **Storage: 33 GB.** Neighbor ids 12 GB, coordinates, offsets and the network map 6.6 GB, components 3.2 GB, client files 1.9 GB.
- **One failed scoring pass.** A tier slice ran past tiers smaller than its 4M read block; it was fixed and rescored. No result depends on it.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/t1/`:
  - `population.json`, `population-d2.u32.npy`, `tiers-d2.u32.npy`, `d2-global.i64.npy`, `dev-inside-d2.npy`;
  - `top15-k{21,18}.i32.npy`, `cos1-k*.f16.npy`, `network.f32.npy`;
  - `layer-k*.f32.npy`, `offset-k*.f16.npy`, `world-k*.npy`, `mass-k*.npy`;
  - `client-k{21,18}/`;
  - `context/`, `per-query/`;
  - `report.json`, `occupancy.json`, `largest-k21.json`, `largest-q1.json`.
- Code: `experiments/ruler_20261109/t1.py` and `t1_pop.py`.

## Second build: T2's N6 network

T2's MiniLM N6 (6M training rows) beat N2 on its own top 0.1%, by +1.3 (0.6, 1.9). Following the plan, the 100M map was re-placed from the saved neighbor ids with N6 and rescored. This is a second build in `g/t1-n6/`, not a replacement.
- **No new search.** The population, tiers, neighbor ids, truth and query shortlists are the first build's.
- **Recomputed:** the centroid positions, the placement (12 processes, 19 and 18 minutes), the query placement and the client positions.
- **GPU:** the network position of all 100M rows took 3 minutes.

| Outside queries, 84.7M | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| network N2 / **N6** | 39.3 / **41.3** | 0.3 / 0.3 | 13.3 / **14.1** | 59.0 / **62.1** | 77.6 / **78.7** |
| d50 2^21, N2 / **N6** | 97.2 / 97.1 | 9.9 / 9.8 | 30.8 / 30.9 | 64.1 / **65.4** | 79.1 / 79.4 |
| d50 2^18, N2 / **N6** | 93.7 / 93.6 | 4.0 / 4.1 | 38.0 / 38.0 | 64.2 / **65.1** | 77.8 / **78.3** |

**N6 build − first build, paired, outside queries, 84.7M:**

| Map | R0.1% | R1% | Local measures |
| --- | --- | --- | --- |
| d50 2^21 | +1.3 (0.8, 1.9) | +0.2 (−0.3, 0.7) | top 0.1%, B15 and B2000 within ±0.6, all intervals across zero |
| d50 2^18 | +0.9 (0.4, 1.3) | +0.5 (0.0, 1.0) | same |
| network alone | +3.0 | +1.1 | top 0.1% +2.0 (1.2, 2.8) |

- **A better network improves the layer's broad recall and leaves its local neighbors where they were.**
  - The layer's local scores come from the centroids and exact placement, which both builds share.
  - Its R0.1% and R1% come from where the centroids sit, which the network decides.
- **The N6 build passes at both counts:** d50 minus network on top 0.1% is +55.8 (2^21) and +52.3 (2^18), and it keeps 100% of the exact gain.
- **The 2^18 − 2^21 decision is unchanged:** −3.5 top 0.1%, −5.7 B15, +7.1 B2000, −1.1 R1%.
- **For G7:** the N6 build is the better 100M map on broad recall at no local cost. Its network was trained on 6M rows outside every role.

**Cost.** About 1.4 core-hours of placement, 1.4 of scoring, 3 GPU-minutes, and 2.6 GB of coordinates and offsets.
