# J1: centroids placed against centroids

**Why.** I3 found three ranges in every map.
- **Inside one centroid's rows,** the layer decides.
- **Out to a few centroids' rows,** the centroid size decides.
- **Past that,** the map is the network's, and the network is flat across k.

The cause is that every centroid takes its position from the network, so neighboring centroids are arranged only as well as the network arranges them. J1 positions only the coarsest level by the network. Each finer centroid is placed against its 15 nearest centroids of the next coarser level by micro_source10, the rule that places a point. Points are then placed against the finest level as before. The client file and the client code do not change; only the finest level's positions differ.

**Setup.**
- **Levels:**
  - MiniLM 84.7M: 2^12 and 2^15 e-means fitted on the population (3 epochs, spherical, streamed), and D2's 2^18 and 2^21.
  - MONET 69.7M: 2^12 and 2^15 fitted, and H2's 2^18 and 2^20.
  - 4M: T3's three cells (OpenAlex with labels, MONET, MiniLM), finest level T3's 262K, with 2^15 and 2^12 fitted on each cell's 4M references.
- **Graphs:** exact float32 16-NN among each level's centroids, and each level's 30 nearest centroids of every coarser level (GPU, seconds).
- **Chain step:** center = the nearest parent's position; radius = 0.45 × that parent's nearest-neighbor gap; offset = micro_source10 against the 15 nearest parents (T3's generalized chart for K ≠ 15).
- **Points:** re-placed from T1's, H2's and T3's saved exact top-15 ids. Flat maps read the saved layers in place.
- **Queries:** outside queries only on MiniLM (2,890 of 4,096). Lookups are d50 on MiniLM and at 4M, and pq64-d50 on MONET (I1's codes; it agrees with I1's saved lookup on 99.8% of ids).
- **Measures:**
  - the wider score at k = 15, 100, 400, 2,000 and 10,000: the share of a query's k nearest map rows in its true top 0.1% (and 1%);
  - the ruler's table (T1, H2, T3);
  - I3's separation at 15 and 400 neighbors in Q10's containers;
  - the share of a query's 15 nearest map rows in its own Q9 centroid leaf;
  - the per-level error: each level's centroids scored as points against their own true neighbors.
- **Pass:** at full size on both spaces a chain must be
  - within 1.5 points of the flat fine file at 15 neighbors and on B15;
  - within 5 points of the flat coarse file (2^18) at 100 and 400;
  - not below either flat file at 2,000.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/j.py` (levels, graphs) and `j1.py` (chains, scores, report). Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/j/<space>/maps/<map>/` and `j/j1-report.json`.

## Full size

Wider score, top 0.1% (top 1% at 10,000 in brackets):

| Space | Map | 15 | 100 | 400 | 2,000 | 10,000 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| MiniLM 84.7M | network (N6) | 41.3 | 41.0 | 40.5 | 39.2 | 35.9 (68.2) |
| | flat 21 | 97.1 | 68.2 | 45.7 | 37.8 | 32.4 (63.4) |
| | flat 18 | 93.6 | 92.6 | 80.9 | 45.6 | 33.9 (64.2) |
| | c21-18 | 97.5 | 89.0 | 73.2 | 42.2 | 30.9 (60.6) |
| | **c21-18-15** | **97.5** | **88.9** | **76.6** | **57.6** | 33.6 (62.4) |
| | c21-18-15-12 | 97.3 | 88.8 | 76.5 | 57.5 | 36.9 (67.9) |
| | **c99-18-15** (nested) | 97.2 | **92.1** | **83.7** | **62.7** | 35.9 (65.2) |
| MONET 69.7M | network | 77.3 | 77.4 | 77.1 | 76.0 | 71.2 (93.0) |
| | flat 20 | 99.4 | 90.6 | 79.3 | 74.5 | 68.5 (92.3) |
| | flat 18 | 99.0 | 98.4 | 88.0 | 75.6 | 68.0 (92.4) |
| | c20-18 | 99.4 | 97.0 | 87.0 | 73.9 | 66.1 (91.3) |
| | **c20-18-15** | **99.4** | **97.2** | **91.4** | **81.7** | 64.7 (90.7) |
| | c20-18-15-12 | 99.4 | 97.1 | 91.2 | 81.9 | 67.0 (92.5) |

The ruler's table:

| Space | Map | Top 0.1% | Top 1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM | network | 39.8 | 69.7 | 0.3 | 13.2 | 61.0 | 78.2 |
| | flat 21 | 97.0 | 99.4 | 10.3 | 31.5 | 64.7 | 78.9 |
| | flat 18 | 93.6 | 99.5 | 4.2 | 38.5 | 64.4 | 78.0 |
| | c21-18 | 97.5 | 99.8 | 10.2 | 40.4 | 64.3 | 77.3 |
| | **c21-18-15** | 97.5 | 99.8 | 10.0 | 45.2 | 64.0 | 75.4 |
| | c21-18-15-12 | 97.3 | 99.8 | 9.8 | 44.9 | 63.6 | 73.6 |
| | c99-18-15 | 97.0 | 99.8 | 9.9 | 45.4 | 64.8 | 76.5 |
| MONET | network | 77.3 | 94.5 | 1.3 | 40.9 | 87.5 | 92.1 |
| | flat 20 | 99.4 | 100.0 | 12.6 | 50.7 | 86.1 | 92.0 |
| | flat 18 | 99.0 | 100.0 | 7.5 | 54.3 | 86.0 | 91.9 |
| | c20-18 | 99.4 | 100.0 | 12.0 | 53.6 | 84.5 | 91.2 |
| | **c20-18-15** | 99.4 | 100.0 | 11.3 | 57.5 | 82.7 | 90.4 |
| | c20-18-15-12 | 99.4 | 100.0 | 10.9 | 57.4 | 80.6 | 89.4 |

Against the pass lines (paired means; 95% intervals in `j1-report.json`):

| Chain | 15 vs fine | B15 vs fine | 100 vs 2^18 | 400 vs 2^18 | 2,000 vs fine / vs 2^18 | Pass |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| MiniLM c21-18 | +0.4 | −0.1 | −3.6 | **−7.7** | +4.4 / **−3.4** | no |
| MiniLM c21-18-15 | +0.3 | −0.3 | −3.7 | −4.3 | +19.8 / +12.1 | **yes** |
| MiniLM c21-18-15-12 | +0.2 | −0.6 | −3.8 | −4.4 | +19.7 / +12.0 | yes |
| MONET c20-18 | 0.0 | −0.7 | −1.4 | −1.0 | **−0.6 / −1.7** | no |
| MONET c20-18-15 | 0.0 | −1.3 | −1.2 | +3.4 | +7.2 / +6.1 | **yes** |
| MONET c20-18-15-12 | 0.0 | **−1.7** | −1.3 | +3.2 | +7.4 / +6.3 | no (B15) |

- **The shortest chain that passes on both spaces is fine-18-15:** c21-18-15 on MiniLM and c20-18-15 on MONET. The network places the 32,768 coarsest centroids. Each 2^18 centroid is placed against its 15 nearest of those, and each finest centroid against its 15 nearest 2^18.
- **It keeps the fine file's detail** (at 15: +0.3 and 0.0; B15: −0.3 and −1.3). On MONET, B15 is the line it passes most narrowly.
- **It nearly holds the coarse file's middle range.** At 100 it is −3.7 and −1.2 against flat 18. At 400 it is −4.3 on MiniLM and +3.4 on MONET.
- **It lifts the far end past every flat file and the network.** At 2,000 MiniLM rises from 37.8 (flat 21) to 57.6, and MONET from 74.5 to 81.7. B2000 rises from 31.5 to 45.2 and from 50.7 to 57.5.
- **The 2^18 step alone (c21-18, c20-18) is not enough.** It fixes 100 but not 400 or 2,000. The extra level is what moves the far range.
- **A fourth level (2^12) adds only at 10,000** (+3.3 on MiniLM, +2.3 on MONET). It costs more B15 and R1%, and fails MONET's B15 line.
- **The cost is broad recall.** R1% falls 3.5 points on MiniLM (78.9 to 75.4, under the network's 78.2) and 1.6 on MONET (92.0 to 90.4). R0.1% falls 0.7 and 3.4. Placing centroids against centroids gives up some of the network's global order beyond 2,000 neighbors; on MONET, 10,000 falls from 68.5 to 64.7.

## Rule variants on fine-18-15

| Variant | MiniLM 15 / 100 / 400 / 2,000 / 10,000 | MiniLM B15, R1% | MONET 15 / 100 / 400 / 2,000 / 10,000 | MONET B15, R1% |
| --- | --- | --- | --- | --- |
| named (r 0.45, 15 parents) | 97.5 / 88.9 / 76.6 / 57.6 / 33.6 | 10.0, 75.4 | 99.4 / 97.2 / 91.4 / 81.7 / 64.7 | 11.3, 90.4 |
| parent radius 0.3 | 97.5 / 88.9 / 76.6 / 57.6 / 33.5 | 10.0, 75.4 | 99.4 / 97.2 / 91.4 / 81.6 / 64.6 | 11.2, 90.4 |
| parent radius 0.6 | 97.5 / 88.8 / 76.6 / 57.6 / 33.6 | 10.0, 75.4 | 99.4 / 97.1 / 91.4 / 81.7 / 64.8 | 11.4, 90.4 |
| 30 parents | 97.4 / 88.9 / 76.5 / 57.5 / 33.5 | 10.0, 75.4 | 99.4 / 97.1 / 91.3 / 81.7 / 64.6 | 11.4, 90.4 |
| nested lookup (c99-18-15) | 97.2 / **92.1 / 83.7 / 62.7** / 35.9 | 9.9, **76.5** | not built | |

- **The step's settings do not matter.** Radius 0.3 to 0.6 and 15 or 30 parents agree within 0.2 everywhere. What matters is which level places which.
- **The nested lookup and the chain add up.** c99-18-15 places H3's 4.16M nested children against the chained 2^18 and 2^15. Points and queries are against the children of their 8 nearest parents, using I2's saved ids. It is the best MiniLM map in Part J. It is within 0.5 of flat 18 at 100, and passes it at 400 (+2.8) and 2,000 (+17.1). It keeps flat 21's R0.1% and gives back 1 point of R1% against c21-18-15.
  - Its client is I2's: an 11.9 MB parent file plus about 137 KB per query, against the 93 MB flat 2^21 file.
  - MONET has no nested children, so it is untested there.

## Separation and leaves (full size)

Share of a query's map neighbors in its own Q10 container (true share in the last column):

| Space | Container | Measure | network | flat fine | flat 18 | fine-18 | fine-18-15 | true |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM | ~2,048 | map 15 | 35.8 | 59.7 | 62.2 | 59.9 | 59.8 | 62.6 |
| | | map 400 | 35.8 | 39.4 | 56.1 | 49.1 | 50.5 | 53.6 |
| | ~150 | map 400 | 59.1 | 59.2 | 69.1 | 63.3 | 63.8 | 67.1 |
| MONET | ~2,048 | map 15 | 63.6 | 76.0 | 75.3 | 75.4 | 75.1 | 78.8 |
| | | map 400 | 63.2 | 63.6 | 68.3 | 65.7 | 66.5 | 74.2 |
| | ~150 | map 400 | 81.9 | 80.3 | 82.7 | 80.9 | 81.0 | 86.4 |

- **At 400 neighbors the chain recovers most of what the fine file loses.** MiniLM's 2,048-container share rises from 39.4 to 50.5 (flat 18 has 56.1; the truth is 53.6). MONET's rises from 63.6 to 66.5.
- **At 15 nothing changes.**
- **Leaves:** the share of a query's 15 nearest map rows in its own Q9 centroid leaf is the same for the flat fine file and the chains (MiniLM 95.3, MONET 86.7). Leaves are position-free, so chains do not change them.

## Where the errors were (per-level error)

Each level's centroids scored as points against their own true neighbors (share of a centroid's k nearest positions in its true top 0.1% of that level). This explains why chains help:

| Space | Level | Positions | k = 15 | 100 | 400 |
| --- | --- | --- | ---: | ---: | ---: |
| MiniLM | 2^21 | network | 49.1 | 46.6 | 41.3 |
| | 2^21 | chain 21-18-15 | **90.2** | **63.8** | 37.3 |
| | 2^18 | network | 50.8 | 40.4 | 23.8 |
| | 2^18 | chain 18-15 | **69.7** | 36.7 | 20.2 |
| MONET | 2^20 | network | 79.9 | 76.2 | 65.1 |
| | 2^20 | chain 20-18-15 | **94.0** | 72.8 | 56.7 |
| | 2^18 | network | 77.4 | 64.5 | 36.1 |
| | 2^18 | chain 18-15 | **83.3** | 59.9 | 32.9 |

- **The network places neighboring centroids poorly at the fine levels.** Half of a 2^21 centroid's 15 nearest positions are among its true neighbors on MiniLM. Against parents it is 90%.
- **The network is better at the large scale of each level** (k = 400 centroids, which is about 16,000 MiniLM rows at 2^21). The chain gives some of that back, which is the R1% and 10,000-neighbor cost.

## 4M development cells

At 4M the finest level (262K) has 15 references per centroid. The coarse file (2^15) is already as good as 262K at 15 neighbors (OpenAlex 85.6 against 85.2, MONET 95.7 against 93.4, MiniLM 79.1 against 77.7). So no chain can pass the full-size rule there: the chains sit 5 to 11 points under flat 15 at 100. The development cells confirm the direction:
- The chains add 1.5 to 2.6 points at 15 and 4 to 13 at 100 over flat 18.
- They lose 1 to 4 points at 2,000.
- On OpenAlex, B15 and the topic vote are unchanged: topic retention is 86.2 for c18-15 against 86.5 for flat 18 and 83.9 for flat 15.

They are a plumbing check, not a test of the design.

## Resources

- **GPU:** about 0.5 hours (level fits 2^12 / 2^15 on five populations, graphs, shortlists, the 4M reference searches, the MONET 4M thresholds).
- **CPU:** about 95 core-hours (14 full-size placements at 20 to 50 minutes on 12 processes, 27 full-size and 33 4M wider scores at 10,000 neighbors, tables, separation, per-level error). The 10,000-neighbor wider score at full size takes about an hour per map.
- **Storage:** 28 GiB, including the variants' and G2's maps: a 1.2 GB layer per MiniLM chain, 0.84 GB per MONET chain, and 10,000-neighbor id caches at 0.16 GB per map.
