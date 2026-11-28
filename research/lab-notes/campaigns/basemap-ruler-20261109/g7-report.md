# Gate G7: Part G report

**Run:** November 13, 9:12 PM to November 14, 5:22 PM Eastern (November 14, 02:12 to 22:22 UTC).

**Owner decision during the run (November 14).** The sealed `test_queries` role was opened as row ids only (`source_rows`, `identity_components`). This let T1's population exclude the test queries' identity components, as the plan's rule requires. No test vectors, truth or results were read.

Records: `t1-learning.md` to `t5-learning.md`, `q10-learning.md`, `q11-learning.md`, `q13-learning.md`, `q14-learning.md`. Q12 was skipped (below).

## T1: the 100M MiniLM map — pass at both counts

- **Population.** 84,674,573 rows: D2's 100M less the allocation's own eligibility rule. The rule was recomputed and matches the receipt exactly (343,306,976 eligible rows). The 15.2M rows removed are mostly the protected closure, which also holds all but 8 rows of Q1's 99,405-row centroid, a line of dashes.
- **Query groups.** 2,890 dev queries are outside D2's rows; this is the clean group. 1,206 are inside, and scored within 2 points of the outside group (slightly lower).
- **Pass.**

| Outside queries, 84.7M | 2^21 | 2^18 |
| --- | --- | --- |
| d50 − network, top 0.1% | +57.9 (56.7, 58.9) | +54.4 (53.3, 55.5) |
| d50 share of the exact layer's gain | 100.1% (99.9, 100.3) | 100.2% (99.9, 100.6) |
| d50 − network, R1% | **+1.5 (0.7, 2.4)** | +0.2 (−0.7, 1.0) |
| client file (+ fetch per query) | 92.7 MB (+ 38.4 KB) | 11.9 MB (+ 38.4 KB) |

- **2^18 against 2^21.** Paired d50 differences, 2^18 − 2^21, outside queries:

| References | Top 0.1% | B15 | B2000 | R1% |
| --- | --- | --- | --- | --- |
| 4M | +35.4 | +7.0 | +3.3 | +0.6 |
| 8M | +34.4 | +2.6 | +4.2 | +0.8 |
| 32M | +3.6 | −6.3 | +6.7 | −0.2 |
| 84.7M | −3.5 (−3.8, −3.1) | −5.9 (−6.3, −5.4) | +7.2 (6.2, 8.2) | −1.3 (−2.1, −0.6) |

  The better count turns between 32M and 84.7M references. At the full population, 2^21 wins on local precision and R1%; 2^18 wins on B2000 and is 8 times smaller.
- **Second build with T2's N6 network.** Paired against the first build, outside queries, 84.7M:
  - d50 2^21: R0.1% +1.3 (0.8, 1.9).
  - d50 2^18: R0.1% +0.9, R1% +0.5 (0.0, 1.0).
  - Local measures unchanged (all within ±0.6, intervals across zero).
  - Network alone: +2.0 top 0.1%, +1.1 R1%.
  - It passes the same way.
- **Occupancy.** Clumpy, as at 4M. 51 to 73% of rows are in leaves over 300 on the full map; 50 to 84% inside containers of 0.1M to 1.3M.

## T2: the 6M study — the three answers

- **Centroid count against training rows.**
  - More training rows help at a fixed count: 262K centroids on 6M rows gain 2 to 4 points of top 0.1%, 2 to 3.4 of B15 and 0.6 to 0.8 of R1% over 2M rows, on both spaces, intervals above zero.
  - They do not close the 1M-centroid gap. 1M centroids trail 262K by 13 to 16 points of top 0.1% at 4M references and 8 to 9 at 8M, even on 6M rows.
  - E1's and Q5's 1M loss was mostly too few references per centroid (1.9 to 7.6 here), not training rows. That is the same effect that turns T1's order at full population.
  - One cell was not fitted: 2M centroids on OpenAlex's 6M rows. The e-means state needs about 30 GB of the 32 GB GPU; three attempts ran out of memory.
- **More rows make a better frame.** N6 − N2, paired, at 4M references:

| | OpenAlex | MiniLM |
| --- | --- | --- |
| network top 0.1% | +2.3 (1.6, 3.0) | +1.3 (0.6, 1.9) |
| network R1% | +0.6 (0.2, 1.1) | +1.2 (0.7, 1.7) |
| layer (d50) R1% | +0.5 (−0.1, 1.1), at the line | +1.0 (0.3, 1.6) |
| layer (d50) B2000 | +1.7 (1.0, 2.4) | +1.5 (0.8, 2.2) |

  N6-long was not run: its condition was N6 failing to beat N2.
- **MiniLM's weak network is the space, not the rows.** With one recipe at one size, OpenAlex's network reaches 44.8 / 47.1 top 0.1% (2M / 6M rows) and MiniLM's reaches 35.7 / 37.0. Rows add 1 to 2 points to each and the gap stays.

## T3: no setting named

No single placement change brings R1% within 1 point of the network on all three spaces at 4M without costing top 0.1%.
- More centroids per point (30, 50) and any radius from 0.3 to 0.8 leave R1% unchanged.
- Centers from the nearest 3 or 5 centroids, and blends toward the network position, cost 12 to 38 points of top 0.1% for at most +0.8 R1%.

The R1% gap closes with population instead (T1).

## T4: the page for hunt-lab

**Members refined for 200 epochs from the global positions, with new items placed by micro_source10 against their 15 nearest members.** It meets all three lines on both datasets at 4M:

| 4M containers | Members (fresh UMAP) | In leaves over 300 | New items B15 (centroid arm) | New items top 0.1% (centroid arm) |
| --- | --- | --- | --- | --- |
| OpenAlex | 21.3 (19.8) | 6.7% | 20.9 (19.3) | 27.0 (27.9) |
| MONET | 25.3 (22.8) | 12.3% | 24.6 (22.7) | 35.7 (34.5) |

- **What it gives up:** a server holding each container's member vectors.
- **In the 100K to 370K containers** it misses one line on each dataset:
  - OpenAlex top 0.1% is 33.8 against 37.8;
  - MONET has 30% of members in leaves over 300.
- **Client-only arms** stay clumpy (31 to 61% in leaves over 300).
- **Leaves.** On this even interior a uniform grid becomes a real leaf set: median 28 to 45 members. It beats centroid leaves by 6 to 12 points (same leaf) and 8 to 17 (same or adjacent).

## T5: outside data through the client file

The client path reads only the client file plus 50 range reads of 768 bytes per point: 0.3 s per 1,000 points at 2^18 and 1.4 s at 2^21.

| Set | Share of true 15 population neighbors on the map, 2^21 |
| --- | --- |
| government, web, code, science | 9.0 to 9.8% |
| culture | 5.7% |
| Danish | 6.6% |
| Cebuano | 4.5% |
| Latin | 3.9% |
| *(in-corpus queries)* | *9.9%* |

- English outside data places as well as in-corpus data; older English prose places at 60% of that; other languages place poorly.
- d50 equals the exact lookup on every set.
- No set duplicates a population row.

## T6 queue

- **Q10: Leiden over centroids holds at 18 to 85M.** It keeps 1.3 to 4.9 more points of the true 15 than k-means over the same centroids at 150 and 512 containers, on all three spaces. It is level or ahead on top 0.1%, except MONET at 2,048.
  - OpenAlex at about 150 containers: 75.4 / 40.2 (F4 at 4M: 71.6).
  - MONET: 88.5 / 69.
  - MiniLM: 72.8 / 36.2.
- **Q11:** three MiniLM N2 seeds differ by at most 0.15 to 0.6 points on every measure, alone and under the layer.
  - T2's N6 gains are 2 to 20 times that spread. Against the three-seed mean, the network gains +1.3 top 0.1% and +1.0 R1%; the layer (d50) gains +3.0 top 0.1% and +2.3 B15.
- **Q12: skipped.** MONET has 19.0M free stream rows, so the condition held. But two width-2048 fits (about 6 GPU-hours) on top of Q11 would pass the 24-hour ceiling.
- **Q13:** at 2^18, an 8-bit (104 MB) or float16 (204 MB) centroid file with no fetch scores the same as d50 to 0.2 points. The choice is delivery, not accuracy.
- **Q14:** EVoC cores over the 2^18 centroids stay stable at corpus size (core ARI 0.82 to 0.89). But 62 to 66% of mass is noise, against 35 to 48% at 4M, so cores could name only a third of the map.

## Resources

| | Used | Ceiling |
| --- | --- | --- |
| GPU-stage hours | 19.3 measured, about 20 with stages not timed separately | 24 |
| CPU-core hours | about 85 | 150 |
| New storage | 97 GB | 150 GiB |
| Free, /data and /data2 | 523 and 794 GB | ≥ 60 GiB each |

GPU-hour breakdown:
- five network fits (14.2, including Q11);
- T1's 100M search (2.2);
- T2's searches and graphs (2.1);
- smaller stages (about 1).

Incidents: none affected a result.
- Four GPU out-of-memory failures, all in T2's e-means fits on OpenAlex's 6M rows. One cell skipped; the streaming path is kept.
- One slicing bug in T1's scoring, rescored.
- One frame bug in T4's `b` arms. Fixed, and the misaligned files kept apart.
- One small-set failure in T5's scoring (Cebuano), rescored.

## Decisions at G7

1. **Which build is the 100M MiniLM map.**
   - Recommended: **the N6 build at 2^21 with d50.** It is level with the first build on local precision and better on broad recall (+1.3 R0.1%), and it is the only one that beats the network on R1% at full size.
   - Its network was trained on 6M rows outside every role.
   - T3 named no setting, so placement is the G6 design unchanged.
   - Take 2^18 instead only if the client file must be under 12 MB. It costs 3.5 top 0.1%, 5.9 B15 and 1.3 R1%, and gains 7.2 B2000.
2. **Whether to confirm once on sealed queries.**
   - A frozen manifest of both builds is prepared at `gsv:/data2/latent-basemap-research/ruler-20261109/g/g7-confirmation-manifest.json`. It holds SHA-256 of the population, tiers, neighbor ids, layer and network coordinates, client files, models and centroid files, plus the read-once procedure and the pass line.
   - Of the 4,096 sealed test queries, **2,900 are outside D2's 100M rows**. They never touched the centroid fits or the networks, and none of their components is in the population.
   - The confirmation command needs a short script, written and reviewed only after you approve opening the test vectors.
3. **Whether to publish the client file and a placement package.** Nothing was published in Part G.
   - Package size: the 2^21 client file is 92.7 MB, plus a 1.61 GB range-readable float16 vector file.
   - The client path (`t5.py` `Client`) is about 40 lines that read only those files.
