# Gate G6: Part F report

Part F ran on November 12 from 1:53 PM to about 9:10 PM Eastern (about 7.3 hours). Pages: `f1-learning.md` to `f5-learning.md` and `q1-learning.md` to `q9-learning.md` (no Q2). F0's record is `gsv:/data2/latent-basemap-research/ruler-20261109/f/F0.json`.

**F0.**
- /data had 534 GiB free and /data2 710 GiB.
- No Part F input resolves to /archive. Four 500-token MiniLM/ColBERT sets and five old run rounds are archived, and none is an input.
- D2's 2^21 MiniLM centroids were kept, so Q1 did not refit.

## F1: a lookup a client can afford. Pass; the named lookup is d50

net3 at 262K centroids, 4M references (exact placement), L0 instrument. Cells are deterministic, one run each.

| Cell | Queries placed with | Topic retention | R1% | B15 | B2000 | Client file | Fetched per query |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a | pq32 (both sides) | 75.8 | 71.9 | 9.2 | 46.2 | 15.5 MB | 0 |
| b | exact (both sides) | 86.2 | 76.8 | 14.1 | 55.4 | 409 MB | 0 |
| c | pq32 | 74.4 | 73.3 | 9.8 | 48.8 | 15.5 MB | 0 |
| d15 | pq32 picks 15, exact weights | 73.9 | 73.4 | 10.0 | 48.9 | 15.5 MB | 23 KB |
| **d50** | **pq32 top 50, exact float16 rerank** | **86.5** | **76.7** | **14.0** | **55.2** | **15.5 MB** | **77 KB** |
| d100 / d200 | the same, top 100 / 200 | 86.3 / 86.4 | 76.7 / 76.8 | 14.0 / 14.1 | 55.3 / 55.4 | 15.5 MB | 154 / 307 KB |
| e64 / e96 | pq64 / pq96 | 83.1 / 84.3 | 75.6 / 75.9 | 12.1 / 13.0 | 52.9 / 54.0 | 23.9 / 32.2 MB | 0 |
| e8 | 8-bit scalar | 86.3 | 76.8 | 14.1 | 55.3 | 208 MB | 0 |
| a100 | pq32 top 100 + rerank, both sides | 86.3 | 76.6 | 13.9 | 55.1 | 15.5 MB | 154 KB |

- **d50 is within 0.3 of b on every measure.** Paired, topic retention is +0.3 [−0.6, +1.3] and R1% −0.1. It fetches 77 KB per query on top of the pq32 file.
- **The pq32 loss is in which centroids are found,** not in the weights (d15 recovers nothing).
- Only one `UC_W2048_D3` exists (R3 saved width-1024 seeds), so the network-seed repeat did not apply.

## F2: d50 on MONET. Pass

E3's 262K centroids, exact references, R1 at 4M.
- Top 0.1% is 93.4: 101% of the exact arm's gain over the network.
- CLIP retention is 87.2 (+10.7 of +11.0): 97% of the gain. pq32 kept 52% in E3.
- R0.1% is 80.8, 3.9 below the network's 84.7, inside the 5-point allowance.

## F3: training rows per centroid. Stopped at the row count

- Only **6,762,527** OpenAlex rows are in no query, reference, sealed, confirmation or reserve role, under the 8M the plan requires.
- Allowing the universality campaign's clean references as training rows would give 8,130,882, at the cost of that campaign's unseen-reference tier. That is the owner's call.
- F3's table did not run, so it does not choose between 2^21 and 2^23 centroids. Q2 is blocked for the same reason.

## F4: containers on the ruler

Page written for hunt-lab: `f4-learning.md`. At 4M on OpenAlex and MONET:

- **Leiden over 8,192 centroids is the best container method a client can use at 150 to 512 containers.**
  - At 150 it keeps 71.6% (OpenAlex) and 87.8% (MONET) of each query's true 15 nearest in its container, against 63.6 and 81.9 for e-means.
  - That is 60% and 72% of point-level Leiden's best-case lead.
  - Placed the way a client would (nearest container mean), point-level Leiden trails e-means.
- **Second home:** listing every point in its second-nearest container adds 6 to 16 points.
- **Interiors:** members' net3 positions match a fresh per-container UMAP for the queries that fall in each container. The network alone is 10 points worse.
- **Scale:**
  - 18.27M OpenAlex rows give a median 121K members per 150-level container, so a third level is needed above about 2M items.
  - MONET at full population was covered by Q4 rather than here: its 69.7M clean references were read once, in the full-population check.

## F5: MiniLM. Pass

Instrument (benchmark minilm-mix roles, re-checked clean), a `UC_W2048_D3`-type network on 2M rows (2.8 GPU-hours), and 262K e-means centroids. At 4M references:

| Map | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Network | 35.7 | 1.4 | 41.7 | 51.0 | 74.1 |
| Layer, exact | 77.7 (+42.1 [+41.2, +43.0]) | 10.2 | 44.4 | 51.3 | 70.8 |
| Layer, pq32 both sides | 69.3 | 7.9 | 38.3 | 45.4 | 67.6 |
| Layer, d50 | 77.7 (+42.0) | 10.1 | 44.3 | 51.2 | 70.9 |

- d50 keeps 100% of the exact gain.
- pq32 costs less on 384-d MiniLM than on the 768-d spaces: it keeps 80% of the gain, against 68% on MONET.
- On MiniLM the network alone is weak, and the layer holds mid-range structure (B2000 and R0.1% do not fall).

## The queue (F6)

| Item | Result |
| --- | --- |
| Q1 | 2^21 MiniLM centroid file with assignments and masses for 99,996,872 rows (37 GPU-minutes): median 44 rows per centroid, 98% between 7 and 123, Gini 0.30, 369 empty, one outlier of 99,405. 2^23 was not fitted (F3 did not run). |
| Q2 | **Blocked:** needs F3's 8M training rows. |
| Q3 | At 18.27M OpenAlex and 19M MONET, the 4M ranking of e-means and the tree holds; nearest-15 shares rise 1 to 5 points and top-0.1% shares are unchanged. |
| **Q4** | **MONET at 69.7M (266 references per centroid):** the d50 layer gains +21.2 top 0.1% (98.1 against 76.8) and +13.3 CLIP retention over the network, more than at 4M (+16.8, +10.7). B2000 rises 8.3; R0.1% −3.8. E3's prediction of a decline was wrong in direction. |
| Q5 | MiniLM at 8M: the 262K layer keeps gaining (top 0.1% 82.4 against 77.7 at 4M; the network stays at 36). 1M centroids fitted on 2M rows are 7 to 10 points worse. d50 equals exact throughout. 16M is not available in the roles. |
| Q6 | 200 seeded epochs from net3 positions beat a fresh UMAP for members (OpenAlex 21.3 against 19.8, MONET 25.3 against 22.8). They are as even and keep half the global orientation. Refining only the container's centroids gives the best interior for new points. |
| Q7 | Members' net3 positions tie a fresh UMAP for queries but trail by 1.2 to 2.9 points for members. They are very clumpy: 76 to 82% of members in leaves over 300, against 8 to 16%. |
| Q8 | Seed ARI at 150 is 0.56 to 0.65 for e-means and 0.46 to 0.64 for Leiden over centroids. EVoC cores over 8,192 centroids are stable (0.83 to 0.90) but 35 to 48% of mass is noise. |
| Q9 | Centroid leaves keep a median of 60 to 77 members with almost none over 300, from 4M to 19M. The uniform grid on net3 positions scores higher only because three quarters of members sit in a few huge leaves. |

**The GPU queue emptied at 8:44 PM Eastern on November 12** (01:44 UTC). Only CPU work remained after that. Nothing new has been added.

## Decision at G6: write the 100M MiniLM build plan?

**Recommendation: yes.** Every part of the design has now been tested:
- the client lookup (F1, F2, F5);
- the space (F5, Q5);
- far more references per centroid than the build will have (Q4: 266 per centroid, still improving).

The design:
1. **Network:** `UC_W2048_D3`-type on MiniLM. F5's 2M-row fit exists (`model-u650874.pt`). On MiniLM the network alone is weak (top 0.1% 36%), and a frame trained on more rows (Q2's question) is untested.
2. **Centroid file:** global e-means at 2^21 (Q1: fitted on all 100M rows; assignments and masses saved). F3 did not run, so 2^23 has no case. Q4 and Q5 show more references per centroid help, so 2^21 is not short of detail.
3. **References** are placed exactly at build time: their 15 nearest centroids by full vectors, then `micro_source10`.
4. **Queries** use d50: pq32 codes for every centroid in the client file, and a ranged fetch of the 50 shortlisted float16 vectors per query.

**Forecast for that design**, updated from G5 with Part F's measurements:

| Stage | Measured on | 100M MiniLM at 2^21 centroids |
| --- | --- | --- |
| Network fit | F5: 2M rows, width 2048, 2.8 GPU-hours | about 2.8 GPU-hours, or more if trained on more rows (untested) |
| e-means, 3 epochs | D2 | 0.74 GPU-hours (done) |
| Assignment and masses | Q1 | 0.61 GPU-hours (done) |
| Centroid positions | E1, F5 | seconds |
| Exact 15-nearest search for references | Q1's TF32 pass at 2^21; Q4 streamed 69.7M in 79 minutes, read-bound | about 0.7 GPU-hours with TF32, about 2 in float32 |
| Placement | E1: 8M in 270 s on 8 processes; Q4 placed 69.7M in its stream | about 8 core-hours |
| Truth and scoring | Q4: R1 at 69.7M in 4.5 to 6.5 minutes per map | under 1 core-hour per map, plus the truth pass |
| **Total** | | **about 4.5 to 6 GPU-hours, 10 to 13 core-hours** (G5: 9 GPU-hours, 13 core-hours) |
| Client file (pq32 codes + 3 float64 positions + codebook) | | 117 MB (92 MB with float32 positions) |
| Fetched per query (d50, 384-d float16) | | 38 KB |

**Expected quality.** MiniLM at 262K centroids reaches top 0.1% 82.4 against the network's 35.6, with 31 references per centroid at 8M (Q5). The build has 48 per centroid at 2^21. On MONET the layer was still improving at 266 per centroid (Q4). R1% stays 1 to 3 points below the network on every space.

**Owner decisions.**
1. **Whether to write the 100M build plan with this design.**
2. **F3's rows:** allow the universality clean references as training rows (8.13M), which would unblock F3 and Q2, or leave both closed.
3. **Network training rows for MiniLM:** F5's 2M fit is weak alone. Q2's question, whether a frame trained on more rows helps, is open.
4. **For hunt-lab:** containers from Leiden over centroids, interiors refined for 200 epochs (or centroid-refined where new items land), centroid leaves as the third level, and EVoC cores over centroids for names. These are measurements, not prototype choices.

## Resources used in Part F

| Resource | Used | Ceiling |
| --- | --- | --- |
| GPU | about 6.6 GPU-stage hours of lease (about 5.7 busy). F5's fit 2.8; F4 1.1; Q4 1.3 (0.4 busy, the rest read-bound); Q1 0.6; Q6 to Q9 0.4; Q3 0.2; Q5 0.1; F1 under 0.1. | 16 |
| CPU | about 40 core-hours. Q4 11, Q3's MONET read 5, F5 4, F4 3, Q5 3, F1 2, Q6 2, others 1 each. | 150 |
| New storage | 67 GB: 60 GB of outputs (Q3's 19M MONET copy 28 GB, F5 and Q5 vectors 21 GB) and the 6.8 GB cuGraph env | 100 GiB |

**Incidents.** All caught on the first cell or chunk, fixed and rerun; no result depends on a failed run.
- **Five GPU out-of-memory starts from score blocks too large for the 32 GB card:**
  - 65,536 × 262K leaves in Q3;
  - 2,048 × 2M in F5's graph;
  - a 4,096 × 210K member graph in Q6;
  - a giant split in F4's Leiden;
  - Q3's per-chunk leaf assignment.
  All are now capped at about 4 GB.
- **Three GPU collisions in F4:**
  - stages took GPU memory before the lease (now leased first);
  - one evaluation had no lease;
  - a lease was released before the holder's memory was freed (the lease now waits for free memory).
- **Hunt-lab's dwarf rule misbehaved on OpenAlex's Leiden output**, which has many tiny communities (median 39). The balancing now dissolves dwarfs against the mean before splitting giants. MONET's first run under the old rule is kept as `v1-median-rule-*`.
- **Two functions were appended after a module's `__main__` block** (Q4's CLIP, F4's interiors) and failed with `KeyError`; the blocks were moved to the end.
- **A wait loop matched its own command line** and never ended (Q8's EVoC rerun); restarted without it.
- **Nothing was moved, deleted or archived.** The E4 viewer units on staging port 5302 were left running and untouched. No push.
