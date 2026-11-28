# P2: e-means as a further level inside the index's partitions

**Why.** P1 showed that an index's partitions give the far range but no near range. P2 adds a finer level inside each partition, fitted while the partition is read, so that a map costs a pass or two over the table run partition by partition, and asks which arm gets within 2 points of our build (Ref) at 15, 100, 400 and 2,000 neighbors on both spaces.

**Run.** 2026-11-20 12:52 AM to 2:30 PM Eastern (one failure and three out-of-memory kills along the way, all in the process log). Code: `gsv:~/code/latent-basemap/experiments/lance_maps_20261119/inpart.py` (`run` = N1, N1x, N2; `run3` = N3; `g1`). Outputs: `gsv:/data2/latent-basemap-research/lance-maps-20261119/p2/<space>/<index>.<top>[.f40].s0/` (fine and mid centroids, their positions, layers, the rows' 15 nearest fine centroids) and `maps/<space>/...`.

## How it runs

Pass 1 reads the table partition by partition, using the index's own row lists (one Lance `take` per 64 partitions), in 6 to 12 worker processes. Per partition: spherical e-means (faiss `NumpyEmeans`, 3 epochs) with one centroid per 64 rows (N1, N1x), and one per 1,024 (N2's middle level); each fine centroid placed among its 15 nearest partition centroids (micro_source10, radius 0.45, on the UMAP top of the index's centroids from P1); N1's rows placed among the 15 nearest fine centroids of their own partition. Between passes (no vectors): N2's middle centroids among their 15 nearest partition centroids, and N2's fine centroids among their 15 nearest middle centroids of the partition's 8 nearest partitions. Pass 2 reads the partitions again: each row's 15 nearest fine centroids among those of its 8 nearest partitions (always including its own), placed with N1x's and with N2's fine positions. N3 (added): three levels inside each partition at one per 1,280 / 160 / 40 rows, our chain's ratios. G1: our global fine level (L2's e-means 2^20 on Wikipedia, M1's 2^18 on MONET) placed in one step under the index's centroids, rows by their saved exact 15 nearest.

Two index settings: the default index s1 (Wikipedia 4,096 partitions of about 10,000 rows; MONET 2,360 of about 8,000, approximate assignment), and the 32,768-partition index built on our e-means 2^15 centroids (`e32k`; about 1,280 and 590 rows per partition). One seed per arm (each run took 1 to 4 hours; the P1 seed spread of the default index's I0 map was at most 0.3 points on Wikipedia and 1.6 on MONET).

## Scores (4,096 development queries)

**Wikipedia**

| Index | Arm | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| | **Ref** (L2 recipe) | 95.9 | 85.6 | 66.6 | 43.4 | 22.7 | 13.3 | 18.9 | 13.4 |
| default | N1 | 85.5 | 74.0 | 52.0 | 42.9 | 36.8 | 17.7 | 26.3 | 6.3 |
| | N1x | 92.0 | 77.5 | 51.0 | 40.5 | 34.0 | 16.9 | 25.8 | 8.6 |
| | N2 | 92.0 | 80.9 | 63.0 | 46.2 | 33.4 | 16.6 | 25.6 | 8.5 |
| | N3 | 92.9 | 80.7 | 62.4 | 45.5 | 32.8 | 16.4 | 25.3 | 10.9 |
| | G1 | 95.7 | 67.1 | 44.1 | 35.0 | 28.4 | 15.1 | 23.8 | 13.5 |
| e-means 32,768 | N1 | 86.6 | 81.2 | 72.2 | 53.5 | 27.2 | 15.7 | 21.4 | 6.6 |
| | **N1x** | 91.8 | 84.6 | 72.4 | 53.4 | 27.2 | 15.7 | 21.4 | 8.9 |
| | N2 | 91.9 | 84.5 | 72.3 | 53.3 | 27.1 | 15.7 | 21.4 | 8.8 |
| | N1x, one fine centroid per 40 rows | 92.8 | 81.4 | 71.5 | 53.3 | 27.1 | 15.7 | 21.4 | 10.9 |

**MONET**

| Index | Arm | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| | **Ref** (M1 chain) | 98.7 | 94.8 | 88.1 | 68.8 | 50.5 | 39.7 | 36.7 | 13.1 |
| default | N1 | 96.1 | 87.3 | 74.4 | 66.9 | 52.7 | 37.4 | 37.8 | 11.9 |
| | N1x | 98.4 | 88.6 | 74.8 | 67.0 | 52.9 | 37.8 | 37.8 | 12.5 |
| | N2 | 98.4 | 92.0 | 84.8 | 70.8 | 51.5 | 37.0 | 37.4 | 11.9 |
| | N3 | 98.5 | 92.8 | 83.8 | 70.2 | 50.7 | 36.5 | 37.2 | 14.1 |
| | G1 | 98.7 | 89.4 | 74.0 | 65.4 | 51.3 | 36.7 | 37.2 | 12.7 |
| default, exact assignment | N2 | 98.4 | 92.5 | 85.9 | 72.9 | 53.9 | 38.1 | 38.3 | 12.4 |
| e-means 32,768 | N1 | 92.1 | 89.4 | 84.9 | 63.8 | 45.7 | 35.7 | 34.0 | 10.5 |
| | **N1x** | 98.5 | 96.1 | 91.1 | 68.9 | 49.4 | 38.6 | 35.0 | 12.8 |
| | N2 | 98.4 | 95.4 | 89.8 | 68.0 | 48.5 | 37.8 | 34.6 | 12.6 |

Paired differences against Ref (mean ± 95% half-width), for the arms nearest the line:

| Space | Arm | 15 | 100 | 400 | 2,000 |
| --- | --- | --- | --- | --- | --- |
| Wikipedia | default N2 | −3.9 ± 0.4 | −4.7 ± 0.6 | −3.7 ± 0.7 | +2.8 ± 0.6 |
| | default N3 | −3.0 ± 0.3 | −4.9 ± 0.6 | −4.2 ± 0.7 | +2.1 ± 0.6 |
| | e-means 32,768 N1x | −4.0 ± 0.4 | −1.0 ± 0.5 | +5.8 ± 0.6 | +10.0 ± 0.5 |
| MONET | default N2 | −0.4 ± 0.2 | −2.8 ± 0.4 | −3.3 ± 0.6 | +2.0 ± 0.7 |
| | exact-assignment N2 | −0.4 ± 0.2 | −2.3 ± 0.4 | −2.1 ± 0.5 | +4.1 ± 0.7 |
| | **e-means 32,768 N1x** | −0.3 ± 0.2 | **+1.3 ± 0.3** | **+3.0 ± 0.4** | +0.1 ± 0.6 |

## Against the pass line

- **On the default index no arm passes.** The best (N2, N3) are 3 to 5 points short on Wikipedia at 15 to 400; on MONET N2 is short at 100 and 400 (−2.8, −3.3) and only "at the line" with exact assignment (−2.3, −2.1). More levels inside a 10,000-row partition (N3 against N2) buy under 1 point. The missing piece is the partition size, not the depth inside it: one partition per 10,000 rows is too coarse a top for the middle range.
- **On the e-means 32,768-partition index, one level inside (N1x) passes on MONET** (the only arm that passes on any space): within 0.3 at 15, ahead by 1.3 and 3.0 at 100 and 400, level at 2,000. On Wikipedia it is within 2 from 100 to 2,000 (−1.0, +5.8, +10.0) and fails only at 15 (−4.0). The fine level there is one centroid per 64 rows against Ref's 40; the fine-40 run below tests that.
- **G1** (our fine level in one step under the index) keeps 15 (−0.2, 0.0) but collapses at 100 to 2,000: a jump from one centroid per 10,000 rows to one per 40 to 74 is too big for one placement step. This is J1's finding that the chain's middle levels matter.
- **The seams (N1 against N1x)** cost 1.7 to 6.5 points at 15: a row's nearest fine centroids are often in a neighboring partition (18% of rows on a 2M test). Restricting to the row's own partition is the one-pass shortcut and it is visible.
- **Far range.** Every in-index map beats Ref at 10,000 neighbors on Wikipedia (+4.4 to +14.1); the 4,096-point UMAP top keeps more of the broad layout than Ref's UMAP of 32,768 centroids.

## What is missing on Wikipedia at 15

- **A denser fine level is a trade, not a fix.** One fine centroid per 40 rows (Ref's density) inside the e-means partitions gains 1.0 at 15 (91.8 to 92.8) and B15 2.0, and loses 3.2 at 100 (84.6 to 81.4); still −3.0 ± 0.3 at 15. Run: pass 1 1,724 s, pass 2 1,857 s (13.4 core-h) at 12 workers.
- **The 8-partition candidate set misses some of the true nearest fine centroids.** On 10,000 sampled rows, a row's nearest fine centroid among its 8 nearest partitions is its globally nearest one for 96.9% (Wikipedia, e-means 32,768), 95.8% (Wikipedia default) and 96.3% (MONET e-means 32,768); the 15 overlap at 89.2%, 86.3% and 87.4%.
- G1, which has our global fine level and each row's exact global 15, holds 95.7 at 15. So the remaining 3 to 4 points at 15 on Wikipedia sit in the fine level itself (fitted inside 1,280-row partitions with 20 to 32 centroids each, against one global fit) and in the candidate restriction; MONET's 768-d image space does not show the gap.

## LAION (third space, no reference build)

The named arm (N1x on our e-means 32,768 partitions; e-means fitted on LAION for this, 1,444 GPU-s under load) on 30,369,256 LAION rows, scored against our exact truth on the first 4,096 public queries (outside the table):

| Arm | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default index, I1 (P1) | 56.8 | 55.1 | 53.1 | 48.9 | 37.9 | 21.1 | 26.3 | 2.7 |
| e-means 32,768, I1 (P1) | 82.1 | 80.8 | 78.3 | 54.3 | 31.4 | 21.0 | 23.7 | 5.8 |
| e-means 32,768, N1 | 89.2 | 84.2 | 76.7 | 53.2 | 30.9 | 20.7 | 23.5 | 11.5 |
| **e-means 32,768, N1x** | 92.2 | 86.0 | 76.6 | 53.4 | 31.0 | 20.7 | 23.5 | 12.6 |
| e-means 32,768, N2 | 92.2 | 85.9 | 75.9 | 53.2 | 30.9 | 20.6 | 23.5 | 12.7 |

The same shape as Wikipedia: above 90 at 15, and the partition level carries 100 to 2,000. Pass 1 814 s, pass 2 1,688 s (10.7 core-h) at 12 workers.

## Cost

| Run | Pass 1 | Between | Pass 2 | Core-h | Workers | Bytes written |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wikipedia default N1/N1x/N2 | 562 s | 16 s | 3,287 s | 12.9 | 12 | 5.1 GB |
| Wikipedia default N3 | 911 s | 156 s | 11,574 s | 21.0 | 6 | 2.6 GB |
| Wikipedia e-means 32,768 N1/N1x/N2 | 1,135 s | | 3,228 s | 11.4 (unit total) | 12 | 5.1 GB |
| MONET default N1/N1x/N2 | 519 s | 16 s | 2,256 s | 9.2 | 12 | 2.9 GB |
| MONET exact-assignment | 444 s | 15 s | 1,567 s | 6.7 | 12 | 2.9 GB |
| MONET default N3 | 905 s | | 11,299 s | 17.0 | 6 | |
| MONET e-means 32,768 | 1,375 s | | 2,028 s | 10.9 | 12 | 2.9 GB |
| G1 (placement only) | | | 512 s / 360 s | 1.4 / 1.1 | 12 | 0.5 / 0.23 GB |

Two passes over the vectors for N1x / N2 / N3 (N1 alone: one). G1 reuses our global build, which itself cost 9 passes of e-means plus a top-15 pass (L2: 1,353 GPU-s of e-means and 1,438 GPU-s of search on Wikipedia). Timings were taken under load (16 to 50) and pass 1 ran with faiss's thread pool oversubscribed in each worker until the OOM fix; the G12 report repeats the key timings on a quiet machine.
