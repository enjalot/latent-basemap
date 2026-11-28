# Q25 on the Lance recipe: one network over the fine centroids

**Why.** G12's recipe (`g12-report.md`) positions the 32,768 partition centroids with a UMAP or a small network and fits a fine level inside each partition (N1x). Q25 trains T2's network on the fine centroids themselves and positions them directly. If it holds, a Lance user needs no layout of the partitions, and any new fine centroid (for example after Lance's `optimize` splits a partition) gets a position from one forward pass. Plan: `latent-labs/guides/plan-q25-finest-centroid-network-20261120.md`, part B. The ruler side is `research/campaigns/basemap-ruler-20261109/q25-learning.md`.

**Run.** 2026-11-20 4:30 PM Eastern to 2026-11-22 12:14 PM Eastern, paused for 16 hours on 2026-11-21 (owner decision). Code: `gsv:~/code/latent-basemap/experiments/lance_maps_20261119/q25l.py` (fits through the ruler's `t2`, October env). Inputs read in place: the recipe's own artifacts, `gsv:/data2/latent-basemap-research/lance-maps-20261119/p2/<space>/ivfpq_e32k.umap-s0.s0/` (fine centroids, one per 64 rows inside the e-means partitions, and each row's saved 15 nearest fine centroids). Models and positions: `gsv:/data2/latent-basemap-research/ruler-20261109/q25/lance-<space>/` and `q25/t2/lance-<space>/fits/`. Maps and scores: `gsv:/data2/latent-basemap-research/lance-maps-20261119/maps/<space>/ivfpq_e32k.{q25,q25-u100000,net}.{N1x,I1}/`. **One seed (42).** The fits train on 302,180 (MONET) and 655,775 (Wikipedia) centroids, under the ruler's 2M-row minimum for evaluated fits; the plan specifies these levels.

**Arms.**
- **B1:** full fit (650,874 updates) on the fine centroids; fine centroids positioned by the network alone; rows from their saved fine ids (micro_source10); Wikipedia queries by the N1x rule.
- **B2:** the same with a short fit (100,000 updates).
- **N1x, small-network top:** the comparator the G12 run did not build: P1's net-c100 positions of the partition centroids as the top, fine centroids re-placed among their 15 nearest partitions, same rows.
- **B4:** the partition centroids positioned by the B1 network; rows among their 15 nearest partitions (P1's I1).
- **B3:** the split test (below).

## MONET pool (19,334,153 rows, 302,180 fine centroids)

Wider score, 4,096 queries; first difference against N1x with the UMAP top (the map Q25 would replace), second against M1's chain (G12's reference):

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 | GPU | CPU core-h (placement) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| M1 chain (reference) | 98.7 | 94.8 | 88.1 | 68.8 | 50.5 | 39.7 | 36.7 | 13.1 | | |
| **G12 recipe: N1x, UMAP top** | 98.5 | 96.1 | 91.1 | 68.9 | 49.4 | 38.6 | 35.0 | 12.8 | seconds | 7.1 (pass 2) |
| N1x, small-network top | 98.5 | 96.1 | 91.2 | 72.4 | 55.8 | 44.1 | 37.5 | 12.6 | 33 min | 0.96 |
| &nbsp; − N1x UMAP | +0.1 ± 0.1 | +0.0 ± 0.1 | +0.2 ± 0.2 | +3.4 ± 0.5 | +6.3 ± 0.4 | +5.5 ± 0.3 | +2.6 ± 0.3 | −0.2 ± 0.2 | | |
| **B1: Q25 full fit** | 98.3 | 94.2 | 86.5 | 77.7 | 57.8 | 44.5 | 35.8 | 12.9 | 2.94 h | 1.19 |
| &nbsp; − N1x UMAP | −0.1 ± 0.1 | −2.0 ± 0.3 | **−4.6 ± 0.4** | +8.7 ± 0.6 | +8.4 ± 0.5 | +5.9 ± 0.4 | +0.9 ± 0.3 | +0.1 ± 0.3 | | |
| &nbsp; − M1 chain | −0.4 ± 0.2 | −0.7 ± 0.4 | −1.6 ± 0.5 | +8.9 ± 0.6 | +7.3 ± 0.5 | +4.8 ± 0.4 | −0.9 ± 0.3 | −0.2 ± 0.4 | | |
| **B2: Q25 short fit** | 98.4 | 93.5 | 85.1 | 76.6 | 57.4 | 44.2 | 36.2 | 13.1 | 0.51 h | 1.17 |
| &nbsp; − N1x UMAP | −0.1 ± 0.1 | −2.6 ± 0.3 | −6.0 ± 0.4 | +7.7 ± 0.6 | +8.0 ± 0.5 | +5.6 ± 0.4 | +1.3 ± 0.3 | +0.3 ± 0.3 | | |
| &nbsp; − M1 chain | −0.3 ± 0.2 | −1.3 ± 0.4 | −3.0 ± 0.6 | +7.8 ± 0.7 | +6.9 ± 0.5 | +4.6 ± 0.4 | −0.5 ± 0.3 | +0.0 ± 0.4 | | |
| P1 I1, UMAP top (index only) | 96.2 | 95.5 | 92.6 | 69.5 | 49.8 | 38.9 | 35.1 | 7.2 | | |
| P1 I1, small-network top | 96.1 | 95.5 | 92.8 | 73.0 | 56.4 | 44.5 | 37.6 | 6.9 | | |
| **B4: I1 under the Q25 network's partition layout** | 95.9 | 95.3 | 93.1 | 77.6 | 56.8 | 43.8 | 35.7 | 6.8 | (B1's) | 1.23 |
| &nbsp; − P1 I1 UMAP | −0.3 | −0.2 | +0.5 | +8.1 | +7.0 | +4.9 | +0.6 | −0.4 | | |

Per-level error of the fine level (4,096 sampled fine centroids; share of their k nearest positions in their true top 0.1% of the level):

| Fine-centroid positions | k = 15 | 100 | 400 |
| --- | ---: | ---: | ---: |
| UMAP top + chain step (G12 recipe) | 86.1 | 62.3 | 37.4 |
| small-network top + chain step | 88.9 | 70.0 | 43.0 |
| Q25 short fit | 90.1 | 75.3 | 43.9 |
| **Q25 full fit** | **91.6** | **76.2** | **44.2** |

- **Q25 does not replace N1x on MONET** (−2.0 at 100 and −4.6 at 400, past the 1-point line) **but it would pass G12's own line** against M1's chain (within 2 points at 15, 100, 400 and 2,000: −0.4, −0.7, −1.6, +8.9). It wins the far range: +8.7 at 2,000 and +8.4 at 10,000 over N1x.
- **The small-network top is the better trade on MONET**: equal to N1x up to 400 and +3.4 / +6.3 at 2,000 / 10,000, for a 33-minute fit on 32,768 points instead of a 2.9-hour fit on 302,180.
- **The short fit (100,000 updates, 31 GPU-min) keeps most of the full fit**: 1 to 1.4 points lower at 100 to 2,000.
- **B4: the fine-centroid network also lays out the partitions.** Applied to the 32,768 partition centroids it never saw, it gives an index-only map at least as good as P1's best (the small-network top) from 400 on: 93.1 at 400 and 77.6 at 2,000. So one network serves both the partition layout and the fine level.

## Wikipedia (41,963,755 rows, 655,775 fine centroids)

First difference against N1x with the UMAP top, second against L2's recipe (G12's reference):

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 | GPU | CPU core-h (placement) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| L2 recipe (reference) | 95.9 | 85.6 | 66.6 | 43.4 | 22.7 | 13.3 | 18.9 | 13.4 | | |
| **G12 recipe: N1x, UMAP top** | 91.8 | 84.6 | 72.4 | 53.4 | 27.2 | 15.7 | 21.4 | 8.9 | seconds | about 8 (pass 2) |
| N1x, small-network top | 91.8 | 84.5 | 72.1 | 54.0 | 29.6 | 18.2 | 23.1 | 8.8 | 32 min | 1.3 |
| &nbsp; − N1x UMAP | −0.1 ± 0.2 | −0.1 ± 0.2 | −0.2 ± 0.2 | +0.6 ± 0.2 | +2.5 ± 0.3 | +2.4 ± 0.2 | +1.7 ± 0.2 | −0.2 ± 0.2 | | |
| **B1: Q25 full fit** | 91.8 | 82.9 | 66.8 | 54.2 | 33.6 | 18.4 | 22.3 | 8.9 | 2.75 h | 1.31 |
| &nbsp; − N1x UMAP | −0.1 ± 0.2 | −1.7 ± 0.3 | **−5.6 ± 0.4** | +0.7 ± 0.4 | +6.5 ± 0.3 | +2.7 ± 0.2 | +0.9 ± 0.2 | −0.1 ± 0.2 | | |
| &nbsp; − L2 recipe | −4.1 ± 0.4 | −2.7 ± 0.5 | +0.2 ± 0.6 | +10.8 ± 0.6 | +10.9 ± 0.4 | +5.1 ± 0.3 | +3.5 ± 0.2 | −4.6 ± 0.5 | | |
| **B2: Q25 short fit** | 91.7 | 81.9 | 63.5 | 50.8 | 32.6 | 18.3 | 22.7 | 9.0 | 0.42 h | 1.3 |
| &nbsp; − N1x UMAP | −0.2 ± 0.2 | −2.7 ± 0.3 | −8.9 ± 0.5 | −2.6 ± 0.4 | +5.5 ± 0.3 | +2.6 ± 0.2 | +1.3 ± 0.2 | +0.1 ± 0.2 | | |
| P1 I1, UMAP top (index only) | 79.1 | 77.9 | 75.6 | 56.6 | 28.2 | 16.1 | 21.4 | 2.7 | | |
| P1 I1, small-network top | 79.0 | 77.6 | 75.3 | 57.2 | 30.7 | 18.6 | 23.1 | 2.6 | | |
| **B4: I1 under the Q25 partition layout** | 78.8 | 77.2 | 75.1 | 60.0 | 34.0 | 18.6 | 22.1 | 2.5 | (B1's) | 1.3 |
| &nbsp; − P1 I1 UMAP | −0.2 | −0.7 | −0.4 | +3.5 | +5.8 | +2.5 | +0.7 | −0.2 | | |

Per-level error of the fine level:

| Fine-centroid positions | k = 15 | 100 | 400 |
| --- | ---: | ---: | ---: |
| UMAP top + chain step (G12 recipe) | 95.9 | 54.4 | 34.5 |
| small-network top + chain step | **96.3** | 60.2 | 41.2 |
| Q25 short fit | 87.1 | 67.5 | 43.5 |
| **Q25 full fit** | 92.4 | **70.7** | **44.3** |

- **Q25 does not replace N1x on Wikipedia** (−1.7 at 100, −5.6 at 400) and does not move the text gap at 15 (91.8, unchanged; it comes from the fine-centroid search across partition edges, as the plan expected). It lifts 10,000 by 6.5.
- **The short fit is clearly worse here** (−2.7 at 100, −8.9 at 400, −2.6 at 2,000): with twice MONET's centroids, 100,000 updates leave the fine level's local order short of the full fit's (per-level error 87.1 at 15 against 92.4).
- **B4** again matches the best index-only layout from 15 to 400 and is ahead at 2,000 (+3.5) and 10,000 (+5.8).

## B3: positions for the fine centroids of partitions that Lance split

P4's `optimize_indices()` after the table doubled split 16 partitions into 90 on MONET and 13 into 67 on Wikipedia. Their fine level must be refitted: e-means (one per 64 rows) inside each new child partition over its rows, old and new, gave 12,160 (MONET) and 11,416 (Wikipedia) new fine centroids, replacing 5,061 and 3,798. Two short networks (100,000 updates, about 30 GPU-min each) per space: one fitted on the half table's fine centroids (it never saw the new ones), one refitted on the grown fine level (158,150 and 335,487 centroids). Per-level error: centroids as queries against the whole grown fine level, share of their k nearest positions in their true top 0.1%.

| Space | Network | New centroids, k = 15 | New, k = 100 | Old centroids, k = 15 | Old, k = 100 |
| --- | --- | ---: | ---: | ---: | ---: |
| MONET | half network (never saw the new ones) | 76.4 | 58.0 | 86.8 | 65.5 |
| | refitted network | 86.2 | 62.4 | 86.7 | 65.6 |
| Wikipedia | half network | 67.0 | 60.5 | 80.0 | 66.9 |
| | refitted network | 79.9 | 70.8 | 79.8 | 66.7 |

- **An existing network places unseen centroids about 10 to 13 points worse at 15** than ones it was trained on, and 4 to 10 points worse at 100; refitting removes the gap entirely (the refitted network places new and old equally). The forward pass is not useless: the new centroids still land among their own neighbors (median distance to the mean position of their 15 nearest old centroids: 43 gaps on MONET and 24 on Wikipedia, against 47 and 18 after refitting).
- Absolute distances between the two networks' positions are not meaningful (two independent fits differ globally: old centroids move a median of 247 and 425 gaps after a similarity alignment), so only the frame-free measures above are reported.
- **For a Lance user:** after `optimize` splits partitions, a network gives the new fine centroids usable positions immediately (one forward pass), 10 to 13 points below a refit at 15; a short refit (30 GPU-min) restores full quality. Splits touched 1 to 3% of the map (P4), so the refit can wait for a batch of them.

## Seeds of the partition tops (owner decision 2026-11-21)

The small-network top (P1's net-c100: T2's recipe on the 32,768 partition centroids, 100,000 updates) refitted with seeds 43 and 44, and the UMAP top with seeds 1 and 2; each under N1x through `q25l.py topmap` (proven: with UMAP s0 it reproduces P2's fine positions to 9e-16 and the rows exactly). Mean over the three seeds, with the spread (max − min) beside it. The Q25 network is one seed (42); its rows are read against the tops' spread: a difference within one spread is "at the line".

**MONET** (complete):

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N1x, UMAP top, seeds 0 / 1 / 2 | 98.5 ± 0.1 | 96.1 ± 0.0 | 91.1 ± 0.1 | 68.7 ± 0.4 | 49.1 ± 0.8 | 38.3 ± 0.7 | 35.0 ± 0.4 | 12.7 ± 0.0 |
| N1x, small-network top, seeds 42 / 43 / 44 | 98.5 ± 0.1 | 96.1 ± 0.1 | 91.2 ± 0.0 | 72.3 ± 0.1 | 55.8 ± 0.3 | 44.1 ± 0.2 | 36.9 ± 1.0 | 12.6 ± 0.1 |
| &nbsp; small network − UMAP (means) | 0.0 | 0.0 | +0.1 | **+3.6** | **+6.7** | **+5.8** | **+1.9** | −0.1 |
| B1: Q25 full fit (seed 42) | 98.3 | 94.2 | 86.5 | 77.7 | 57.8 | 44.5 | 35.8 | 12.9 |
| &nbsp; − small-network mean | −0.2 | **−1.9** | **−4.7** | **+5.4** | **+2.0** | +0.4 | −1.1 | +0.3 |

- **The partition tops are stable across seeds**: every depth to 400 within 0.1 points, 2,000 within 0.1 (network) and 0.4 (UMAP), 10,000 within 0.3 and 0.8. Only the share at 1% of the small network moves a full point.
- **The small-network top's lead over UMAP at 2,000 and beyond is real**, 5 to 20 times the larger spread (+3.6, +6.7, +5.8 in the share at 0.1%). It was a single-seed reading in G12; it now holds over three.
- **Q25 against the small-network top**: its losses at 100 and 400 (−1.9, −4.7) and gains at 2,000 and 10,000 (+5.4, +2.0) are all far past the spread; at 15 (−0.2), the share at 0.1% (+0.4) and B15 it is at the line, and the share at 1% (−1.1) is just past the small network's 1.0 spread. Q25's own seed spread is not measured.

**Wikipedia** (resumed and completed 2026-11-22):

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N1x, UMAP top, seeds 0 / 1 / 2 | 91.9 ± 0.0 | 84.5 ± 0.1 | 72.4 ± 0.0 | 53.4 ± 0.1 | 27.0 ± 0.4 | 15.6 ± 0.4 | 21.3 ± 0.4 | 8.9 ± 0.1 |
| N1x, small-network top, seeds 42 / 43 / 44 | 91.7 ± 0.1 | 84.5 ± 0.0 | 72.2 ± 0.1 | 54.1 ± 0.2 | 29.7 ± 0.1 | 18.1 ± 0.1 | 23.0 ± 0.5 | 8.8 ± 0.1 |
| &nbsp; small network − UMAP (means) | −0.1 | −0.1 | −0.2 | **+0.7** | **+2.7** | **+2.6** | **+1.7** | −0.1 |
| B1: Q25 full fit (seed 42) | 91.8 | 82.9 | 66.8 | 54.2 | 33.6 | 18.4 | 22.3 | 8.9 |
| &nbsp; − small-network mean | +0.1 | **−1.6** | **−5.4** | +0.1 | **+3.9** | +0.3 | −0.6 | +0.1 |
| &nbsp; − UMAP mean | −0.1 | **−1.7** | **−5.6** | **+0.8** | **+6.6** | **+2.9** | **+1.0** | 0.0 |

- **Stable again**: spreads 0.0 to 0.2 to 2,000, at most 0.5 beyond.
- **The small-network top's lead on Wikipedia is smaller than on MONET but past the spread** from 2,000 on (+0.7, +2.7, +2.6, +1.7); to 400 the two tops are at the line (−0.1 to −0.2, one to two spreads).
- **Q25 on Wikipedia**: −1.6 at 100 and −5.4 at 400 against the small network are 10 to 50 spreads; at 15, 2,000, the shares and B15 it is at the line; at 10,000 it is +3.9.

## Cost per million rows, beside G12's recipe

GPU-hours and CPU core-hours per million rows (MONET 19.33M, Wikipedia 41.96M). Every Q25 arm reuses the recipe's own fine level (e-means inside the partitions, G12's pass 2), so its cost is in addition to that pass, not instead of it.

| Arm | MONET GPU-h/M | MONET CPU core-h/M | Wikipedia GPU-h/M | Wikipedia CPU core-h/M |
| --- | ---: | ---: | ---: | ---: |
| G12 recipe: N1x, UMAP top (fine level + placement, pass 2) | ~0 (UMAP seconds) | 0.37 | ~0 | about 0.19 |
| + small-network top instead of UMAP (fit + re-placement) | 0.028 | 0.050 | 0.013 | 0.031 |
| + B2: Q25 short fit (100,000 updates) + placement | 0.026 | 0.061 | 0.010 | 0.031 |
| + B1: Q25 full fit (650,874 updates) + placement | 0.152 | 0.062 | 0.066 | 0.031 |
| + B3 refit after `optimize` splits (short fit on the grown fine level) | 0.023 | | 0.010 | |

## Result and what it changes for a Lance user

Completed 2026-11-22 12:14 PM Eastern (paused 2026-11-21 9:28 AM to 2026-11-22 1:21 AM Eastern for the centroid-trainer benchmark).

- **One network over the fine centroids does not replace N1x on either Lance space.** It holds 15 neighbors (−0.1 on both) but loses at 100 (−2.0 MONET, −1.7 Wikipedia) and 400 (−4.6, −5.6) against the UMAP-top recipe, and by the same amounts against the three-seed small-network top, many times the seed spread. **It beats N1x in the far range** on both: +8.7 / +8.4 (MONET) and +0.7 / +6.5 (Wikipedia) at 2,000 / 10,000, and on MONET it would pass G12's own 2-point line against M1's chain.
- **The small-network top is the recommended change.** Over three seeds it equals the UMAP top to 400 neighbors (within 0.2) and is ahead from 2,000 on by more than the spread: +3.6 / +6.7 on MONET, +0.7 / +2.7 on Wikipedia, with the share at 0.1% +5.8 and +2.6. It costs about 30 GPU-minutes on 32,768 points regardless of table size.
- **Recipe for a Lance user, revised:** (1) e-means partitions passed as `ivf_centroids`, unchanged; (2) lay out the partition centroids with the small network (T2's recipe, 100,000 updates) instead of UMAP; (3) fine level inside partitions and N1x placement, unchanged. Use a full fine-centroid network (Q25, about 3 GPU-hours) only when the far range (2,000 neighbors and beyond) matters more than 100 to 400; it costs 5 to 11 times the small top per million rows.
- **After `optimize` splits partitions:** a fine-centroid network gives the new fine centroids positions at once by one forward pass, 10 to 13 points below a refit at 15; a 30-minute short refit closes the gap. With the small-network top instead, the new partition centroids would get positions from that network's forward pass and their fine centroids from the N1x step, with no network at the fine level; that path was not measured here.
- **The fine-centroid network can also lay out the partitions (B4)**, matching the best index-only layout to 400 and ahead beyond, so a user who fits Q25 does not need a separate top.
- **The text gap at 15 neighbors (Wikipedia 91.8 against L2's 95.9) is untouched by any layout**, as the plan predicted: it comes from the fine-centroid search across partition edges.
- One seed (42) for every Q25 network; three seeds for the partition tops.
