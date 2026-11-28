# G5: a network trained on centroids (MiniLM)

**Why.** The network has to place centroids, and J1 found it places neighboring centroids poorly (per-level error 51% at k = 15 for 2^18). G5 asks whether the network is better spent on the units it has to place: train it on the 2^18 centroids themselves, then use it to position 2^18 and 2^21.

**Setup.**
- **Training:** T2's MiniLM recipe (3D, width 2048, seed 42, 650,874 updates, the same rank policy). The training rows are D2's 262,144 MiniLM 2^18 centroids, on their own exact 15-NN fuzzy graph (5.6M edges). Only the rows and the graph change from N6.
  - The fit took 2.94 GPU-hours, the same update count as N6 at 0.04 of the rows (191 epochs).
  - The model and the positions of the 2^18 and 2^21 centroids are saved.
- **Maps:**
  - `flat18@net=g5` and `flat21@net=g5`: every centroid of the file positioned by G5, then points placed as before.
  - `c21-18@net=g5`: G5 positions the 2^18 centroids, and each 2^21 centroid is placed against its 15 nearest 2^18 (J1's chain step). It was added after the flat results showed G5's 2^18 positions are the best of any network. It cost 3.2 CPU core-hours and no GPU.
- **Scored** with J1's measures (outside queries for the wider score; all queries for the table).
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/j3.py` (`g5`) and `j1.py`. Model in `gsv:/data2/latent-basemap-research/ruler-20261109/j/g5/minilm/fits/minilm-n262144-w2048-d3-s42/`; maps in `j/minilm/maps/<map>/`.

## Result

Per-level error: each level's centroids scored as points against their own true top 0.1% (4,096 sampled centroids):

| Level | Positions | k = 15 | 100 | 400 | 2,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2^18 | N6 network | 50.8 | 40.4 | 23.8 | 7.7 |
| | J1 chain 18-15 | 69.7 | 36.7 | 20.2 | 6.8 |
| | **G5 network** | **71.1** | **49.6** | **25.1** | 7.4 |
| 2^21 | N6 network | 49.1 | 46.6 | 41.3 | 27.2 |
| | G5 network | 49.3 | 46.6 | 40.7 | 25.1 |
| | J1 chain 21-18-15 | **90.2** | **63.8** | 37.3 | |
| | chain 21-18 on G5's 2^18 | 82.5 | 60.5 | **46.6** | 25.1 |

Wider score, top 0.1% (top 1% at 10,000 in brackets):

| Map | 15 | 100 | 400 | 2,000 | 10,000 |
| --- | ---: | ---: | ---: | ---: | --- |
| flat 18 (N6) | 93.6 | 92.6 | 80.9 | 45.6 | 33.9 (64.2) |
| **flat 18 (G5)** | 93.5 | 92.4 | **83.2** | **54.6** | **41.0** (72.5) |
| flat 21 (N6) | 97.1 | 68.2 | 45.7 | 37.8 | 32.4 (63.4) |
| flat 21 (G5) | 97.1 | 68.0 | 46.4 | 38.9 | 33.5 (62.5) |
| c21-18 (N6) | 97.5 | 89.0 | 73.2 | 42.2 | 30.9 (60.6) |
| **c21-18 (G5's 2^18)** | 97.4 | 88.9 | 74.7 | 49.2 | **37.0** (68.2) |
| c21-18-15 (named, N6 top) | 97.5 | 88.9 | **76.6** | **57.6** | 33.6 (62.4) |

Table:

| Map | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat 18 (N6) | 93.6 | 4.2 | 38.5 | 64.4 | 78.0 |
| flat 18 (G5) | 93.5 | 4.1 | 39.8 | 66.8 | 76.8 |
| flat 21 (N6) | 96.9 | 10.3 | 31.5 | 64.7 | 78.9 |
| flat 21 (G5) | 96.9 | 10.1 | 30.3 | 62.6 | 76.6 |
| c21-18 (G5's 2^18) | 97.5 | 10.0 | 41.6 | **66.7** | 76.9 |
| c21-18-15 (named) | 97.5 | 10.0 | **45.2** | 64.0 | 75.4 |

Separation, share of a query's 400 nearest map rows in its own ~2,048 container (true 53.6): flat 18 56.1 (N6) and 57.7 (G5); flat 21 39.4 and 41.9; c21-18 on G5's 2^18 50.3, against 50.5 for the named chain.

- **A network trained on the units it places places them much better.** At 2^18, G5 lifts the per-level error at 15 from 50.8 to 71.1 and at 100 from 40.4 to 49.6. That is better than J1's chain step (69.7 / 36.7) at both ranges.
- **It does not carry down to units it was not trained on.** G5's positions of the 2^21 centroids are no better than N6's (49.3 against 49.1 at 15). Training on 2^18 fixes 2^18, not 2^21.
- **For the map, G5 helps most at the far range.** Flat 18 on G5 gains 2.3 at 400, 9.0 at 2,000 and 7.1 at 10,000, plus 2.4 of R0.1%. It loses 1.2 of R1%.
- **G5's 2^18 under a chain is the best MiniLM map at 10,000 and on R0.1%.**
  - c21-18 on G5 scores 37.0 at 10,000 against 33.6 for the named chain and 35.9 for the network. Its R0.1% is 66.7 against 64.0, and its R1% 76.9 against 75.4.
  - It is weaker at 400 (−1.9) and 2,000 (−8.4) than the named chain, and below J1's line at 400 (−6.3 against flat 18; the line is −5). So it does not pass.
  - The extra 2^15 level is what holds 400 to 2,000. G5's network does not replace it.
- **Cost:** 2.94 GPU-hours for a 262K-row fit. A network that places 2^15 centroids would be smaller still. This points at training the top of the chain's network on the chain's top level.

## What this decides

- The network is better spent on the units it has to place. The 2^18 centroids are placed better by G5 than by a chain step, and the far range of a map improves with them.
- G5 does not change the named chain. fine-18-15 on N6's top still passes J1's lines, and the G5 chain does not.
- **Untested combination (not run in Part J):** c21-18-15 with the 2^15 top positioned by a network trained on the 2^15 centroids, or by G5. This would test whether a centroid-trained top keeps the named chain's 400 to 2,000 range and adds G5's 10,000 and R0.1% gains. G2 suggests the top's quality matters only beyond 2,000 neighbors, so the gain, if any, should be at 10,000 and in R0.1%.

## Resources

- **GPU:** 2.95 hours (the fit; the graph build took seconds).
- **CPU:** about 11 core-hours (three placements, three wider scores, tables, separation, per-level error).
- **Storage:** 4.2 GiB (training rows and graph 0.5, three layers 3.6, caches 0.5).
