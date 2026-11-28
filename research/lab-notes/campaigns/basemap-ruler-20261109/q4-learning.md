# Q4: the layer at MONET's full population (69.7M references, 266 per centroid)

**Question.** E1's OpenAlex table fell about 2.4 points of topic retention per doubling past 61 references per centroid. E3 used it to predict that the layer would keep about 69% at 266 references per centroid. This is the one test of the layer far above 60 references per centroid.

**Setup.**
- **Population.** All 69,722,800 universality MONET clean references (frozen-PCA DINO, 768-d).
  - The first 19M are read from Q3's float16 copy; the remaining 50.7M through the byte-verified frozen PCA by five reader processes.
  - Nothing else is staged: each 1M-row chunk is used and dropped.
- **Layer.** E3's 262K centroids at their `UC_W2048_D3` positions. Each reference's exact 15 nearest centroids are found on the GPU, and it is placed by `micro_source10` on the CPU in the same pass.
- **Queries.** The 4,096 R1 dev queries, placed by F1's named lookup (d50, F2's placement) or with exact vectors (E3's exact placement).
- **Network alone.** `UC_W2048_D3` positions for all 69.7M, projected in the same pass.
- **Truth and context**, gathered in the same pass:
  - each query's exact top 32 (mass-15 truth, R1's tie rule);
  - its exact top-0.1% threshold (the 69,722nd);
  - 65,536-bin similarity histograms for the 1% and 10% thresholds, which are therefore approximate to one bin (3e-5);
  - the mean similarity to 2,000 fixed random references.
- **Scoring.** R1's `score_map` at 69.7M; CLIP retention is R1's second opinion.

**Result.** Paired differences against the network, with 95% intervals over queries:

| Map | Top 0.1% | Top 1% | B15 | B2000 | R0.1% | R1% | CLIP retention |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `UC_W2048_D3` | 76.8 | 93.9 | 1.3 | 39.9 | 86.8 | 91.9 | 69.8 |
| **Layer, d50 queries** | **98.1 (+21.2 [+20.4, +22.1])** | 100.0 | 5.6 | 48.2 (+8.3) | 83.0 (−3.8 [−4.4, −3.1]) | 90.5 (−1.3) | **83.1 (+13.3 [+12.8, +13.8])** |
| Layer, exact queries | 97.9 (+21.1) | 100.0 | 6.6 | 51.4 (+11.5) | 84.0 (−2.8) | 90.7 (−1.2) | 83.7 (+13.9 [+13.4, +14.4]) |

**Against 4M** (E3 and F2, same centroids):

| Map | Top 0.1%: 4M → 69.7M | CLIP retention: 4M → 69.7M | R0.1%: 4M → 69.7M | B2000: 4M → 69.7M |
| --- | --- | --- | --- | --- |
| Network | 76.6 → 76.8 | 76.5 → 69.8 | 84.7 → 86.8 | 79.8 → 39.9 |
| Layer, d50 | 93.4 → 98.1 | 87.2 → 83.1 | 80.8 → 83.0 | 74.6 → 48.2 |
| Layer, exact | 93.2 → 97.9 | 87.5 → 83.7 | 81.4 → 84.0 | 75.7 → 51.4 |

**Verdict: the prediction is wrong in direction.**
- At 17 times more references (266 per centroid), the layer's lead over the network grows on every measure but R0.1% and R1%:
  - top 0.1% +21.2, against +16.8 at 4M;
  - CLIP +13.3, against +10.7;
  - B2000 +8.3, against −5.2;
  - B15 is 4.3 times the network's.
- d50 keeps 100% of the exact arm's top-0.1% gain and 96% of its CLIP gain. E3's two-thirds rule holds with room.
- R0.1% stays within 3.8 points of the network, inside F2's 5-point allowance.

**Why E1's curve did not carry over.**
- E1 measured *topic retention* on OpenAlex at up to 8M references and read the slope from two cells of one 65K-centroid row.
- That row's cells differ by 2.4 points, at the edge of a single-cell interval of about ±2.5. Its 8M cell also used the same centroids with references beyond their 2M training rows.
- MONET has no labels, so Q4 measures neighbor measures, not topics. On these, more references per centroid make each centroid a better summary of its neighborhood, as F5 also showed on MiniLM from 1M to 4M.
- The "peak at 15 to 60 references per centroid" in E1 is better read as no measurable change in that range, not a decline after it.

**For the 100M build.** With 2^21 centroids (Q1), 100M MiniLM rows give 48 per centroid. That is far below the 266 tested here, and nothing in Q4 argues for more centroids to keep detail. More centroids remain a question of cost and B15 (closest neighbors), not of decline.

**Cost.**
- GPU: 79 minutes of lease, 23 of them busy (1,404 s). The rest was waiting on reads through the frozen PCA.
- CPU: about 11 core-hours.
  - Five readers × 4 threads for about 55 minutes: about 18 thread-hours, about 5 core-hours effective.
  - Placement on 10 processes, about 4.
  - Scoring 3 × 6 minutes and CLIP, about 1.
- Storage: 1.7 GB (two 69.7M × 3 coordinate files). The full-population scoring took 4.5 to 6.5 minutes per map, far under the 10 to 24 core-hours forecast.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/q4/`:
  - `reference-layer.npy`, `reference-network.npy`;
  - `truth-stream.npz`, `context.npz`;
  - `per-query/{network,layer-d50,layer-exact}.npz`;
  - `clip.csv`, `stream.json`.
- Code: `experiments/ruler_20261109/q4.py`.
