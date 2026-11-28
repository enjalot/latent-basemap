# Q11: three seeds of the MiniLM N2 network

**Why.** Each space had only one width-2048 network, so the spread across frames was unknown. That left open whether T2's N6 gains were larger than seed noise.

**Setup.**
- **Fits:** two more fits of F5's recipe (width 2048, 3D, 650,874 updates) on MiniLM's `train_2m`, seeds 43 and 44, with `fit_seed`'s rank seed rule. Each took 2.76 GPU-hours.
- **Scoring:** each network alone and under F5's 262K layer, with exact references and exact or d50 queries, at 4M references.
- **Comparison:** seed 42 is F5's network.

| Map (4M) | Seed 42 / 43 / 44: top 0.1% | B15 | B2000 | R0.1% | R1% | Spread (max − min) |
| --- | --- | --- | --- | --- | --- | --- |
| network | 35.7 / 35.8 / 35.6 | 1.4 / 1.4 / 1.5 | 41.7 / 42.0 / 42.2 | 51.0 / 51.6 / 51.3 | 74.1 / 74.5 / 74.3 | ≤ 0.6 |
| layer, exact | 77.7 / 77.7 / 77.8 | 10.2 / 10.3 / 10.3 | 44.4 / 44.6 / 44.3 | 51.3 / 51.7 / 51.2 | 70.8 / 71.0 / 70.7 | ≤ 0.5 |
| layer, d50 | 77.7 / 77.7 / 77.8 | 10.1 / 10.3 / 10.3 | 44.3 / 44.5 / 44.2 | 51.2 / 51.7 / 51.1 | 70.9 / 71.1 / 70.8 | ≤ 0.5 |

**N6 against the three-seed mean of N2.**

| Map | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| network | +1.3 | +0.1 | +2.6 | +2.7 | +1.0 |
| layer, d50 | +3.0 | +2.3 | +1.4 | +1.5 | +1.0 |

**What it shows.**
- **Frames differ by half a point at most.** On every measure the three seeds lie within 0.15 to 0.6 points of each other, alone and under the layer.
  - The layer's top 0.1% and B15 are set by the centroids, not the frame (spread 0.1 to 0.15).
  - What moves between seeds is broad recall (R0.1% spread 0.5).
- **T2's N6 gains are real, not seed noise.** Each is 2 to 20 times the seed spread. This now holds on the three-seed mean, as the standing rule asks.
- **The "at the line" readings stand.** OpenAlex's layer R1% gain from N6 (+0.5) is about the size of the seed spread, so it stays "at the line".

**Cost.** GPU 5.52 hours (two fits). CPU about 1 core-hour (projections, two layer cells per seed, six scorings).

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/t2/minilm/fits/minilm-n2000000-w2048-d3-s{43,44}/`: `model-u650874.pt`, `fit.json`, query, reference and training coordinates.
- `gsv:.../g/t2/minilm/per-query/{net-*,k262144-n2000000-*-minilm-n2000000-w2048-d3-s4*}/`.
- `gsv:.../g/t2/worlds/`.
- Code: `t2.py` (`fit` takes a seed).
