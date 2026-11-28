# C4: the width-4096 global 3D network, run to completion

**Question.** Does a wider global network keep more detail? This finishes the fit that Part B stopped at its forecast (`w4-learning.md`).

**Fit.**
- **Recipe.** It is W4's recipe unchanged: `UC_W2048_D3`'s registration cell (4M OpenAlex training rows, same graph and `controlled_config`, 650,874 updates, seed 42), with only `hidden_dim` set to 4096. That gives 47.2M parameters.
- **Restarted, not resumed.** The run started from update 0, because the trainer's exact state restore was not verified. The Part B checkpoint was moved to `w4/partb-stopped/`.
- **Forecast.** At 5% the rate was 17.66 updates per second, forecasting 10.42 hours. The stop was 12 hours.
- **Actual run.** It took 36,578 s (10.16 GPU-stage hours), from 12:24 to 10:35 PM ET on November 11, in the pinned environment under the GPU lease. All parameters are finite, and the saved model reloads to the same state hash.

**Scores on R1's instrument** (OpenAlex, 4,096 evaluation-v1 queries, clean references). Topic and field are retention with 95% intervals; the rest are raw percentages.

| References | Map | Topic ret. | Field ret. | Top 0.1% | Top 1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | `UC_W2048_D3` | 63.6 [61.1, 66.3] | 91.1 | 45.8 | 74.9 | 6.13 | 63.2 | 56.4 | 74.9 |
| 1M | width 4096 | 67.1 [64.4, 69.8] | 92.4 | 47.4 | 75.5 | 7.02 | 63.8 | 57.2 | 75.7 |
| 2M | `UC_W2048_D3` | 63.2 [60.7, 65.8] | 89.9 | 46.4 | 75.2 | 4.01 | 59.6 | 59.6 | 77.3 |
| 2M | width 4096 | 65.4 [62.8, 68.0] | 90.6 | 48.2 | 75.8 | 4.77 | 60.5 | 60.5 | 78.1 |
| 4M | `UC_W2048_D3` | 60.8 [58.4, 63.3] | 89.0 | 46.8 | 75.3 | 2.70 | 54.0 | 62.4 | 79.1 |
| 4M | width 4096 | **62.1** [59.6, 64.7] | 89.9 | 48.5 | 75.9 | 3.18 | 55.7 | 63.5 | 79.9 |
| 6.28M | `UC_W2048_D3` | 60.2 [57.6, 62.6] | 88.3 | 46.8 | 75.3 | 2.02 | 49.4 | 63.9 | 80.1 |
| 6.28M | width 4096 | 64.1 [61.7, 66.6] | 90.1 | 48.7 | 75.9 | 2.41 | 51.5 | 65.1 | 80.9 |

**Export size.** The model file is 188.9 MB, against 50.4 MB for `UC_W2048_D3` (3.7 times).

**Verdict.** At 4M, topic retention rises 1.2 points over `UC_W2048_D3`, under the plan's 4-point bar. The intervals overlap at every tier. Every measure moves the same way, by small amounts: about +1.7 top 0.1%, +0.5 B15 and +0.9 R1% at 4M.

**What changed our understanding.**
- **Width is not the lever.** Doubling the hidden width, with 3.7 times the bytes and 3.5 times the GPU time of the width-2048 fit, buys 1 to 4 points of topic retention and under 1 point of B15. A 13.9 MB centroid layer built from training rows only (C1, 262K) gives +12 points of topic retention and three times the B15 at 4M. That comparison crosses instruments (L0 against R1), so it is a direction, not a paired difference.
- **The network keeps its R1% lead.** About 80 at 4M for either width, against 65 for the C1 centroid layer.

**Assets.**
- Fit: `gsv:/data2/latent-basemap-research/ruler-20261109/w4/fits/openalex-A4000000-w4096-d3-s42/` (`model-u650874.pt`, `fit.json`, `query.npy`, `reference.npy`).
- Tail coordinates: `r1/coords/openalex/W4_W4096_D3/reference-tail.npy`.
- Scores: `r1/per-query/openalex/W4_W4096_D3/` and `r1/r1-scores.csv` (arm `W4_W4096_D3`).
- Code: `experiments/ruler_20261109/{fit_w4.py,r1.py,c4_score.sh}`.
