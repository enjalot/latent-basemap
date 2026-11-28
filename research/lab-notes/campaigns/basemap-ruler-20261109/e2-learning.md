# E2: what sets the ceiling near 75% (OpenAlex)

**Question.** The tiles arm keeps 75.6% of topic accuracy at 4M references; the exact frozen-support cell keeps 83.6% on the same 256 tiles. Which difference between them costs the 8 points?

**Setup.** Each cell changes one thing from the tiles arm (D1's `emeans-5` 262K swap cell). All cells are scored on the L0 instrument at 4M unseen references. Gains are paired over the 4,096 dev queries, with 95% bootstrap intervals.

| Cell | Change from the tiles arm |
| --- | --- |
| a | none |
| b | Each point's tile comes from October's rule on exact training anchors: the majority owner of its 15 nearest `train_2m` rows, using the saved exact anchors. |
| c | Routing, the 15-centroid lookup and placement all use the centroids' full float32 vectors, not pq32 codes. |
| d | Each centroid sits at the mean position of its members (those in its majority tile) in the fitted 2M October layout. There is no separate centroid layout. |
| e | 262,144 random training points replace the centroids, at their fitted 2M-layout positions and with exact vectors. Routing is by the nearest such point. |
| f | The exact frozen-support cell (`FROZEN2M_micro_source10`). |

**Result at 4M.** Each column gives the value, then the paired gain over the tiles arm with its interval.

| Cell | Topic retention | Top 0.1% | Top 1% | B15 | R0.1% | R1% |
| --- | --- | --- | ---: | ---: | --- | --- |
| a, tiles arm | 75.6 | 77.1 | 95.2 | 9.24 | 52.9 | 64.4 |
| b, October routing | 80.2 (+4.6 [+2.6, +6.6]) | 77.8 (+0.6) | 95.2 | 9.7 (+0.5) | 60.7 (+7.8) | 73.8 (+9.4 [+8.7, +10.1]) |
| c, full vectors | **85.7** (+10.1 [+7.3, +12.8]) | **87.9** (+10.7 [+10.1, +11.3]) | 97.8 | **14.1** (+4.9) | 61.3 (+8.5) | 70.3 (+5.9 [+5.2, +6.5]) |
| d, members' mean position | 77.2 (+1.6 [+0.1, +3.2]) | 76.2 (−1.0) | 94.4 | 9.3 (+0.1) | 53.4 (+0.5) | 64.5 (+0.1) |
| e, real points | 76.9 (+1.3 [−1.7, +4.4]) | 77.4 (+0.2) | 94.1 | 10.2 (+1.0) | 51.7 (−1.2) | 62.1 (−2.3) |
| f, exact frozen cell | 83.6 (+8.0 [+5.2, +10.9]) | 80.3 (+3.1) | 95.4 | 13.3 (+4.0) | 62.6 (+9.7) | 73.9 (+9.5) |

**Attribution.**
- **The 32-byte codes cost the most.** Swapping pq32 for the centroids' full vectors recovers more than the whole gap: c is 2 points above the exact frozen cell on topic retention and 7.6 points above it on top-0.1% share. pq32 changes the routed tile for 24% of references (route agreement 76.4%). It also reorders the 15 centroids each point is placed against.
- **Routing is the next lever, and it carries broad recall.** October's rule on exact training anchors gains 4.6 points of topic retention and 9.4 of R1%. It agrees with nearest-centroid routing on 75% of references and queries. Cell b uses 2M exact training vectors, which a client does not have, so it measures what routing is worth, not a shippable rule.
- **The centroid layout and the use of centroids cost little.** Placing centroids at their members' mean position (d) gains 1.6 points. Real training points in place of centroids (e) gain 1.3, with an interval that includes zero, and they lose R1%.
- **The cells interact; they do not add up.** b + c + d + e would be 17.6 points, more than twice the 8-point gap. Full vectors already fix much of the routing, because exact search sends a point to a better tile. Cell f has exact vectors and anchor routing but uses 2M anchors in October's per-tile layout, and it scores below c on topic and top 0.1% while it leads on R0.1% and R1%.

**Repeated on the no-tile arm (net3, E1).** Routing and the tile layout do not apply there, so only c and e are repeated. Gains are over net3's 75.8 / 75.3 / 9.24 / 71.9.

| Cell | Topic retention | Top 0.1% | B15 | R1% |
| --- | --- | --- | ---: | --- |
| net3, pq32 | 75.8 [73.3, 78.3] | 75.3 | 9.24 | 71.9 |
| c, full vectors | **86.2** (+10.4 [+7.7, +13.0]) | **85.2** (+9.9) | **14.1** | **76.8** (+4.8 [+4.2, +5.4]) |
| e, 262K real points at their UC_W2048_D3 positions, exact vectors | 75.4 (−0.4 [−3.5, +2.6]) | 74.7 (−0.6) | 10.2 | 68.9 (−3.0) |

Without tiles, full vectors give the best cell measured in this campaign. Topic retention is 86.2, against 83.6 for the exact frozen cell and 62.6 for the network alone. R1% is 76.8, at the 77 line of E1's pass rule. Real points in place of centroids do not help.

**What changed our understanding.**
- **The ceiling near 75% comes from the codes, not from centroids, tiles or the centroid layout.** pq32 was chosen in L1 as the cheapest lookup within tolerance on recall at the reference level. Ranking 15 of 262K centroids is a harder job, and pq32 is not good enough at it.
- **A full-vector centroid file costs bytes.** At 262K centroids it is 805 MB in float32 or 403 MB in float16, against 13.9 MB for pq32. A larger code (pq64, pq96, 8-bit scalar) was not tested here. It is the obvious next measurement between the two.

**Cost.** About 3 CPU-core hours for placements and scoring, plus 0.06 GPU-hours for the exact searches (216 s).

**Assets.**
- Cells: `gsv:/data2/latent-basemap-research/ruler-20261109/e/e2-{b,c,d,e,net3-c,net3-e}/` (`reference.npy`, `query.npy`, `cell.json`).
- Exact searches and the 262K sample: `gsv:/data2/latent-basemap-research/ruler-20261109/e/e2/`.
- Scores: `l0/per-query/E_e2-*/4000000.npz`. Code: `experiments/ruler_20261109/e2.py`.
