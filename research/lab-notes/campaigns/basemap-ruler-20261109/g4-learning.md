# G4: all eligible MiniLM rows (343M) on the 2^21 file

**Why.** Find the cost and the scores of a build four times the 84.7M working build on a fixed centroid file, and whether T1's 2^21 file still holds at about 160 rows per centroid. Q18 did this for 171M on flat 2^21. G4 uses J1's named chain.

**Setup.**
- **Rows:** T1's population rules over each corpus' rows after its first 66,666,667, the rows Q18 did not cover.
  - Tail rows: 205,547,778.
  - Removed: invalid vectors 3,611; prior registries 96,078; protected registry 0; the protected component closure 33,400,588; components shared with dev or test queries 109,210.
  - No new row has zero norm.
- **Population: 343,090,619.** This is Q18's 171,152,328 (T1's 84.7M and Q18's 86.5M) plus 171,938,291 new rows. A check confirms no tail row overlaps Q18's 200M index.
- **Centroids:** T1's 2^21 file, unchanged, with J1's named chain c21-18-15. The network (N6) places the 2^15 centroids. Each 2^18 centroid is placed against its 15 nearest 2^15 centroids, and each 2^21 centroid against its 15 nearest 2^18.
  - Only the new rows were searched: exact float32 top 15 against 2^21, plus N6 network positions.
  - Every row was then placed with micro_source10 against its 15 nearest 2^21 centroids. Earlier rows' saved top-15 ids were read in place.
- **Truth:** exact for the 4,096 dev queries over the 343M, by T1's recipe (Q18's code with the unified row reader).
- **Scores:** T1's table over all queries, as in J1. The wider score uses the 2,890 outside queries, the ones whose rows are not among D2's rows that fitted the file. The comparison with 84.7M and 171M is unpaired, because the populations differ.
- **Cut for the CPU ceiling:** flat 21 was not placed at 343M. Q18's flat 2^21 at 171M stands in for it.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/g4.py`. Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/j/g4/` (`population.json`, `search.json`, `truth.json`, `place-c21-18-15.json`, `per-query/<map>/{full,wide}.npz`).
- **A fix after scoring:** the first `dev_inside` tested whether each dev row was in the population. Populations already exclude dev components, so every query came out "outside". It now uses T1's mask (`dev-inside-d2.npy`), and the saved `outside` fields were rewritten. Over all queries, the wider score at 15 is 95.1; outside queries alone give 93.8.

## Result

Wider score, top 0.1% (outside queries; top 1% at 10,000 in brackets):

| Map | Population | Rows per 2^21 centroid | 15 | 100 | 400 | 2,000 | 10,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| network (N6) | 84.7M | | 41.3 | 41.0 | 40.5 | 39.2 | 35.9 (68.2) |
| | 343M | | 37.5 | 37.5 | 37.5 | 37.2 | 35.9 (68.8) |
| c21-18-15 | 84.7M | 40 | 97.5 | 88.9 | 76.6 | 57.6 | 33.6 (62.4) |
| | **343M** | **164** | **93.8** | **92.5** | **85.6** | **71.4** | **52.0** (80.4) |

T1's table (all queries):

| Map | Population | Top 0.1% | Top 1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| network | 84.7M | 39.8 | 69.7 | 0.3 | 13.2 | 61.0 | 78.2 |
| | 171M (Q18) | 39.0 | 69.3 | 0.1 | 8.4 | 61.8 | 78.9 |
| | 343M | 37.7 | 69.0 | 0.1 | 5.2 | 61.9 | 79.9 |
| flat 2^21 | 84.7M | 97.0 | 99.4 | 10.3 | 31.5 | 64.7 | 78.9 |
| | 171M (Q18) | 96.5 | 99.5 | 7.2 | 30.1 | 65.0 | 79.0 |
| c21-18-15 | 84.7M | 97.5 | 99.8 | 10.0 | 45.2 | 64.0 | 75.4 |
| | **343M** | **95.1** | **99.5** | **4.9** | **39.7** | **63.1** | **75.6** |

- **The 2^21 file serves 343M except at the finest scale.**
  - Top 1%, R0.1% and R1% hold (−0.3, −0.9, +0.2).
  - Top 0.1% at 15 falls 2.4 points (97.5 to 95.1).
  - B15 halves (10.0 to 4.9). This is the B15 peak again, now at 164 rows per centroid against 40: Q18 lost 3.2 at 2x, and G4 loses 5.1 at 4x. A 4x collection wants a finer file for B15.
- **The higher wider scores at 343M are mostly a change of scale, not a better map.** A fixed k is a quarter of the share of the collection it was at 84.7M, and the true top 0.1% is four times as many rows. Compared at the same share of the population (k at 343M ≈ 4 × k at 84.7M):
  - 400 at 343M (85.6) against 100 at 84.7M (88.9);
  - 2,000 (71.4) against 500 (about 74);
  - 10,000 (52.0) against 2,500 (about 54, interpolated on log k).
  - So at matched share the chain loses about 2 to 4 points across the range. That is in line with the 2.4 it loses at 15.
- **The chain keeps its lead over a flat file as the collection grows.** B2000 is 39.7 at 343M against 30.1 for flat 2^21 at 171M. The network alone keeps losing B2000 with size (13.2, 8.4, 5.2).

**Cost of a 4x build on a fixed file:**
- **GPU:** 3.33 hours of exact search and network positions for the 171.9M new rows, and 16 minutes of truth.
- **CPU:** eligibility in 4 minutes. Placement of all 343M rows took 57 minutes on 12 processes; only the new rows strictly need it. Scoring took 70 minutes for the table and 61 for the 10,000-neighbor wider score.
- **Storage:** 25 GiB against a 30.7 GiB forecast. Over 1 GiB: top-15 ids 10.3, unified row index 5.8, layer 4.1, network positions 2.1, tail ids 1.6, truth stream 1.1.
- Nothing about the existing 171M is recomputed except the layer under the chain's new centroid positions.

## Resources

- **GPU:** 3.6 hours (search 3.33, truth 0.27).
- **CPU:** about 14 core-hours (placement, two tables, two wider scores, eligibility, two failed truth tries).
- **Storage:** 25 GiB.
