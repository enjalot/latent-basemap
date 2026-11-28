# Q18: the MiniLM map grown to 171M on a file fitted at 100M

**Why.** Whether a centroid file fitted at 100M serves a collection twice the size, and what a 2x build costs.

**Setup.**
- **Rows:** each corpus' first 66,666,667 / 66,666,667 / 66,666,666 rows (D2's 100M is each corpus' prefix). The row view is built from the registry's shapes, because one fineweb shard has 802 trailing bytes that the registry ignores.
- **Eligibility:** T1's population rules over those 200M rows. Removed:
  - invalid vectors: 235,469;
  - prior registries: 143,667;
  - the protected component closure: 28,361,389;
  - components shared with dev or test queries: 107,147.
  - Every T1 row passes. No new row has zero norm.
- **Population: 171,152,328**, made of T1's 84,674,573 plus 86,477,755 new rows.
- **Centroids:** T1's 2^21, unchanged, with N6 positions. T1's rows keep their saved top-15 ids, network positions and exact layer, read in place. Only the new rows were searched (exact float32 top 15), positioned by the N6 network and placed with micro_source10. One top-15 file covers the new rows (5.2 GiB).
- **Truth:** exact for the 4,096 dev queries over the 171M (T1's recipe: top 32 with the mass-15 tie rule, the exact top-0.1% threshold, histogram thresholds, random mean).
- **Scores:** T1's table (network, exact-k21, d50-k21) at 171M against T1's 84.7M figures. The difference is unpaired, because the populations differ.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/q18.py`. Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/i/q18/` (`report.json`, `population.json`).

## Result

| Map | Population | Top 0.1% | Top 1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| network | 84.7M | 39.8 | 69.7 | 0.3 | 13.2 | 61.0 | 78.2 |
| | 171M | 39.0 | 69.3 | 0.1 | 8.4 | 61.8 | 78.9 |
| 2^21 exact | 84.7M | 97.0 | 99.4 | 10.4 | 31.6 | 64.8 | 78.9 |
| | 171M | 96.5 | 99.5 | 7.2 | 30.1 | 65.0 | 79.0 |
| 2^21 d50 | 84.7M | 96.9 | 99.4 | 10.3 | 31.5 | 64.7 | 78.9 |
| | 171M | 96.4 | 99.5 | 7.2 | 30.0 | 64.9 | 78.9 |

- **The 100M file serves 171M.** Under the layer, top 0.1% falls 0.5 points, R0.1% and R1% hold (+0.2, +0.1 exact; +0.2, +0.1 d50), and B2000 falls 1.5.
- **B15 falls 3.2 points (10.3 to 7.2)** because the file now has 82 references per centroid against 40. This is the B15 peak again: a 2x collection wants about 2x the centroids for B15. On every other score the file holds.
- The network alone loses 4.8 points of B2000 at 171M; under the layer the loss is 1.5.

**Cost of a 2x build on a fixed file:**
- **GPU:** 1.7 hours of exact search for 86.5M new rows plus their network positions, and 8 minutes of truth.
- **CPU:** 17 minutes of placement on 12 processes; eligibility in 5 minutes.
- **Storage:** 11 GiB (top-15 ids 4.8, network positions and layer 1.9, truth stream 1.0, identity arrays 2.6).
- Nothing about the existing 84.7M is recomputed.

## Resources

About 1.8 GPU-stage hours (a first try failed in seconds on a host and device type error), about 8 CPU core-hours, 11 GiB.
