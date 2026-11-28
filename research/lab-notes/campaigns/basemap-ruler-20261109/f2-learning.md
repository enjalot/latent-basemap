# F2: the named lookup on MONET

**Setup.**
- **Layer.** E3's 262K MONET centroids at their `UC_W2048_D3` positions.
- **References.** Placed with exact vectors (E3's exact cell).
- **Queries.** F1's lookups: d50 is the named one; c, d15, d100 and d200 are for comparison. The pq32 codebook is C2's, fitted on training rows only.
- **Instrument.** R1 MONET at 4M with the 4,096 dev queries. CLIP retention is R1's second opinion, paired against `UC_W2048_D3`.

| Map | Top 0.1% | CLIP retention (gain over the network [95%]) | Top 1% | B15 | B2000 | R0.1% | R1% |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `UC_W2048_D3` | 76.6 | 76.5 | 93.8 | 6.5 | 79.8 | 84.7 | 90.9 |
| E3 pq32 / pq32 | 87.8 | 82.3 (+5.7 [+5.2, +6.3]) | 98.4 | 10.8 | 65.6 | 73.4 | 86.0 |
| E3 exact / exact | 93.2 | 87.5 (+11.0 [+10.5, +11.5]) | 98.7 | 18.4 | 75.7 | 81.4 | 89.5 |
| c: exact / pq32 | 85.7 | 78.6 (+2.1 [+1.4, +2.8]) | 98.3 | 7.2 | 62.7 | 72.0 | 85.3 |
| d15 | 85.8 | 78.8 (+2.3 [+1.7, +3.0]) | 98.3 | 7.7 | 62.8 | 72.0 | 85.3 |
| **d50** | **93.4** | **87.2 (+10.7 [+10.2, +11.2])** | 98.8 | 17.5 | 74.6 | **80.8** | 89.6 |
| d100 | 93.3 | 87.4 (+10.9) | 98.8 | 17.9 | 75.2 | 81.2 | 89.4 |
| d200 | 93.3 | 87.4 (+10.9) | 98.8 | 18.2 | 75.6 | 81.4 | 89.6 |

**Verdict: pass on all three conditions.**
- **Top 0.1%.** d50 keeps 101% of the exact arm's gain over the network: +16.8 of +16.6.
- **CLIP retention.** It keeps 97%: +10.7 of +11.0. pq32 kept 52% in E3.
- **R0.1%.** It is 80.8 against the network's 84.7, 3.9 points lower, inside the 5-point allowance.

**What it shows.**
- **E3's fail was the code on the query side, and a 50-centroid rerank removes it.** The reranked 15 overlap the exact 15 in 72% of slots at d50, 84% at d100 and 91% at d200.
- **The pattern matches OpenAlex.** Exact references with pq32 queries are worse than pq32 on both sides (c, d15), and the layer still costs mid-range structure. B2000 is 74.6 against the network's 79.8, and R0.1% is 3.9 lower.
- **B15 grows with the shortlist** (17.5 at 50 to 18.2 at 200), but slowly.

**Cost.** About 1 CPU-core hour: five query placements and scores at about 1 minute each, plus CLIP for seven maps.

**Assets.**
- Cells: `gsv:/data2/latent-basemap-research/ruler-20261109/f/f2-*/`.
- CLIP: `f/f2-clip.csv`.
- Scores: `r1/per-query/monet/F_f2-*/`.
- Code: `experiments/ruler_20261109/f2.py`, `f2_cells.sh`.
