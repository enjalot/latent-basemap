# I2: nested and finer files (MiniLM at 84.7M)

**Why.** At full size, 2^21 has 40 references per centroid, past the B15 peak. H3 was to test one step finer (2^22), and a nested file that delivers fine centroids without a large download. H3 ran out of storage in Part H; I2 runs it with two changes.
- Scores at 32M and 84.7M only.
- One top-15 file per arm over the population, and the parent file at 8 parents unless the 32-parent cell is more than 1 point ahead on a 4M sample.

**Setup.**
- **flat-22:** 2^22 centroids on D2's 100M rows.
  - A flat e-means fit (the probe peaked at 23.2 GB) ran out of GPU memory at the start of its third epoch after 70 minutes. This was in e-means' centroid preparation, which the probe did not exercise. Nothing was saved; the 1.2 GPU-hours count against the ceiling (`i/i2/flat-oom.json`).
  - It was refitted in parts, H2's rule: 1,024 coarse cells on 2M population rows, largest-remainder allocation, e-means per cell, 3 epochs. That took 56 minutes.
- **nested-22:** the existing children from Part H (`h/h3/nested/`, 4,164,098 children under T1's 2^18 parents, read in place). A row's 15 nearest are searched exactly among the children of its nearest parents.
- **8 against 32 parents** (T1's 4M tier, exact): nested32 − nested8 was −0.22 top 0.1%, +0.01 B15, −0.15 R0.1%. Every gap is under 0.25 points, so 8 parents were used and a top-8 parent file was kept (3.0 GiB).
- **Search:** one float32 pass over the population for the exact top 15 at 2^22, the top 8 parents, and the nested top 15 (3.4 GPU-hours, 132 s per million rows).
- **Placement:** micro_source10 at N6's centroid positions.
- **Queries:**
  - flat-22: exact, and d50 with T1's pq32 codebook (d50 finds 77.6% of the exact 15).
  - nested: exact parents, or the client path (T1's 2^18 d50, top 8 of the reranked 50, then the float16 children of those parents). The client path finds 97.0% of the exact-parent children's 15.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/i2.py`, reusing `h3.py`. Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/i/i2/`.

## Result

Scores on T1's instrument (N6 build), in points.

| Tier | Map | Top 0.1% | Top 1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 84.7M | 2^21 d50 (T1) | 96.95 | 99.36 | 10.34 | 31.53 | 64.69 | 78.89 |
| | 2^18 d50 (T1) | 93.63 | 99.54 | 4.18 | 38.54 | 64.44 | 77.99 |
| | flat-22 exact | 93.95 | 97.61 | 11.41 | 27.48 | 62.95 | 77.85 |
| | flat-22 d50 | 93.76 | 97.57 | 11.31 | 27.29 | 62.87 | 77.89 |
| | nested8 exact | 93.71 | 97.45 | 10.08 | 28.34 | 64.43 | 78.71 |
| | nested8 client | 93.75 | 97.52 | 10.04 | 28.28 | 64.33 | 78.68 |
| 32M | 2^21 d50 (T1) | 89.47 | 94.97 | 13.43 | 33.07 | 61.42 | 76.74 |
| | flat-22 d50 | 76.83 | 88.48 | 12.14 | 29.95 | 60.26 | 76.41 |
| | nested8 client | 80.15 | 89.66 | 11.64 | 31.68 | 61.88 | 77.08 |

Paired differences at 84.7M (95% intervals):

| Pair | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | --- | --- | --- | --- |
| flat-22 d50 − 2^21 d50 | −3.19 (−3.63, −2.74) | **+0.97** (+0.58, +1.36) | −4.24 | −1.82 (−2.53, −1.12) | −1.00 |
| nested8 client − flat-22 d50 | −0.01 (−0.55, +0.52) | **−1.27** (−1.66, −0.88) | +1.00 | +1.47 (+0.78, +2.16) | +0.78 |
| nested8 exact − flat-22 exact | −0.23 | −1.33 (−1.73, −0.93) | +0.86 | +1.47 | +0.86 |
| nested8 client − 2^21 d50 | −3.20 (−3.65, −2.75) | −0.30 (−0.69, +0.09) | −3.25 | −0.36 (−1.02, +0.31) | −0.21 |

- **A finer file raises B15, but it is not worth it.**
  - flat-22 beats 2^21 on B15 by +0.97 (interval above zero). In this build 2^21's B15 is 10.3, not G8's 9.9.
  - It costs 3.2 points of top 0.1%, 1.8 of R0.1%, 1.0 of R1% and 4.2 of B2000, and doubles the client file (185 MB against 93 MB).
  - At 20 references per centroid, too few references sit near each centroid for top 0.1%, the same effect as the small tiers. At 32M (8 per centroid) flat-22 loses 12.6 points of top 0.1%.
- **Nested is not within 1 point of flat on B15 (−1.27).** It is level on top 0.1% and ahead on R0.1% (+1.5), R1% (+0.8) and B2000 (+1.0). By the plan's rule, nested does not match flat, and Q16 (nested children on MONET) does not run.
- **What nested does deliver:**
  - T1's 11.9 MB 2^18 file, plus a fetch per query of 38 KB of parent vectors and about 127 children (99 KB as float16 with positions, or 5.6 KB as pq32 codes).
  - It comes within 0.4 points of the 93 MB 2^21 file on B15 and R0.1% (intervals crossing zero), but loses 3.2 points of top 0.1% and 3.3 of B2000.
  - At 32M it beats flat-22 on top 0.1% by 3.3 points.
- **Occupancy** is like 2^21's: 74.9% (flat-22) and 74.3% (nested8) of rows in leaves over 300, against 69.5% at 2^21.

## Resources

- **GPU:** about 5.7 GPU-stage hours:
  - the failed flat fit, 1.2;
  - coarse cells and parts, 1.0;
  - the search, 3.4;
  - the 4M sample search and queries, 0.1;
  - the lease waits behind I3's GPU steps are not counted.
- **CPU:** about 25 core-hours (two full placements and one 4M sample placement at 12 processes; 10 scores).
- **Storage: 35 GiB, above the plan's forecast of about 30.**
  - The 4M-sample top-15 and layer files were written as full-size memmaps meant to stay sparse. The 4M rows are spread across the 100M, so they touched nearly every page: 11.6 GiB.
  - The rest: 2^22 centroids 6.1 GiB, two top-15 files 11.2 GiB, top-8 parents 3.0 GiB, two layers 2.4 GiB.
