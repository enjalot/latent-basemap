# I1: the MONET lookup

**Why.** H2's d50 lookup on MONET at 69.7M failed its line on R0.1% only (−2.6 to −3.1 against the network, allowance 2). The exact layers passed, and d50's 15 shared only 49 to 72% with the exact 15. I1 asks what closes the line and what it costs the client.

**Setup.**
- **Build:** H2's MONET build at 2^20 and 2^21p. References stay exactly placed (H2's layers, read in place). Only the queries change.
- **Codebooks:**
  - **c2:** C2's pq32, the one H2 used.
  - **refit:** pq32 fitted on 500K population rows (seed 20261116), T1's rule for MiniLM.
  - **opq:** faiss OPQ32 + PQ32 on the same rows.
  - **pq64:** 64-byte codes on the same rows.
- **The 500K rows are effectively a 65K subsample.** faiss trains each pq on at most 256 points per code, so refit and pq64 trained in 1 to 6 s. The same cap applied to C2's and T1's codebooks.
- **Lookup:** every shortlist is reranked by float16 centroid vectors, the client's fetch. Each query is placed with micro_source10 against the reranked 15, H2's rule. C2-d50 recomputed here matches H2's d50 (overlap .566 and .489; R0.1% −2.68 against H2's −2.7).
- **Scores:** H2's instrument at 69.7M, paired against the network and against the exact lookup (H2's per-query files).
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/i1.py`. Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/i/i1/` (`report.json`, `cells.json`, `client.json`, `check4m.json`).

## Result at 69.7M

| Cell | Exact 15 found | Top 0.1% | B15 | B2000 | R0.1% | R0.1% vs network (95%) | R0.1% vs exact | Share of exact gain | Fetch per query | Client file |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **2^20** | | | | | | | | | | |
| c2-d50 (H2) | 56.6% | 99.3 | 10.8 | 46.4 | 84.8 | −2.68 (−3.31, −2.05) | −1.64 | 99.4% | 77 KB | 46.9 MB |
| c2-d100 | 70.1% | 99.4 | 11.8 | 49.0 | 85.2 | −2.26 (−2.88, −1.64) | −1.23 | 99.8% | 154 KB | 46.9 MB |
| **c2-d200** | 81.1% | 99.4 | 12.6 | 50.9 | 85.7 | **−1.74** (−2.34, −1.14) | −0.71 | 99.9% | 307 KB | **46.9 MB** |
| c2-d400 | 89.3% | 99.5 | 13.0 | 52.0 | 86.0 | −1.45 (−2.03, −0.86) | −0.41 | 100% | 614 KB | 46.9 MB |
| refit-d50 | 56.4% | 99.3 | 11.0 | 46.7 | 85.1 | −2.40 | −1.37 | 99.5% | 77 KB | 46.9 MB |
| refit-d100 | 69.8% | 99.4 | 12.0 | 49.3 | 85.6 | −1.90 (−2.51, −1.29) | −0.86 | 99.8% | 154 KB | 46.9 MB |
| opq-d50 | 61.3% | 98.9 | 11.3 | 47.0 | 85.3 | −2.19 | −1.15 | 97.4% | 77 KB | 49.3 MB |
| **pq64-d50** | 76.8% | 99.4 | 12.6 | 50.7 | 86.1 | **−1.39** (−1.98, −0.79) | −0.35 | 99.8% | **77 KB** | 80.5 MB |
| **2^21p** | | | | | | | | | | |
| c2-d50 (H2) | 48.9% | 98.7 | 13.0 | 43.2 | 84.4 | −3.05 | −2.07 | 98.0% | 77 KB | 93.1 MB |
| c2-d200 | 73.9% | 99.1 | 15.2 | 47.6 | 85.6 | −1.88 (−2.47, −1.29) | −0.90 | 99.9% | 307 KB | 93.1 MB |
| c2-d400 | 83.7% | 99.1 | 15.9 | 49.1 | 85.8 | −1.65 | −0.67 | 99.9% | 614 KB | 93.1 MB |
| refit-d100 | 62.2% | 99.0 | 14.3 | 45.8 | 85.2 | −2.27 | −1.29 | 99.4% | 154 KB | 93.1 MB |
| opq-d50 | 52.5% | 98.4 | 12.9 | 43.3 | 84.6 | −2.88 | −1.90 | 96.5% | 77 KB | 95.4 MB |
| pq64-d50 | 70.3% | 99.0 | 15.2 | 47.7 | 86.0 | −1.49 (−2.06, −0.92) | −0.51 | 99.6% | 77 KB | 160.2 MB |

Pass line: no more than 2 points of R0.1% lost against the network, at least 95% of the exact layer's top-0.1% gain, and under 1 MB fetched per query.

- **H2's line closes.** The cells that pass:
  - At 2^20: c2-d200, c2-d400, refit-d100 (at the line: −1.90, interval reaching −2.5) and pq64-d50.
  - At 2^21p: c2-d200, c2-d400 and pq64-d50.
- **The loss was the shortlist, not the codebook's training rows.** A refitted pq32 is no better than C2's at the same shortlist (refit-d50 −2.40 against −2.68, within the interval). OPQ is worse on top 0.1%. What helps is finding more of the exact 15: a longer shortlist or a finer code. R0.1% against exact falls steadily as the share found rises.
- **B15 and B2000 recover with the lookup.** At 2^20, d50's B15 gap to exact (−2.6) shrinks to −0.8 with c2-d200 or pq64-d50, and to −0.4 with d400.
- **The cheapest cell depends on which cost counts:**
  - **pq64-d50** keeps the 77 KB fetch per query and is best on R0.1% (−1.39). It adds 33.6 MB to the client file at 2^20 (80.5 against 46.9 MB).
  - **c2-d200** keeps H2's 46.9 MB file and fetches 307 KB per query.
  - **Recommendation: pq64-d50 at 2^20.** The download is paid once and the fetch on every query; it is also the best cell here.

## The same cells at 4M on E3's 262K centroids (F2's cell)

F2's cell is E3's 262K centroids at UC_W2048_D3 positions, exact references, and the R1 instrument at 4M.

| Cell | Exact 15 found | vs F2's d50: top 0.1% / B15 / R0.1% | vs exact lookup: top 0.1% / B15 / R0.1% |
| --- | ---: | --- | --- |
| pq64-d50 | 87.4% | −0.2 / +0.7 / +0.6 | +0.1 / −0.2 / 0.0 |
| c2-d400 | 95.7% | −0.1 / +0.9 / +0.7 | +0.1 / 0.0 / +0.2 |

Neither undoes F2's pass. Both equal the exact lookup within 0.2 points, and both are slightly better than F2's d50 on B15 and R0.1%. The pq64 codebook was fitted on population rows, which include the 4M references (not the queries), as T1's was.

## Resources

- **CPU:** about 6 core-hours (shortlists 16 min; 16 scores at 69.7M, about 5 min each at 4 parallel; the 4M check).
- **GPU:** none; the 4,096-query shortlists ran on the CPU.
- **Storage:** under 0.5 GiB (codebooks, shortlists, query positions, per-query files).
