# K1: the chained builds adopted, and one sealed confirmation on MiniLM

**Why.** G10 recommended the chain fine-18-15 as the working build on both spaces, and the sealed confirmation had been open since G7. The owner approved both on November 17.

## The working builds

J1 had already written the chain layers, so adoption recomputed nothing for the populations. Each build now has a record and a client folder whose positions are the chain's finest-level positions.

| Build | Rows | Chain | Client file | Fetched per query | Record |
| --- | ---: | --- | ---: | ---: | --- |
| `minilm-84m` | 84,674,573 | c21-18-15, N6 network at the top | 92.7 MB (pq32 codes, positions, codebook) | 38.4 KB | `gsv:/data2/latent-basemap-research/ruler-20261109/k/builds/minilm-84m/build.json` |
| `monet-69m` | 69,722,800 | c20-18-15, N6 network at the top | 80.5 MB (pq64 codes, I1's named lookup) | 76.8 KB | `gsv:/data2/latent-basemap-research/ruler-20261109/k/builds/monet-69m/build.json` |

- Codes, codebooks and float16 vectors are the existing files (linked); only `positions.f32` is new. MONET's pq64 codes were encoded from I1's codebook.
- The flat layers they replace are named in each record and were not deleted.
- Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/k_builds.py`.

## The sealed confirmation (MiniLM)

**Procedure.**
- **Frozen first.** `k/confirm/manifest.json` holds SHA-256 of the population, the d2-to-global map, the pq32 index, the three sets of centroid positions (flat 2^21, flat 2^18, chain), the four layers (network, flat 2^21, flat 2^18, chain), both centroid files, the N6 model, and the scoring script. Every file that was in G7's frozen manifest matched it.
- **One self-contained script** (`experiments/ruler_20261109/confirm.py`): gather the role's vectors, one exact float32 GPU pass for each query's true top 0.1% (84,674 rows), exact and d50 lookups at both counts, query placement, and an exact GPU search for each query's nearest 84,674 rows on each map.
- **Proven on development queries before the sealed run.** It reproduces J1's wider score to 0.1 point on all four maps at every depth, and T1's B15 on all queries (0.3 / 10.3 / 4.2 / 10.0).
- **Then run once on `test_queries`** (roles-v5), opened at 4:55 PM EST on November 17 (`k/confirm/test/OPENED`). The script refuses a second run.
- **Lines set in advance** (outside group): G7's two (d50 beats the network at 15 with a paired interval above zero; d50 keeps 95% of the exact gain) and J1's three (chain within 1.5 of flat 2^21 at 15 and on B15; within 5 of flat 2^18 at 100 and 400; not below either flat file at 2,000).

**Result.** Share of a query's k nearest map rows in its true top 0.1%, outside group (2,890 development, 2,900 sealed):

| Map | Queries | 15 | 100 | 400 | 2,000 | 10,000 | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| network | development | 41.3 | 41.0 | 40.5 | 39.2 | 35.9 | 0.3 |
| | **sealed** | 42.4 | 42.1 | 41.8 | 40.4 | 36.7 | 0.3 |
| flat 2^21, d50 | development | 97.1 | 68.2 | 45.7 | 37.8 | 32.4 | 9.8 |
| | **sealed** | 97.3 | 69.6 | 47.3 | 39.1 | 33.3 | 9.8 |
| flat 2^18, d50 | development | 93.6 | 92.6 | 80.9 | 45.6 | 33.9 | 4.1 |
| | **sealed** | 93.7 | 92.9 | 81.0 | 46.3 | 34.4 | 4.1 |
| chain, d50 | development | 97.5 | 88.9 | 76.6 | 57.6 | 33.6 | 9.4 |
| | **sealed** | 97.5 | 89.4 | 77.6 | 58.8 | 34.4 | 9.4 |

Paired, sealed, outside group (mean and 95% bootstrap interval):

| Line | Sealed | Development | Holds |
| --- | --- | --- | --- |
| flat 2^21 d50 − network at 15 | +54.9 (53.8, 55.9) | +55.8 (54.7, 56.9) | yes |
| share of the exact gain kept by d50 | 99.8% | 99.9% | yes |
| chain − flat 2^21 at 15 | +0.2 (0.0, 0.4) | +0.3 | yes |
| chain − flat 2^21 on B15 | −0.4 (−0.7, −0.1) | −0.4 | yes |
| chain − flat 2^18 at 100 / 400 | −3.5 / −3.5 | −3.7 / −4.3 | yes |
| chain − flat 2^21 / flat 2^18 at 2,000 | +19.7 / +12.6 | +19.8 / +12.1 | yes |

- **All five lines hold.** Sealed and development scores differ by at most 1.6 points in any cell.
- **Inside group** (1,196 sealed queries whose rows are among D2's 100M): the chain scores 97.3 / 88.6 / 76.1 / 55.6, slightly under the outside group, as on development.
- **Not a ruler measure.** The script also reports the share of the true top 0.1% found within the nearest 0.1% on the map (16 to 21%). This is stricter than the ruler's R0.1% and is not comparable with T1's table. R1% and B2000 were not part of the confirmation.
- **Scope.** MiniLM only. MONET and OpenAlex have no prepared sealed procedure, and nothing sealed was opened there.
- The sealed queries are now spent for this design. Any later change to the MiniLM build is selected on development queries with these test queries no longer clean for it.

**Cost.** GPU about 20 minutes (two runs of about 10: truth 2 minutes, lookups, five map searches). CPU about 1 core-hour. Storage 4 GiB (true-top ids, per-map scores).

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/k/confirm/` (`manifest.json`, `dev/result.json`, `test/result.json`, logs).
