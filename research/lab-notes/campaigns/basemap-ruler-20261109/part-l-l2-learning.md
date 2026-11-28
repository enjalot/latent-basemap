# Part L, L2: the recipe with no network, on fresh spaces

**Why.** Every result so far is on OpenAlex, MONET and MiniLM web text. L2 runs one frozen recipe on embeddings the ruler had never used, with no tuning, to see whether it holds there.

**Run.** Ran 2026-11-18 4:18 PM to 2026-11-19 4:10 AM Eastern, with two stops:
- **4:27 to 4:42 PM.** The fail-closed GPU wait blocked a step on its own cached memory. Fixed in latent-basemap `652a756`.
- **6:06 to 6:18 PM.** The jina30m search reached 480 MiB free and the lane was stopped under the run's stop rule. Torch is now capped at 26 GiB per process (`51943f8`), and `knn` uploads its matrix once. A probe under the lease ran the same search on 6M rows and peaked at 20.2 GB used; an over-allocation stopped with an ordinary out-of-memory error with 4.9 GiB free.
- Each relaunch skipped finished steps. No step failed after that, and no recipe value changed.

Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/l2fresh.py`, lane `l_gpu2.sh`. Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/l/l2/<space>/` (58 GiB), yardsticks `l/l1/yard/fresh-*`.

**The recipe** (`l/l2/recipe.json`, frozen 2026-11-18 12:08 AM Eastern, before any fresh vector was read):
- **Levels:** spherical e-means, 3 epochs, at 2^15, 2^18 and 2^round(log2(rows / 40)).
- **Top:** cuML UMAP of the 2^15 centroids, seed 0. L1 named no network-free top, which `part-l-l1-learning.md` confirms.
- **Chain:** 15 parents, radius 0.45.
- **Points:** exact top 15 at the finest level, `micro_source10`.
- **Lookup:** pq32 with a 50 shortlist and float16 rerank; pq64 if pq32 finds under 80% of the exact 15 on 2,000 check rows.

## Spaces and roles

Each space holds out 4,096 development queries and 2,000 lookup-check rows, drawn uniformly. The population drops every row whose bytes equal a query's or whose cosine to a query exceeds 0.999. Nothing sealed exists or was created. Manifests: `l/l2/<space>/roles.json`.

| Space | Model, dim | Rows | Removed as near-duplicates of a query | Population | Finest | Lookup (exact 15 found on check rows) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `fineweb-edu-sample-10BT-chunked-500-jina-v5-nano` | jina v5 nano, 768, float16 | 25,959,540 | 8,948 (8,839 exact bytes) | 25,944,496 | 2^19 | pq32 (82.4%) |
| `jina30m-multilingual-v1` (23 language sets) | jina v5 nano, 768, float16 | 30,000,000 | 53 (28 exact) | 29,993,851 | 2^20 | pq64 (pq32 75.1%, pq64 94.4%) |
| `wikipedia-en-chunked-120-all-MiniLM-L6-v2` | MiniLM, 384, float16 | 41,969,857 (whole set; the plan said about 20M) | 6 | 41,963,755 | 2^20 | pq32 (80.8%) |
| `laion2b-en-clip768v2-sisap` | | | | | | **not run** (not in the lane) |

Checks: fineweb-jina and wiki-minilm are complete in `datacat status` (99/99 and 41/41 shards, 100% embedded). datacat lists jina30m as "non-conforming layout"; its 46.08 GB is exactly 30M × 768 × 2 bytes, matching L0's 310 files.

## Scores

The wider score is the share of a query's k nearest map rows that are in its true top 0.1%. The shares are the strict ones: the true top 0.1% (or 1%) found within the map's nearest 0.1% (or 1%). 4,096 queries per space.

| Space | Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fineweb-jina | **recipe** | 99.05 | 94.00 | 82.34 | 54.35 | 31.40 | 20.79 | 23.39 | 17.24 |
| | network-topped chain | 99.00 | 93.93 | 82.29 | 57.14 | 35.21 | 23.40 | 25.55 | 16.96 |
| | recipe − network (95% interval) | +0.05 ± 0.08 | +0.07 ± 0.16 | +0.05 ± 0.19 | **−2.79 ± 0.42** | −3.80 ± 0.33 | −2.61 ± 0.22 | −2.16 ± 0.22 | +0.29 ± 0.27 |
| jina30m | **recipe** | 98.87 | 91.16 | 76.55 | 49.91 | 27.58 | 17.46 | 22.84 | 19.00 |
| | network-topped chain | 98.88 | 91.09 | 76.34 | 50.80 | 29.77 | 19.22 | 24.05 | 18.98 |
| | recipe − network (95% interval) | −0.00 ± 0.08 | +0.08 ± 0.17 | +0.22 ± 0.21 | −0.89 ± 0.37 | −2.19 ± 0.32 | −1.75 ± 0.20 | −1.21 ± 0.24 | +0.02 ± 0.22 |
| wiki-minilm | **recipe** | 95.87 | 85.60 | 66.62 | 43.41 | 22.71 | 13.28 | 18.86 | 13.43 |
| | network-topped chain | not run (the plan runs it on spaces 1 and 2 only) | | | | | | | |

**Pass line:** within 2 points of the network-topped chain at 15, 100, 400 and 2,000 neighbors (where run), and at least 90 at 15.

| Space | Within 2 of the network chain | At least 90 at 15 | Result |
| --- | --- | --- | --- |
| fineweb-jina | no: −2.79 ± 0.42 at 2,000 (whole interval past −2); equal at 15 to 400 | 99.05 | **fail at 2,000** |
| jina30m | yes (worst −0.89 at 2,000) | 98.87 | **pass** |
| wiki-minilm | no reference by design | 95.87 | **pass** on the line that applies |

**Which stage broke on fineweb-jina:** the top. Both maps share every level, chain step, placement and lookup, and differ only in what positions the 2^15 centroids (cuML UMAP against the T2 network). They are equal to 400 neighbors and part at 2,000 and beyond. This is L1's finding again: the far range is the network's. No tuning was done on the space. It is one seed; Q24 (seeds of the whole recipe) was not run.

**By language (jina30m, recipe, 84 to 732 queries each):**
- **15 neighbors:** 95.7 (Mandarin) to 99.6 (Dutch, Turkish).
- **400 neighbors:** 69.1 (Japanese) to 81.8 (Indonesian).
- **2,000 neighbors:** 44.4 (Russian) to 58.2 (Greek).
- **The three English sets:** 98.5 to 99.3 at 15, 48.4 to 51.9 at 2,000.

Per-language tables for both maps are in `l/l2/jina30m/score-*.json`.

## The yardstick on the fresh spaces (4M uniform sample, two cuML UMAP runs)

Same method as L1: the sample is scored against its own exact truth, at k scaled to the same share of the collection. Each fit held about 14 GB, the same as MONET 4M (same rows, same or smaller dimension).

| Space | Positions | 15 | 100 | 400 | 2,000 | 10,000 (scaled) | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fineweb-jina | recipe | 99.1 | 94.0 | 82.3 | 54.6 | 31.4 | 20.7 | 23.2 | 26.7 |
| | network chain | 99.1 | 94.0 | 82.3 | 57.3 | 35.1 | 23.5 | 25.7 | 26.7 |
| | fresh UMAP of the sample | 48.8 | 45.5 | 41.3 | 34.0 | 24.1 | 17.3 | 23.2 | 9.6 |
| jina30m | recipe | 97.8 | 90.7 | 75.9 | 49.9 | 27.9 | 17.9 | 22.8 | 21.4 |
| | network chain | 97.8 | 90.8 | 75.7 | 50.6 | 29.9 | 19.7 | 24.2 | 21.3 |
| | fresh UMAP of the sample | 36.5 | 35.1 | 32.7 | 28.4 | 21.7 | 15.9 | 23.5 | 5.5 |
| wiki-minilm | recipe | 95.3 | 84.6 | 67.4 | 44.3 | 23.4 | 13.8 | 19.2 | 17.8 |
| | fresh UMAP of the sample | 27.6 | 26.8 | 25.9 | 23.6 | 19.3 | 13.7 | 22.2 | 3.3 |

As on the old spaces, a fresh 3D UMAP of a sample is far below the recipe from 15 to 2,000 neighbors and still below it at 10,000.

## Build cost

| Space | Roles + truth | e-means (2^15 / 2^18 / finest) | Top-15 search + lookup | Top | Placement (12 processes) | Total | Per million rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fineweb-jina | 149 s | 171 / 203 / 392 s | 693 s | 0.5 s | 572 s | 36 min | 84 s (62 s GPU) |
| jina30m | 569 s | 208 / 236 / 891 s | 1,974 s | 0.4 s | 679 s | 76 min | 152 s (129 s GPU) |
| wiki-minilm | 219 s | 509 / 176 / 668 s | 1,452 s | 0.4 s | 430 s | 58 min | 82 s (72 s GPU) |

- Scores: 176 to 253 s each.
- Network reference: an exact 15-NN graph of 6M rows (2,169 s GPU), then T2's fit (10,803 s and 10,377 s), about 3.6 GPU-hours per space against 0.6 to 1.1 hours for the whole recipe build.
- The wiki-minilm e-means at 2^15 was slow (509 s, GPU at about 15%). The process ran at one core: the single-threaded block feeder is the limit on 42M short rows, not the disk (reads were from page cache).
- The network fits slowed from 63 to about 50 updates per second between 10:25 and 11:00 PM Eastern, while other sessions' CPU jobs ran (load average 21).
- L2 GPU-stage time, wall of the GPU lane including failures and stops: 11.65 h (`l/gpu-ledger.md`).

## For G11

- **The recipe is ready to be written up** for the near range (15 to 400 neighbors). It equals the network chain on both spaces where the chain was run, is at least 95.9 at 15 on all three, and needs no trained network.
- **It is not ready for the far range.** It fails fineweb-jina at 2,000 (−2.8). On jina30m it is −0.9 at 2,000 and −2.2 at 10,000.
- **The honest claim is "network-free to 400 neighbors on three fresh spaces".** For 2,000 and beyond, a 25-minute centroid network (L1's `net-c100`) is the candidate top. It was not tried on the fresh spaces, because the recipe was frozen.
- **Not run:** LAION (space 4), seeds of the recipe (Q24), the network reference on wiki-minilm (not in the plan).
