# Centroid trainers compared: Lance k-means, e-means, and the hierarchy between them

**Plan:** `latent-labs/guides/plan-centroid-trainers-benchmark-20261121.md` (amended the same day from the owner's review, `guides/review-centroid-trainers-benchmark-20261121.md`). **Run:** 2026-11-21 8:54 AM to 2026-11-22 12:36 PM (Eastern), on gsv beside the paused Q25 run. Timed runs: 2026-11-21 9:10 AM to 2026-11-22 1:20 AM Eastern (last timed run finished 06:20:04 UTC). **Code:** `gsv:~/code/latent-basemap/experiments/centroid_trainers_20261121/`. **Outputs:** `gsv:/data2/latent-basemap-research/centroid-trainers-20261121/` (`timing2.jsonl` every timed run; `cents/<space>/k<k>/<arm>.s<seed>/` centroids, `train.json`, `eval2.json`; `search/`, `maps/`, `diag/`, `tables.md`, `summary.json`). **Process log:** `logs/process/2026-11-21_centroid-trainers.md`.

## The answer

1. **Fastest at equal quantization error on the CPU: Lance's tree with refinement (L-hr) and our two-level e-means (O-emp) are about level at L-hr's quality; above it only e-means gets there, and O-emp is the cheap way.** Lance's tree without refinement (L-h) is the fastest trainer of all at its own quality (6.9 s for 32,768 centroids on Wikipedia, 22.7 s on MONET, 3.0 s on the 128-d space), but every other trainer is better than it, so there is no equal-quality race at that point. Wikipedia, 32,768: L-hr reaches a mean cosine of 0.6382 in 49 s and O-emp passes it between 1 and 2 epochs (0.6353 at 36 s, 0.6399 at 58 s), about level; L-hr with 5 refinement passes (0.6407, 114 s) is matched by O-emp at 3 epochs (0.6409, 81 s), 1.4 times faster. 128-d, 32,768: L-hr 0.8700 in 15.0 s against O-emp 1 epoch 0.8697 in 13.7 s (1.1 times). MONET (768-d): L-hr cannot reach O-emp's quality at any refinement count, because its refinement lowers quality there (next point); O-emp at 1 epoch (0.8064, 71 s) is above every Lance setting. Flat e-means on the CPU gives the best error (Wikipedia 0.6423 after one epoch of F-em) but at 410 s, 5 times O-emp's default; the GPU arm (O-gpu, 3 epochs, 0.6470) beats every CPU arm in 10 s (Wikipedia) and 21 s (MONET).
2. **Lance's refinement assigns rows approximately, and on MONET that makes it worse than no refinement.** Whenever centroids x dimension is at least 10^6, Lance's k-means (refinement and flat Lloyd included) assigns rows by an HNSW search over the centroids at ef 15, the same switch as its index build. On Wikipedia refinement still helps (0.6327 to 0.6382 at 32,768); on MONET it lowers the cosine (0.8024 to 0.7892 at 32,768, 0.8180 to 0.8091 at 65,536), leaves 2,028 to 4,522 duplicated centroids per run and partitions up to 64 times the mean size. With the approximate assignment switched off (`LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled`, measured at 4,096) refinement does what it should: MONET 0.7258 to 0.7389 (above O-emp's 0.7373), no duplicates, at 4.5 times L-hr's time; flat Lloyd goes from 0.7134 to 0.7486, near F-em's 0.7507, at 6 times the time.
3. **At 262,144 in float16 (the whole-corpus regime), Lance's refinement on MONET returned 181,861 of 262,144 centroids as all zeros** (a repeat: 145,409), and Lance's float16 training is about 12 times slower than its float32 here (MONET 65,536 L-h: 585 s in float16, 48.8 s in float32). Wikipedia (384-d) and the 128-d space (float32) survived refinement at 262,144, with 112 and 3,104 duplicated centroids. L-h without refinement had no zero or duplicated centroid anywhere. Evidence and the code reading in `diag/zero-centroids.md`; open Lance PR #11285 describes the same float16 failure ("can still produce invalid or zero centroids"), but a synthetic float16 test of exact Lloyd with clusters above 65,504 rows did not reproduce it, so the trigger needs the approximate assignment at this size. Not reproduced in isolation.
4. **The trainer moves partition recall by 3 to 10 points, search recall through Lance's index by 1 to 4 points, and the map by 1 to 5 points.** Partition recall with no quantizer (Wikipedia 32,768, share of the true 10 inside the 16 nearest partitions): L-h 0.750, L-hr 0.771, O-emp 0.799, F-em 0.809, O-gpu 0.823; at 262,144: L-h 0.645, O-gpu 0.786. Through Lance's IVF_PQ (limit 10, refine 20, nprobes 16), against L-hr: O-gpu +4.0 points, F-em +2.8, O-emp +2.3 (each rescaled to member means), L-em +2.0, L-h -1.5 on Wikipedia; on MONET all within +-1.1. **The spherical arms must be rescaled to their members' mean before going into Lance**: as returned (unit length) they lose 2 to 3 points at nprobes 16 and 7 to 8 at 64 on Wikipedia, because Lance's PQ encodes residuals from the centroid. The first version's `limit(100)` column (2,000 rows reranked) narrows every gap. Map, I1 at 32,768 (three UMAP seeds): O-gpu +3.1 / +3.5 / +3.8 points at 15 / 100 / 400 neighbors over L-hr on Wikipedia (MONET +1.6 / +2.0 / +1.2), O-emp +1.4 / +1.7 / +1.9 (MONET +1.4 / +1.5 / +0.8), L-h -1.5 / -1.7 / -1.9 (MONET +0.4, since L-hr is damaged there); the coarser sets are ahead by 1 to 2 points at 2,000 to 10,000. **On the passing recipe (N1x) the better top-level trainer still shows**: O-gpu against L-hr +1.6 / +3.0 / +4.6 at 15 / 100 / 400 on Wikipedia, +0.2 / +1.1 / +1.1 on MONET, both lower at 10,000 (-1.7, -1.4); containers hold 2 points more of a query's true 15 on Wikipedia (70.4 against 68.3) and 1 on MONET.
5. **Against LanceDB's post** (their hierarchical e-means 11 to 24 times faster than their hierarchical k-means at 128-d, 4 to 5 times at 1,024-d, quality not reported): at equal quality we see 1.0 to 1.4 times on the 384-d and 128-d spaces, and on 768-d MONET a quality Lance's (approximate) refinement never reaches. **Neither of our e-means arms is the post's trainer**: O-emp is two levels (about sqrt(k) coarse cells, then e-means inside each), and the pull request's L-em is flat; no hierarchical e-means was public in lance-format/lance at the start or at the end of this run (checked 2026-11-21 13:57 and 2026-11-22 07:32 UTC). Lance's own tree is already cheap: 16 centroids per node, trained on at most 8,192 rows, so a row costs about 16 distance computations per level. A speedup of 4 to 24 times at equal work is plausible against a slower k-means baseline (for example flat Lloyd: L-flat at 4,096 took 12 to 240 times L-h's time, 11.6x on Wikipedia, 24x on MONET, 237x at 128-d), not against this tree.
6. **The PR's native e-means (L-em) matches FAISS's Euclidean e-means in quality and is 3.3 to 4 times slower at 32,768 on 384-d and 768-d** (Wikipedia 1 epoch: 1,335 s against 399 s, same error 0.6415 / 0.6417; MONET 2,975 s against 753 s), level at 128-d (161 s against 173 s) and faster at 4,096 (35.6 s against 41.8 s on Wikipedia): Lance's brute-force L2 kernel is competitive at small k x d and loses to BLAS at large. The PR built, passed its own 14 Rust and 13 Python e-means tests, and behaved as described (Euclidean, member-mean centroids, FAISS 1.16 recipes; no zero or duplicated centroid in any run).
7. **Dimension.** The 128-d space (MONET's first 128 PCA components) does not let k-means stop early: Lance's tree nodes ran 26 Lloyd iterations on average at 32,768 there against 19 on Wikipedia and 25 on MONET (many hit the cap of 50 at 4,096). Hierarchy costs least at 128-d and most at 768-d (L-h's gap to O-gpu at 32,768: 0.009 at 128-d, 0.014 on Wikipedia, 0.011 on MONET); flat e-means' cost grows with dimension (F-em 1 epoch at 32,768: 180 s at 128-d, 410 s at 384-d, 774 s at 768-d) while the tree's barely does; and the HNSW-assignment damage is a 768-d effect (MONET) not seen at 384-d or 128-d.

## Arms as they ran

| Arm | What ran | Balance penalty | Seeded | Objective | Input | Lance build |
| --- | --- | --- | --- | --- | --- | --- |
| L-h (`lh`) | lance-index `train_kmeans`, IVF build parameters, 16-way tree, no refinement | 1.0 (the IVF path's) | yes | L2 on unit rows | float32; float16 at 262,144 | PR #11300 head `0ff3c113` (base `30e038a0`, 15.0.0-beta.25) |
| L-h-b0, L-hr-b0 | the same, penalty 0 | 0 | yes | | | |
| L-h release (`lhrel`) | pylance 14.0.3 `lance.util.KMeans(k, 'l2', max_iters=50).fit` | 0 | **no** (OS randomness) | | float32 | 14.0.3 |
| L-hr (`lhr`, sweep `lhr-r1`, `lhr-r5`) | L-h plus `refine_iters` 2 (sweep 1, 5) | 1.0 | yes | | | PR head |
| L-flat (`lflat`) | hierarchy off, Lloyd, max 50 iterations; 4,096 only | 1.0 | yes | | float32 | PR head |
| `-x` controls | the same with `LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled` (exact assignment inside k-means) | | | | | |
| L-em (`lem`) | the pull request's native e-means, FAISS 1.16 recipes, default 5 epochs | 0 | yes | Euclidean e-means on unit rows (returns member means) | float32 | PR head |
| F-em (`fem`) | faiss-cpu 1.16.0 `NumpyEmeans`, automatic recipe, 5 epochs | none | yes | **spherical** | float32 | |
| F-em-l2 (`fem-l2`) | the same, `spherical=False` (L-em's like-for-like partner) | none | yes | Euclidean | float32 | |
| O-emp (`oemp`) | two levels: 2^round(log2 sqrt k) spherical e-means cells fitted on 2,048 rows per cell, exact assignment of every sample row, each cell's share of k (largest remainder) by spherical e-means on its rows; 3 epochs per level | none | yes | spherical | float32; float16 storage at 262,144 with per-cell conversion inside the timed call | |
| O-gpu (`ogpu`) | faiss contrib `Emeans` (torch, RTX 5090), flat, spherical, 3 epochs, streamed from host memory | none | yes | spherical | as O-emp | |

`kmeans.rs` differs between pylance 14.0.3 and the PR's base by 459 lines (including #9964, order-biased hierarchical sampling) and lance-linalg's L2 kernels were rewritten in between; L-h release and L-h-b0 still agree within 0.0003 in quantization error and within 1 to 5% in time (Wikipedia 32,768: 6.92 s and 7.08 s).

Sample: 256 rows per centroid drawn once per centroid count (seed 20261121 + k) from the rows outside a 1,000,000-row held-out set; the same rows, in the same order, for every trainer. 262,144 is the separate whole-corpus regime (every non-held-out row: 156 rows per centroid on Wikipedia, 70 on MONET; float16 on those two). 12 threads for every CPU arm, verified on the process (busy threads median 12 in every valid run). Three seeds where a run is under ten minutes, otherwise one.

## Tables

One table per space and centroid count, from `gsv:/data2/latent-basemap-research/centroid-trainers-20261121/tables.md` (regenerate with `report.py tables`; per-run detail in `summary.json` and `timing2.jsonl`). Columns: training wall time (median over seeds, range), CPU core-seconds, peak anonymous memory of the run's process tree; quantization error on the 1M held-out rows both ways (mean cosine to the nearest unit-normalized centroid; mean squared distance to the nearest centroid as returned, Lance's L2 rule; the second column is only comparable within an objective, since member-mean centroids are shorter); balance under the as-returned L2 assignment of every row (largest partition over the mean, empty partitions, Gini; seed 0); partition recall with no quantizer (share of a query's true 10 in its 16 / 64 nearest partitions, all 4,096 development queries); recall at 10 through a Lance IVF_PQ index built with the centroids (limit 10, refine 20, nprobes 16 / 64, 2,000 queries; "mean" = rescaled to the members' mean); I1 map score at 32,768 (mean of three UMAP seeds). Sweep points (`-e<n>` epochs, `-r<n>` refinement passes) carry quantization error and partition recall only.

### wiki, 4,096 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lhrel | 3 | 1.17 (1.14 to 1.21) | 14 | 3.4 | 0.5815 | 0.6572 | 2.3, 0, 0.153 | 0.868 / 0.958 |  |  |
| lh | 3 | 1.11 (1.11 to 1.12) | 13 | 4.5 | 0.5813 | 0.6574 | 3.9, 0, 0.151 | 0.865 / 0.958 |  | 73.7 / 71.7 / 68.8 / 54.4 / 31.1 (3; spread at 15 0.4) |
| lh-b0 | 3 | 1.13 (1.12 to 1.15) | 13 | 4.6 | 0.5813 | 0.6574 | 2.3, 0, 0.153 | 0.866 / 0.957 |  |  |
| lh-x | 3 | 1.11 (1.10 to 1.13) | 13 | 4.6 | 0.5813 | 0.6574 | 3.9, 0, 0.151 | 0.865 / 0.958 |  |  |
| lhr | 3 | 2.95 (2.92 to 2.99) | 35 | 4.5 | 0.5865 | 0.6513 | 3.8, 0, 0.147 | 0.874 / 0.962 |  | 75.2 / 73.4 / 70.7 / 55.1 / 29.8 (3; spread at 15 0.6) |
| lhr-b0 | 3 | 3.01 (2.96 to 3.03) | 35 | 4.5 | 0.5865 | 0.6513 | 2.7, 0, 0.148 | 0.875 / 0.962 |  |  |
| lhr-x | 3 | 12.21 (12.15 to 12.21) | 146 | 4.6 | 0.5868 | 0.6510 | 3.9, 0, 0.146 | 0.875 / 0.963 |  |  |
| lhr-r1 | 3 | 2.09 (2.05 to 2.11) | 25 | 4.5 | 0.5850 | 0.6530 |  | 0.872 / 0.961 |  |  |
| lhr-r5 | 3 | 6.05 (5.92 to 6.12) | 71 | 4.5 | 0.5884 | 0.6491 |  | 0.878 / 0.964 |  |  |
| lflat | 3 | 12.89 (10.69 to 16.12) | 150 | 4.5 | 0.5896 | 0.6480 | 2.9, 0, 0.198 | 0.884 / 0.964 |  |  |
| lflat-x | 3 | 158.89 (153.36 to 163.63) | 1901 | 4.6 | 0.5912 | 0.6461 | 3.6, 0, 0.193 | 0.886 / 0.966 |  |  |
| lem | 3 | 35.62 (35.56 to 35.74) | 396 | 4.6 | 0.5928 | 0.6441 | 3.5, 0, 0.209 | 0.896 / 0.970 |  |  |
| lem-e1 | 3 | 7.84 (7.78 to 7.97) | 85 | 4.6 | 0.5866 | 0.6514 |  | 0.883 / 0.965 |  |  |
| lem-e2 | 3 | 14.70 (14.33 to 14.72) | 162 | 4.5 | 0.5911 | 0.6460 |  | 0.893 / 0.968 |  |  |
| lem-e3 | 3 | 21.33 (21.14 to 21.45) | 236 | 4.5 | 0.5919 | 0.6452 |  | 0.895 / 0.970 |  |  |
| fem | 3 | 43.22 (42.70 to 43.27) | 392 | 3.8 | 0.5929 | 0.8141 | 4.3, 0, 0.217 | 0.901 / 0.971 |  |  |
| fem-e1 | 3 | 8.69 (8.67 to 9.21) | 78 | 3.8 | 0.5872 | 0.8256 |  | 0.892 / 0.969 |  | 77.1 / 75.5 / 72.9 / 56.8 / 29.7 (3; spread at 15 0.3) |
| fem-e2 | 3 | 17.18 (17.07 to 17.82) | 155 | 3.8 | 0.5912 | 0.8176 |  | 0.896 / 0.970 |  |  |
| fem-e3 | 3 | 25.16 (24.99 to 25.29) | 226 | 3.8 | 0.5919 | 0.8161 |  | 0.900 / 0.970 |  |  |
| fem-l2 | 3 | 41.80 (41.55 to 42.10) | 375 | 3.8 | 0.5928 | 0.6440 | 2.9, 0, 0.211 | 0.893 / 0.969 |  |  |
| oemp | 3 | 10.39 (10.18 to 10.53) | 110 | 3.8 | 0.5869 | 0.8263 | 3.5, 0, 0.202 | 0.890 / 0.965 |  | 76.6 / 75.0 / 72.5 / 55.1 / 28.2 (3; spread at 15 0.3) |
| oemp-e1 | 3 | 4.26 (4.20 to 4.30) | 43 | 3.8 | 0.5817 | 0.8367 |  | 0.878 / 0.962 |  |  |
| oemp-e2 | 3 | 7.21 (7.17 to 7.32) | 75 | 3.8 | 0.5859 | 0.8283 |  | 0.887 / 0.966 |  |  |
| oemp-e5 | 3 | 15.73 (15.69 to 16.04) | 165 | 3.8 | 0.5874 | 0.8251 |  | 0.889 / 0.966 |  |  |
| ogpu | 3 | 1.71 (1.70 to 1.90) |  | 3.8 | 0.5920 | 0.8160 | 3.3, 0, 0.221 | 0.898 / 0.970 |  | 78.3 / 76.8 / 74.5 / 56.9 / 28.6 (3; spread at 15 0.2) |

### wiki, 32,768 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lhrel | 3 | 6.92 (6.77 to 7.07) | 82 | 14.3 | 0.6327 | 0.5946 | 5.0, 0, 0.176 | 0.751 / 0.882 |  |  |
| lh | 3 | 6.94 (6.92 to 7.19) | 82 | 15.1 | 0.6327 | 0.5946 | 3.9, 0, 0.174 | 0.750 / 0.878 | 0.718 / 0.815 | 73.7 / 71.7 / 68.8 / 54.4 / 31.1 (3; spread at 15 0.4) |
| lh-b0 | 3 | 7.08 (7.07 to 7.10) | 84 | 15.1 | 0.6328 | 0.5945 | 3.2, 0, 0.176 | 0.748 / 0.879 |  |  |
| lhr | 3 | 48.59 (47.68 to 53.98) | 572 | 15.1 | 0.6382 | 0.5876 | 3.3, 15, 0.171 | 0.771 / 0.890 | 0.733 / 0.821 | 75.2 / 73.4 / 70.7 / 55.1 / 29.8 (3; spread at 15 0.6) |
| lhr-b0 | 3 | 48.93 (48.54 to 48.96) | 581 | 15.1 | 0.6380 | 0.5879 | 3.6, 0, 0.178 | 0.767 / 0.892 |  |  |
| lhr-r1 | 3 | 26.94 (26.89 to 26.99) | 320 | 15.1 | 0.6365 | 0.5898 |  | 0.766 / 0.887 |  |  |
| lhr-r5 | 3 | 113.60 (113.19 to 113.73) | 1348 | 15.1 | 0.6407 | 0.5845 |  | 0.780 / 0.895 |  |  |
| lem-e1 | 1 | 1335.17 (1335.17 to 1335.17) | 15906 | 15.0 | 0.6415 | 0.5837 | 3.9, 0, 0.242 | 0.796 / 0.908 | 0.753 / 0.831 |  |
| fem-e1 | 1 | 410.22 (410.22 to 410.22) | 4673 | 13.9 | 0.6423 | 0.7153 | 5.4, 4, 0.256 | 0.809 / 0.920 | 0.709 / 0.753 (mean: 0.762 / 0.836) | 77.1 / 75.5 / 72.9 / 56.8 / 29.7 (3; spread at 15 0.3) |
| fem-e3 | 1 | 1232.56 (1232.56 to 1232.56) | 14135 | 14.3 | 0.6470 | 0.7059 |  | 0.828 / 0.927 |  |  |
| fem-l2-e1 | 1 | 398.98 (398.98 to 398.98) | 4554 | 14.3 | 0.6417 | 0.5835 | 4.8, 3, 0.246 | 0.800 / 0.911 | 0.759 / 0.835 |  |
| oemp | 3 | 81.42 (81.03 to 82.57) | 796 | 14.3 | 0.6409 | 0.7182 | 3.8, 0, 0.200 | 0.799 / 0.911 | 0.703 / 0.746 (mean: 0.757 / 0.829) | 76.6 / 75.0 / 72.5 / 55.1 / 28.2 (3; spread at 15 0.3) |
| oemp-e1 | 3 | 36.28 (36.02 to 36.46) | 349 | 14.3 | 0.6353 | 0.7294 |  | 0.777 / 0.899 |  |  |
| oemp-e2 | 3 | 58.49 (58.27 to 59.06) | 585 | 14.2 | 0.6399 | 0.7201 |  | 0.795 / 0.909 |  |  |
| oemp-e5 | 3 | 127.57 (127.05 to 129.19) | 1116 | 14.3 | 0.6415 | 0.7170 |  | 0.802 / 0.912 |  |  |
| ogpu | 3 | 10.45 (10.42 to 10.46) |  | 14.3 | 0.6470 | 0.7060 | 3.9, 0, 0.232 | 0.823 / 0.924 | 0.716 / 0.748 (mean: 0.774 / 0.837) | 78.3 / 76.8 / 74.5 / 56.9 / 28.6 (3; spread at 15 0.2) |

### wiki, 65,536 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lh | 3 | 17.66 (17.30 to 17.72) | 210 | 27.6 | 0.6482 | 0.5746 | 4.7, 0, 0.183 | 0.712 / 0.846 |  | 73.7 / 71.7 / 68.8 / 54.4 / 31.1 (3; spread at 15 0.4) |
| lh-b0 | 3 | 17.63 (17.54 to 17.83) | 209 | 27.1 | 0.6482 | 0.5746 | 4.7, 0, 0.183 | 0.712 / 0.848 |  |  |
| lhr | 3 | 160.85 (158.82 to 163.51) | 1919 | 27.1 | 0.6540 | 0.5672 | 6.6, 26, 0.179 | 0.732 / 0.862 |  | 75.2 / 73.4 / 70.7 / 55.1 / 29.8 (3; spread at 15 0.6) |
| oemp | 3 | 171.67 (171.50 to 172.40) | 1316 | 26.3 | 0.6582 | 0.6835 | 4.9, 0, 0.206 | 0.778 / 0.894 |  | 76.6 / 75.0 / 72.5 / 55.1 / 28.2 (3; spread at 15 0.3) |
| ogpu | 3 | 21.56 (21.54 to 21.58) |  | 26.3 | 0.6645 | 0.6710 | 4.9, 0, 0.237 | 0.808 / 0.912 |  | 78.3 / 76.8 / 74.5 / 56.9 / 28.6 (3; spread at 15 0.2) |

### wiki, 262,144 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lh | 1 | 753.81 (753.81 to 753.81) | 9036 | 33.1 | 0.6768 | 0.5365 | 7.9, 2, 0.219 | 0.645 / 0.785 | 0.635 / 0.755 | 73.7 / 71.7 / 68.8 / 54.4 / 31.1 (3; spread at 15 0.4) |
| lhr | 1 | 2337.66 (2337.66 to 2337.66) | 27998 | 33.1 | 0.6828 | 0.5284 | 13.7, 346, 0.224 | 0.677 / 0.811 | 0.669 / 0.778 | 75.2 / 73.4 / 70.7 / 55.1 / 29.8 (3; spread at 15 0.6) |
| oemp | 3 | 525.74 (521.46 to 533.00) | 3573 | 32.4 | 0.6900 | 0.6200 | 6.0, 0, 0.229 | 0.751 / 0.865 | 0.719 / 0.783 | 76.6 / 75.0 / 72.5 / 55.1 / 28.2 (3; spread at 15 0.3) |
| ogpu | 3 | 173.97 (173.73 to 174.05) |  | 32.3 | 0.6970 | 0.6059 | 6.8, 3, 0.265 | 0.786 / 0.890 | 0.739 / 0.795 | 78.3 / 76.8 / 74.5 / 56.9 / 28.6 (3; spread at 15 0.2) |

### monet, 4,096 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lhrel | 3 | 3.04 (2.86 to 3.04) | 36 | 7.5 | 0.7261 | 0.4565 | 5.8, 0, 0.225 | 0.977 / 0.992 |  |  |
| lh | 3 | 2.99 (2.89 to 3.16) | 35 | 9.0 | 0.7258 | 0.4568 | 4.8, 0, 0.218 | 0.976 / 0.991 |  | 94.7 / 93.8 / 91.7 / 72.2 / 53.0 (3; spread at 15 0.0) |
| lh-b0 | 3 | 2.96 (2.92 to 3.12) | 35 | 9.0 | 0.7258 | 0.4567 | 3.4, 0, 0.221 | 0.976 / 0.992 |  |  |
| lh-x | 3 | 2.92 (2.89 to 3.26) | 34 | 9.0 | 0.7258 | 0.4568 | 4.8, 0, 0.218 | 0.976 / 0.991 |  |  |
| lhr | 3 | 5.89 (5.56 to 5.91) | 69 | 9.0 | 0.7095 | 0.4812 | 9.4, 116, 0.340 | 0.973 / 0.982 |  | 94.3 / 93.4 / 91.3 / 71.3 / 51.1 (3; spread at 15 0.2) |
| lhr-b0 | 3 | 5.79 (5.74 to 5.87) | 68 | 9.0 | 0.7107 | 0.4799 | 11.5, 113, 0.321 | 0.975 / 0.984 |  |  |
| lhr-x | 3 | 26.24 (25.98 to 27.22) | 312 | 8.9 | 0.7389 | 0.4393 | 7.2, 0, 0.210 | 0.984 / 0.996 |  |  |
| lhr-r1 | 3 | 4.28 (4.26 to 4.56) | 50 | 8.9 | 0.7224 | 0.4630 |  | 0.978 / 0.992 |  |  |
| lhr-r5 | 3 | 10.16 (9.74 to 10.20) | 119 | 9.0 | 0.7146 | 0.4745 |  | 0.976 / 0.987 |  |  |
| lflat | 3 | 70.88 (70.10 to 72.06) | 824 | 8.9 | 0.7134 | 0.4756 | 11.5, 103, 0.328 | 0.980 / 0.987 |  |  |
| lflat-x | 3 | 431.60 (382.95 to 434.44) | 5125 | 8.9 | 0.7486 | 0.4267 | 6.4, 0, 0.267 | 0.988 / 0.997 |  |  |
| lem | 3 | 69.12 (69.10 to 69.33) | 761 | 9.0 | 0.7496 | 0.4251 | 11.3, 0, 0.273 | 0.989 / 0.997 |  |  |
| lem-e1 | 3 | 15.16 (15.00 to 15.32) | 164 | 9.0 | 0.7443 | 0.4324 |  | 0.988 / 0.997 |  |  |
| lem-e2 | 3 | 28.03 (27.86 to 28.14) | 307 | 9.0 | 0.7481 | 0.4271 |  | 0.988 / 0.997 |  |  |
| lem-e3 | 3 | 42.03 (41.61 to 42.05) | 462 | 8.9 | 0.7489 | 0.4261 |  | 0.988 / 0.998 |  |  |
| fem | 3 | 80.61 (79.70 to 80.93) | 716 | 7.5 | 0.7507 | 0.4986 | 5.9, 0, 0.292 | 0.992 / 0.999 |  |  |
| fem-e1 | 3 | 16.93 (16.65 to 17.09) | 146 | 7.5 | 0.7460 | 0.5081 |  | 0.991 / 0.999 |  | 95.5 / 95.0 / 92.2 / 70.5 / 50.2 (3; spread at 15 0.2) |
| fem-e2 | 3 | 32.48 (32.16 to 33.00) | 286 | 7.5 | 0.7492 | 0.5015 |  | 0.992 / 0.999 |  |  |
| fem-e3 | 3 | 48.30 (48.07 to 48.63) | 429 | 7.5 | 0.7499 | 0.5002 |  | 0.992 / 0.999 |  |  |
| fem-l2 | 3 | 78.78 (78.09 to 79.44) | 695 | 7.5 | 0.7496 | 0.4251 | 9.9, 0, 0.275 | 0.988 / 0.997 |  |  |
| oemp | 3 | 19.84 (19.58 to 19.85) | 186 | 7.5 | 0.7373 | 0.5255 | 4.6, 0, 0.298 | 0.990 / 0.999 |  | 95.7 / 95.0 / 92.1 / 69.9 / 49.6 (3; spread at 15 0.0) |
| oemp-e1 | 3 | 8.36 (8.33 to 8.56) | 78 | 7.5 | 0.7328 | 0.5345 |  | 0.989 / 0.998 |  |  |
| oemp-e2 | 3 | 14.05 (13.97 to 14.21) | 135 | 7.5 | 0.7369 | 0.5261 |  | 0.990 / 0.999 |  |  |
| oemp-e5 | 3 | 30.93 (30.89 to 30.96) | 263 | 7.5 | 0.7378 | 0.5243 |  | 0.991 / 0.999 |  |  |
| ogpu | 3 | 3.01 (2.98 to 3.03) |  | 7.5 | 0.7498 | 0.5005 | 4.9, 0, 0.297 | 0.992 / 0.999 |  | 95.9 / 95.4 / 92.5 / 69.4 / 49.5 (3; spread at 15 0.1) |

### monet, 32,768 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lhrel | 3 | 23.17 (22.91 to 23.42) | 276 | 28.5 | 0.8023 | 0.3447 | 4.9, 18, 0.221 | 0.953 / 0.985 |  |  |
| lh | 3 | 22.71 (22.27 to 22.85) | 270 | 30.1 | 0.8024 | 0.3447 | 5.7, 19, 0.223 | 0.955 / 0.985 | 0.924 / 0.942 | 94.7 / 93.8 / 91.7 / 72.2 / 53.0 (3; spread at 15 0.0) |
| lh-b0 | 3 | 22.99 (22.95 to 23.55) | 274 | 30.1 | 0.8023 | 0.3448 | 5.4, 14, 0.221 | 0.954 / 0.986 |  |  |
| lhr | 3 | 84.03 (83.86 to 89.21) | 996 | 30.1 | 0.7892 | 0.3664 | 45.6, 2415, 0.367 | 0.958 / 0.986 | 0.928 / 0.944 | 94.3 / 93.4 / 91.3 / 71.3 / 51.1 (3; spread at 15 0.2) |
| lhr-b0 | 3 | 87.81 (85.37 to 89.61) | 1036 | 30.1 | 0.7894 | 0.3659 | 40.5, 3105, 0.400 | 0.957 / 0.987 |  |  |
| lhr-r1 | 3 | 56.49 (55.87 to 58.44) | 671 | 30.1 | 0.8026 | 0.3450 |  | 0.960 / 0.989 |  |  |
| lhr-r5 | 3 | 187.77 (172.05 to 189.25) | 2197 | 30.1 | 0.7940 | 0.3585 |  | 0.959 / 0.987 |  |  |
| lem-e1 | 1 | 2975.20 (2975.20 to 2975.20) | 35454 | 30.1 | 0.8102 | 0.3334 | 5.9, 9, 0.268 | 0.969 / 0.993 | 0.937 / 0.947 |  |
| fem-e1 | 1 | 774.44 (774.44 to 774.44) | 8798 | 28.5 | 0.8101 | 0.3798 | 7.9, 42, 0.304 | 0.974 / 0.995 | 0.921 / 0.925 (mean: 0.939 / 0.948) | 95.5 / 95.0 / 92.2 / 70.5 / 50.2 (3; spread at 15 0.2) |
| fem-e3 | 1 | 2340.11 (2340.11 to 2340.11) | 26812 | 28.5 | 0.8129 | 0.3743 |  | 0.976 / 0.996 |  |  |
| fem-l2-e1 | 1 | 752.97 (752.97 to 752.97) | 8581 | 28.5 | 0.8099 | 0.3337 | 6.2, 20, 0.271 | 0.968 / 0.993 | 0.935 / 0.945 |  |
| oemp | 3 | 161.44 (160.38 to 161.88) | 1185 | 28.5 | 0.8092 | 0.3815 | 6.4, 1, 0.311 | 0.975 / 0.995 | 0.917 / 0.921 (mean: 0.938 / 0.948) | 95.7 / 95.0 / 92.1 / 69.9 / 49.6 (3; spread at 15 0.0) |
| oemp-e1 | 3 | 70.55 (69.87 to 71.55) | 628 | 28.5 | 0.8064 | 0.3872 |  | 0.971 / 0.994 |  |  |
| oemp-e2 | 3 | 114.80 (114.72 to 115.47) | 957 | 28.5 | 0.8087 | 0.3826 |  | 0.975 / 0.994 |  |  |
| oemp-e5 | 3 | 250.03 (249.53 to 251.15) | 1530 | 28.5 | 0.8096 | 0.3808 |  | 0.974 / 0.994 |  |  |
| ogpu | 3 | 20.70 (20.59 to 20.77) |  | 28.5 | 0.8129 | 0.3742 | 7.0, 0, 0.302 | 0.975 / 0.995 | 0.920 / 0.924 (mean: 0.937 / 0.947) | 95.9 / 95.4 / 92.5 / 69.4 / 49.5 (3; spread at 15 0.1) |

### monet, 65,536 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lh | 3 | 48.79 (48.49 to 49.47) | 582 | 54.1 | 0.8180 | 0.3203 | 4.9, 45, 0.215 | 0.942 / 0.982 |  | 94.7 / 93.8 / 91.7 / 72.2 / 53.0 (3; spread at 15 0.0) |
| lh-b0 | 3 | 49.00 (48.27 to 50.91) | 585 | 54.1 | 0.8180 | 0.3203 | 4.9, 39, 0.218 | 0.943 / 0.982 |  |  |
| lhr | 3 | 229.67 (228.33 to 238.80) | 2716 | 54.1 | 0.8091 | 0.3355 | 64.2, 4592, 0.364 | 0.947 / 0.984 |  | 94.3 / 93.4 / 91.3 / 71.3 / 51.1 (3; spread at 15 0.2) |
| oemp | 3 | 331.21 (327.75 to 332.75) | 1884 | 52.5 | 0.8241 | 0.3518 | 7.7, 5, 0.311 | 0.966 / 0.993 |  | 95.7 / 95.0 / 92.1 / 69.9 / 49.6 (3; spread at 15 0.0) |
| ogpu | 3 | 41.20 (41.12 to 41.30) |  | 52.5 | 0.8268 | 0.3463 | 7.4, 0, 0.305 | 0.969 / 0.994 |  | 95.9 / 95.4 / 92.5 / 69.4 / 49.5 (3; spread at 15 0.1) |

### monet, 262,144 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lh | 1 | 906.01 (906.01 to 906.01) | 10855 | 33.1 | 0.8397 | 0.2856 | 6.1, 302, 0.267 | 0.903 / 0.973 | 0.898 / 0.957 | 94.7 / 93.8 / 91.7 / 72.2 / 53.0 (3; spread at 15 0.0) |
| oemp | 3 | 482.68 (476.74 to 482.96) | 3290 | 32.2 | 0.8450 | 0.3100 | 8.0, 22, 0.316 | 0.939 / 0.986 | 0.930 / 0.961 | 95.7 / 95.0 / 92.1 / 69.9 / 49.6 (3; spread at 15 0.0) |
| ogpu | 3 | 146.27 (146.14 to 146.41) |  | 31.5 | 0.8465 | 0.3071 | 9.0, 39, 0.321 | 0.945 / 0.989 | 0.936 / 0.964 | 95.9 / 95.4 / 92.5 / 69.4 / 49.5 (3; spread at 15 0.1) |

### m128, 4,096 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lhrel | 3 | 0.41 (0.40 to 0.43) | 5 | 3.0 | 0.8114 | 0.3316 | 4.0, 0, 0.207 |  |  |  |
| lh | 3 | 0.44 (0.43 to 0.48) | 5 | 3.0 | 0.8114 | 0.3316 | 5.5, 0, 0.218 |  |  |  |
| lh-b0 | 3 | 0.41 (0.41 to 0.44) | 5 | 3.0 | 0.8115 | 0.3315 | 4.4, 0, 0.210 |  |  |  |
| lhr | 3 | 5.12 (5.10 to 5.17) | 61 | 3.0 | 0.8187 | 0.3204 | 5.5, 0, 0.215 |  |  |  |
| lhr-b0 | 3 | 5.13 (5.07 to 5.22) | 61 | 3.0 | 0.8189 | 0.3201 | 4.5, 0, 0.209 |  |  |  |
| lhr-r1 | 3 | 2.80 (2.80 to 2.84) | 33 | 3.0 | 0.8167 | 0.3235 |  |  |  |  |
| lhr-r5 | 3 | 12.54 (12.42 to 12.72) | 149 | 3.0 | 0.8213 | 0.3165 |  |  |  |  |
| lflat | 3 | 104.28 (97.28 to 108.58) | 1239 | 3.0 | 0.8246 | 0.3117 | 5.4, 0, 0.280 |  |  |  |
| lem | 3 | 14.97 (14.96 to 15.01) | 170 | 3.0 | 0.8254 | 0.3106 | 5.3, 0, 0.284 |  |  |  |
| lem-e1 | 3 | 4.96 (4.89 to 4.99) | 56 | 3.0 | 0.8213 | 0.3169 |  |  |  |  |
| lem-e2 | 3 | 7.44 (7.33 to 7.54) | 84 | 3.0 | 0.8240 | 0.3127 |  |  |  |  |
| lem-e3 | 3 | 10.28 (9.94 to 10.62) | 118 | 3.0 | 0.8247 | 0.3116 |  |  |  |  |
| fem | 3 | 18.02 (17.17 to 18.86) | 172 | 3.0 | 0.8258 | 0.3484 | 8.5, 0, 0.303 |  |  |  |
| fem-e1 | 3 | 3.99 (3.91 to 4.02) | 40 | 3.0 | 0.8220 | 0.3560 |  |  |  |  |
| fem-e2 | 3 | 8.06 (8.02 to 8.19) | 78 | 3.0 | 0.8246 | 0.3508 |  |  |  |  |
| fem-e3 | 3 | 10.98 (10.62 to 11.09) | 105 | 3.0 | 0.8251 | 0.3497 |  |  |  |  |
| fem-l2 | 3 | 16.91 (16.48 to 17.34) | 160 | 3.0 | 0.8255 | 0.3105 | 7.4, 0, 0.285 |  |  |  |
| oemp | 3 | 3.67 (3.63 to 3.71) | 42 | 3.0 | 0.8183 | 0.3634 | 5.4, 0, 0.301 |  |  |  |
| oemp-e1 | 3 | 1.61 (1.59 to 1.61) | 17 | 3.0 | 0.8150 | 0.3699 |  |  |  |  |
| oemp-e2 | 3 | 2.55 (2.53 to 2.57) | 28 | 3.0 | 0.8177 | 0.3645 |  |  |  |  |
| oemp-e5 | 3 | 5.86 (5.84 to 5.90) | 66 | 3.0 | 0.8187 | 0.3626 |  |  |  |  |
| ogpu | 3 | 0.87 (0.87 to 1.20) |  | 3.0 | 0.8250 | 0.3500 | 5.7, 0, 0.305 |  |  |  |

### m128, 32,768 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lhrel | 3 | 2.98 (2.92 to 3.07) | 35 | 6.8 | 0.8663 | 0.2429 | 3.8, 2, 0.203 |  |  |  |
| lh | 3 | 3.04 (2.97 to 3.14) | 36 | 7.1 | 0.8664 | 0.2428 | 3.7, 1, 0.203 |  |  |  |
| lh-b0 | 3 | 3.06 (3.04 to 3.07) | 36 | 7.1 | 0.8664 | 0.2428 | 5.9, 0, 0.200 |  |  |  |
| lhr | 3 | 15.04 (15.01 to 15.26) | 177 | 7.1 | 0.8700 | 0.2370 | 16.3, 47, 0.221 |  |  |  |
| lhr-b0 | 3 | 16.23 (15.64 to 16.24) | 183 | 7.1 | 0.8699 | 0.2370 | 13.7, 61, 0.234 |  |  |  |
| lhr-r1 | 3 | 9.17 (8.89 to 9.32) | 108 | 7.1 | 0.8684 | 0.2397 |  |  |  |  |
| lhr-r5 | 3 | 34.52 (33.88 to 34.61) | 401 | 7.1 | 0.8716 | 0.2343 |  |  |  |  |
| lem-e1 | 1 | 160.67 (160.67 to 160.67) | 1881 | 7.1 | 0.8728 | 0.2325 |  |  |  |  |
| fem-e1 | 1 | 179.52 (179.52 to 179.52) | 2066 | 6.8 | 0.8729 | 0.2542 |  |  |  |  |
| fem-l2-e1 | 1 | 172.62 (172.62 to 172.62) | 1989 | 6.8 | 0.8728 | 0.2325 |  |  |  |  |
| oemp | 3 | 30.31 (30.29 to 30.36) | 330 | 6.8 | 0.8718 | 0.2564 | 7.4, 2, 0.299 |  |  |  |
| oemp-e1 | 3 | 13.66 (13.63 to 13.77) | 139 | 6.8 | 0.8697 | 0.2607 |  |  |  |  |
| oemp-e2 | 3 | 21.99 (21.88 to 22.20) | 235 | 6.8 | 0.8715 | 0.2571 |  |  |  |  |
| oemp-e5 | 3 | 46.14 (45.93 to 46.33) | 508 | 6.8 | 0.8720 | 0.2559 |  |  |  |  |
| ogpu | 3 | 3.73 (3.71 to 3.83) |  | 6.8 | 0.8750 | 0.2499 | 8.5, 0, 0.308 |  |  |  |

### m128, 65,536 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lh | 3 | 6.48 (6.38 to 6.49) | 76 | 11.1 | 0.8787 | 0.2220 | 4.8, 8, 0.194 |  |  |  |
| lh-b0 | 3 | 6.34 (6.30 to 6.99) | 74 | 11.1 | 0.8788 | 0.2219 | 4.9, 13, 0.194 |  |  |  |
| lhr | 3 | 43.79 (43.53 to 44.33) | 518 | 11.1 | 0.8816 | 0.2173 | 11.4, 142, 0.225 |  |  |  |
| oemp | 3 | 63.91 (63.27 to 64.56) | 679 | 10.8 | 0.8839 | 0.2322 | 6.3, 12, 0.300 |  |  |  |
| ogpu | 3 | 8.08 (8.05 to 8.09) |  | 10.8 | 0.8862 | 0.2276 | 8.3, 1, 0.309 |  |  |  |

### m128, 262,144 centroids

| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| lh | 3 | 9.35 (9.31 to 9.39) | 109 | 11.6 | 0.8967 | 0.1912 | 4.9, 190, 0.232 |  |  |  |
| lhr | 3 | 83.36 (81.87 to 84.42) | 978 | 11.6 | 0.8982 | 0.1887 | 34.1, 3238, 0.305 |  |  |  |
| oemp | 3 | 90.69 (89.40 to 91.39) | 995 | 11.3 | 0.9005 | 0.1989 | 7.3, 76, 0.302 |  |  |  |
| ogpu | 3 | 28.09 (28.06 to 28.27) |  | 11.3 | 0.9019 | 0.1962 | 10.0, 25, 0.316 |  |  |  |

Paired differences with 95% intervals (per-query arrays) are in `search/<space>/k32768/paired-vs-lhr.asis.json`, `search/<space>/part-paired-k32768-vs-lhr.json` and `maps/<space>/paired-vs-lhr.json`.

## Search in more detail

| Wikipedia, 32,768, R@10 (nprobes 16 / 64) | limit 10, refine 20 | limit 10, no refine | limit 100, refine 20 (first version; 2,000 reranked) | p50 / p95 ms at 64 |
| --- | --- | --- | --- | --- |
| L-h | 0.718 / 0.815 | 0.426 / 0.455 | 0.748 / 0.871 | 8.6 / 10.3 |
| L-hr | 0.733 / 0.821 | 0.428 / 0.451 | 0.770 / 0.884 | 10.7 / 13.9 |
| L-em (1 epoch) | 0.753 / 0.831 | 0.435 / 0.454 | 0.795 / 0.901 | 10.2 / 13.3 |
| F-em-l2 (1 epoch) | 0.759 / 0.835 | 0.439 / 0.459 | 0.800 / 0.905 | 8.3 / 9.1 |
| F-em (1 epoch), as returned / mean | 0.709 / 0.753; 0.762 / 0.836 | 0.366 / 0.374; 0.437 / 0.456 | 0.801 / 0.894; 0.803 / 0.907 | 9.0; 8.6 |
| O-emp, as returned / mean | 0.703 / 0.746; 0.757 / 0.829 | 0.363 / 0.371; 0.433 / 0.451 | 0.793 / 0.885; 0.797 / 0.899 | 10.5; 10.6 |
| O-gpu, as returned / mean | 0.716 / 0.748; 0.774 / 0.837 | 0.367 / 0.373; 0.443 / 0.458 | 0.817 / 0.896; 0.818 / 0.913 | 9.7; 8.6 |

| MONET, 32,768 | limit 10, refine 20 | limit 10, no refine | limit 100, refine 20 |
| --- | --- | --- | --- |
| L-h | 0.924 / 0.942 | 0.526 / 0.527 | 0.954 / 0.983 |
| L-hr | 0.928 / 0.944 | 0.523 / 0.524 | 0.956 / 0.982 |
| L-em (1 epoch) | 0.937 / 0.947 | 0.534 / 0.534 | 0.968 / 0.990 |
| F-em-l2 (1 epoch) | 0.935 / 0.945 | 0.533 / 0.533 | 0.966 / 0.991 |
| F-em mean / O-emp mean / O-gpu mean | 0.939 / 0.948; 0.938 / 0.948; 0.937 / 0.947 | 0.539; 0.540; 0.539 at 16 | 0.970; 0.970; 0.969 at 16 |

262,144 (float16 regime, as returned), limit 10 refine 20 at nprobes 16 / 64: Wikipedia L-h 0.635 / 0.755, L-hr 0.669 / 0.778, O-emp 0.719 / 0.783, O-gpu 0.739 / 0.795; MONET L-h 0.898 / 0.957, O-emp 0.930 / 0.961, O-gpu 0.936 / 0.964 (L-hr had no usable centroids). At 262,144 the unit-length arms were searched as returned only.

- Every index was built with Lance 14.0.3 (`create_index(..., ivf_centroids=C, precomputed_partition_dataset=...)`, `LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled`) on a hard-link clone of the Lance run's table, from this run's exact partition of every row (Lance's rule: squared L2 from the unit row to the centroid as passed); every index was read back and **0 rows** were outside their given partition. Builds took 76 to 133 s (32,768) and 214 to 515 s (262,144) at 12 threads. Each index was deleted after its measurement.
- One PQ codebook per space and count was planned; passing `pq_codebook` back in with precomputed partitions panicked inside pylance 14.0.3 (arrow `cast.rs`, "primitive array"), so each index trained its own PQ: the refit variance is unmeasured. Its codebook is kept beside each result (`*.codebook.npy`).
- Latency: Wikipedia 32,768 and 262,144 were measured with nothing else of this run on the machine apart from a 7-minute GPU pass at 07:24 UTC (the Q25 run's GPU fit, about one core, was running); MONET latencies from 09:38 UTC on were measured beside this run's N1x and map placements (nice 10), so MONET 262,144's 80 to 250 ms are not clean. Recall does not depend on it.
- Lance's exact assignment of the as-returned centroids exposes the duplicated centroids of L-hr as empty partitions: MONET 32,768 L-hr has 2,415 empty partitions and a largest partition of 26,932 rows (L-h: 19 and 3,387).

## Hierarchy and refinement: what they cost and buy

| 32,768, mean cosine (seconds) | Wikipedia | MONET | 128-d |
| --- | --- | --- | --- |
| L-h (tree only) | 0.6327 (6.9) | 0.8024 (22.7) | 0.8664 (3.0) |
| L-hr, 1 / 2 / 5 refinement passes | 0.6365 (27) / 0.6382 (49) / 0.6407 (114) | 0.8026 (56) / 0.7892 (84) / 0.7940 (188) | 0.8684 (9) / 0.8700 (15) / 0.8716 (35) |
| O-emp, 1 / 2 / 3 / 5 epochs | 0.6353 (36) / 0.6399 (58) / 0.6409 (81) / 0.6415 (128) | 0.8064 (71) / 0.8087 (115) / 0.8092 (161) / 0.8096 (250) | 0.8697 (14) / 0.8715 (22) / 0.8718 (30) / 0.8720 (46) |
| flat e-means, 1 epoch: L-em / F-em-l2 / F-em | 0.6415 (1,335) / 0.6417 (399) / 0.6423 (410) | 0.8102 (2,975) / 0.8099 (753) / 0.8101 (774) | 0.8728 (161) / 0.8728 (173) / 0.8729 (180) |
| F-em 3 epochs | 0.6470 (1,233) | 0.8129 (2,340) | |
| O-gpu, 3 epochs (GPU) | 0.6470 (10.4) | 0.8129 (20.7) | 0.8750 (3.7) |

- **Hierarchy costs quality**: the 16-way tree is 0.009 (128-d) to 0.014 (Wikipedia) below the flat e-means arms (O-gpu, F-em 3 epochs) at 32,768, 0.016 at 65,536 and 0.020 at 262,144 on Wikipedia; O-emp's two levels cost 0.003 to 0.007 against flat F-em at the same epochs.
- **Refinement buys part of it back only when the assignment is exact.** Under Lance's default approximate assignment, refinement helps Wikipedia and the 128-d space (about half of the gap to flat e-means after 5 passes) and hurts MONET. With exact assignment (4,096) it helps everywhere. The balance penalty (1.0 in the IVF path, about 1/n per row after Lance's scaling) changes nothing measurable: L-h against L-h-b0 within 0.0003 everywhere.
- **The release against the build**: pylance 14.0.3's `lance.util.KMeans` (unseeded, no balance penalty) and the PR build's tree with no penalty agree within 0.0003 in quantization error and within 1 to 5% in time.
- **Seeds**: three-seed spreads are 0.0001 to 0.0008 in quantization error for every arm except Lance's refinement on MONET (0.004 to 0.012), whose result depends on the approximate assignment.

## Map in more detail

I1 at 32,768 (rows among their 15 nearest unit centroids, micro_source10, cuML UMAP top), mean of UMAP seeds 0, 1, 2; spread between seeds at 15 neighbors 0.2 to 0.6 points.

| I1, 32,768 | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 | paired against L-hr at 15 / 100 / 400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Wikipedia, L-h | 73.7 | 71.7 | 68.8 | 54.4 | 31.1 | 18.1 | 22.9 | 2.0 | -1.5 +- 0.4 / -1.7 +- 0.3 / -1.9 +- 0.3 |
| Wikipedia, L-hr | 75.2 | 73.4 | 70.7 | 55.1 | 29.8 | 17.4 | 22.4 | 2.2 | |
| Wikipedia, F-em (1 epoch) | 77.1 | 75.5 | 72.9 | 56.8 | 29.7 | 16.7 | 21.4 | 2.5 | +1.9 +- 0.5 / +2.2 +- 0.5 / +2.2 +- 0.4 |
| Wikipedia, O-emp | 76.6 | 75.0 | 72.5 | 55.1 | 28.2 | 16.4 | 23.3 | 2.3 | +1.4 +- 0.5 / +1.7 +- 0.4 / +1.9 +- 0.4 |
| Wikipedia, O-gpu | 78.3 | 76.8 | 74.5 | 56.9 | 28.6 | 16.2 | 21.6 | 2.6 | +3.1 +- 0.5 / +3.5 +- 0.5 / +3.8 +- 0.4 |
| MONET, L-h | 94.7 | 93.8 | 91.7 | 72.2 | 53.0 | 41.0 | 34.6 | 6.7 | +0.4 +- 0.3 / +0.4 +- 0.3 / +0.4 +- 0.3 |
| MONET, L-hr | 94.3 | 93.4 | 91.3 | 71.3 | 51.1 | 39.5 | 34.0 | 6.4 | |
| MONET, F-em (1 epoch) | 95.5 | 95.0 | 92.2 | 70.5 | 50.2 | 39.0 | 34.4 | 7.1 | +1.3 +- 0.3 / +1.5 +- 0.3 / +1.0 +- 0.4 |
| MONET, O-emp | 95.7 | 95.0 | 92.1 | 69.9 | 49.6 | 38.7 | 35.8 | 6.9 | +1.4 +- 0.3 / +1.5 +- 0.3 / +0.8 +- 0.4 |
| MONET, O-gpu | 95.9 | 95.4 | 92.5 | 69.4 | 49.5 | 38.7 | 35.0 | 6.9 | +1.6 +- 0.3 / +2.0 +- 0.3 / +1.2 +- 0.4 |

Better-fitted centroids win at 15 to 400 neighbors and lose 1 to 2 points at 2,000 to 10,000 (the coarser L-h is best there on both spaces), the Lance run's pattern. On MONET, L-hr's damaged refinement puts it below L-h everywhere. The Lance run's I1 on its own 32,768 sets for reference: Lance's IVF k-means 71.9 / 70.4 / 67.9 / 54.1 / 31.3 (Wikipedia), 93.4 / 92.7 / 90.8 / 72.0 / 52.9 (MONET); its e-means over every row 79.1 / 77.9 / 75.6 / 56.6 / 28.2 and 96.2 / 95.5 / 92.6 / 69.5 / 49.8.

N1x (the Lance run's passing recipe: one e-means fine level per 64 rows inside each partition, rows among their 15 nearest fine centroids across the 8 nearest partitions; UMAP seed 0; partitions = this run's exact Lance-rule partition of every row), L-hr against O-gpu, with Leiden containers (about 150, seeds 0 and 1) over each:

| | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 | true 15 in the query's container (seed 0 / 1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Wikipedia, L-hr | 90.7 | 81.9 | 68.1 | 53.0 | 29.1 | 17.0 | 21.9 | 8.5 | 68.3 / 67.9 |
| Wikipedia, O-gpu | 92.3 | 84.9 | 72.7 | 54.0 | 27.3 | 15.7 | 20.9 | 9.3 | 70.4 / 70.8 |
| paired O-gpu minus L-hr | +1.6 +- 0.4 | +3.0 +- 0.5 | +4.6 +- 0.5 | +1.0 +- 0.5 | -1.7 +- 0.4 | | | +0.8 +- 0.4 | |
| MONET, L-hr | 98.3 | 94.9 | 90.0 | 70.8 | 50.7 | 39.1 | 33.7 | 12.9 | 88.5 / 88.6 |
| MONET, O-gpu | 98.4 | 96.0 | 91.1 | 69.7 | 49.4 | 38.6 | 34.3 | 13.6 | 89.5 / 89.7 |
| paired O-gpu minus L-hr | +0.2 +- 0.2 | +1.1 +- 0.3 | +1.1 +- 0.4 | -1.1 +- 0.7 | -1.4 +- 0.6 | | | +0.7 +- 0.4 | |

For reference, the Lance run's N1x on its e-means 2^15 (fitted over every row on the GPU): Wikipedia 91.8 / 84.6 / 72.4 / 53.4 / 27.2, MONET 98.5 / 96.1 / 91.1 / 68.9 / 49.4; O-gpu fitted on the 8.4M-row sample reproduces it within a point. The map intervals are over queries only (one UMAP seed for N1x; the seed mean for I1), not over trainer seeds.

## Pull request #11300

- Head `0ff3c113471dd115621a17a87ac0083f093997f7` on base `30e038a05c8b` (15.0.0-beta.25), cloned fresh into `src/lance-pr`. The diff touches only k-means / IVF training, its bindings, docs and tests (12 files, +721 / -5); read before building; no network or file access, no new build script.
- Built with Rust 1.98.1 under the output folder. Its own tests: 14 native e-means Rust tests passed (`cargo test --release -p lance-index --lib -- e_means`), and after the Python package was built (`maturin develop --release --uv`, with `protoc` from the `protoc-wheel-0` Python package), its 13 Python e-means tests passed (`test_indices.py -k e_means`).
- All L-em timings use the PR's `lance-index` through `lance_harness` (the same function `IndicesBuilder.train_ivf(e_means_epochs=...)` calls), on the shared sample. Behaviour as the PR says: Euclidean e-means on normalized rows, FAISS 1.16 batch and step laws, member-mean centroids, an extra loss pass at the end, no float16 path of its own (it casts to float32 inside training, which is why it was not run at 262,144).

## What was dropped, and why

- The matched-row-visits budget of the first plan: replaced by the quality-time sweep (review item 7).
- L-flat above 4,096; flat CPU arms at 262,144 (review item 5, CPU ceiling; float16 upcast); flat CPU arms at 65,536 (last item of the plan's drop list: at 4 times 32,768's cost, about 60 core-hours).
- Epoch 3 of L-em and F-em-l2 at 32,768 (CPU ceiling; their per-epoch cost is constant: L-em 7.8 / 21.3 / 35.6 s for 1 / 3 / 5 epochs at 4,096); epoch 3 of F-em kept.
- The 65,536 search arm and the 4,096 search point (items 1 and 4 of the plan's drop list; GPU and CPU ceilings); partition recall without a quantizer was still measured for every set at every count.
- Sweeps at 65,536, L-hr-b0 at 65,536 and the release arm at 65,536 and 262,144 (not called for by the amended plan at those counts).
- Seeds: three where a run took under ten minutes; L-h and L-hr at 262,144 on Wikipedia and MONET and every flat CPU run at 32,768 have one.
- An L-hr exact-assignment control at 32,768 on MONET, stopped after 6 minutes (two exact passes would take about 100 minutes); the 4,096 controls carry the finding.
- I1 maps for L-em and F-em-l2 (their quantization error, partition recall and search equal F-em's within 0.001 to 0.01; CPU ceiling), and three UMAP seeds for N1x (one, as in the plan's paired test).
- Rescaled (member-mean) variants at 262,144 were computed (kept as float16) but not searched.

## The owner's review, item by item

Each item was checked against the code and the live records before anything was changed.

| # | Review item | Checked | What changed |
| --- | --- | --- | --- |
| 1 | Balance penalty confounded: L-h, L-hr and L-flat ran with balance 1.0, the e-means arms and the release arm with 0, and the release arm unseeded | **Confirmed.** The harness copied the IVF build path (`train_ivf_model` in `rust/lance/src/index/vector/ivf.rs` calls `.with_balance_factor(1.0)`); `lance.util.KMeans` uses `KMeansParams::default()` (0.0, seed `None`). `kmeans.rs` does differ between pylance 14.0.3 and the PR's base `30e038a05c8b`: 459 lines, including #9964 (order-biased hierarchical sampling fixed) and an AMX path, and lance-linalg's L2 kernels were rewritten (7,049 lines changed) | Arms `lh-b0`, `lhr-b0` added at 4,096 and 32,768 (65,536 too); every record now carries balance, seeded or not, objective, input dtype, Lance commit or release, and Lloyd iterations |
| 2 | F-em is spherical, L-em Euclidean | **Confirmed** (`spherical=True` in `train.py`; the PR's `e_means.rs` runs L2 on normalized rows and returns member means) | `fem-l2` (`spherical=False`) added at 4,096 and 32,768; F-em, O-emp, O-gpu labelled spherical |
| 3 | Balance and quantization error measured only on unit centroids | **Confirmed** (`evalg.py` normalized every set) | `evalg.py` rewritten: quantization error both ways (mean cosine to nearest unit centroid; mean squared distance to the as-returned centroid under Lance's L2 rule), balance under both the unit and the as-returned assignment, partition recall under both |
| 4 | float16 at 262,144 breaks the curve and would upcast inside L-em and F-em | **Confirmed in code** (`e_means.rs` casts to Float32 inside `train`; `NumpyEmeans` calls `ascontiguousarray(x, float32)`); not yet run, so nothing was lost | No flat arm runs at 262,144 (asserted in `train.py`); 65,536 added (16.8M float32 rows, 256 per centroid on both tables); 262,144 labelled the float16 whole-corpus regime; F-em asserts float32 contiguous input. O-emp and O-gpu at 262,144 still convert each chunk or cell to float32 inside the timed call (streaming design), stated beside their numbers |
| 5 | Flat CPU arms would exceed the CPU ceiling | **Confirmed** by the 4,096 timings (F-em 43 s, L-em 35 s, L-flat 11 s on Wikipedia) and 64x scaling | L-flat at 4,096 only; L-em, F-em, F-em-l2 at 32,768 one seed, epoch 1 first, then epoch 3; none at 262,144 |
| 6 | Search measure: `limit(100)` with refine 20 reranks 2,000 rows; refit PQ per arm; 500 queries; one warm-up; mean latency only | **Confirmed** (`idx.py`) | Partition recall with no quantizer on all 4,096 queries (per-query arrays); Lance recall with `limit(10)` refine 20, `limit(10)` no refine, and the old `limit(100)` refine 20 as a labelled column; 2,000 queries with per-query arrays; every setting warmed; p50 / p95; one PQ codebook per space and count, passed back in with `pq_codebook` (trained by the first index of that space and count) |
| 7 | Matched row visits are not matched work | **Confirmed**; no matched-visit run had been made (the 4,096 L-h records show 11,432 Lloyd iterations over 273 tree nodes, about 50 row visits per row, each against 16 centroids) | Replaced by the quality against wall-time sweep: epochs 1, 2, 3, 5 for O-emp, L-em, F-em; refinement 0, 1, 2, 5 for L-hr; evalg evaluates every sweep point |
| 8 | Sample density falls at 262,144 | **Confirmed** (156 rows per centroid on Wikipedia, 70 on MONET; recorded in `samples/*/k262144.json`) | 65,536 added; 262,144 reported as its own regime |
| 9 | Map: I1 only, one UMAP seed | **Confirmed** | Three UMAP seeds per set; the paired N1x test (L-hr against the better e-means set) on both spaces with Leiden containers, reusing the Lance run's `inpart.py` / `lmg.py` / `contain.py` unchanged |
| 10 | Framing: O-emp is two levels, L-em flat; 128-d is PCA-truncated | **Confirmed** | Stated in the report; Lloyd iterations logged; the 128-d space reports timing and quantization error only |
| 11 | Timing harness: 0.5 s sampling, late start mark, 1-minute-load gate | **Confirmed**, with one qualification: the late mark affected only the monitoring window (thread and load checks), not the reported time, which the harness measured itself around `train_kmeans`; the busy-thread median of 2 on the 1.1 s L-h run was the symptom | 0.1 s sampling; start and end marks printed by the harness itself around `train_kmeans` and by the Python trainers around the call; gate on machine busy cores over a 3 s sample. Every harness run at 4,096 was re-timed. In addition (not in the review): the first gate (3 cores) and validity line (6 cores) let this run's own GPU evaluation, about 1.4 cores of memory-bound reading, overlap timed runs and slow hierarchical runs by up to 17% (L-h at 32,768: 6.9 s quiet, 8.1 s overlapped); both lines were tightened to 1 core and the 56 runs that saw more than 1 core of other load were re-timed. No evaluation ran beside timed runs after that |

One more finding from the controls the review asked for: Lance's k-means assigns rows by an HNSW search over the centroids whenever centroids x dimension >= 10^6 (`SimpleIndex::may_train_index`, the same switch as the index build), and that includes the global refinement and flat Lloyd. Arms `lh-x`, `lhr-x`, `lflat-x` run the same trainers with `LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled`.


## Invalid runs

81 of 488 timed runs were invalid; 407 valid records stand (`timing2.jsonl`, harness version 2; 18 Python-arm records from the first harness carried over as valid).

| Cause | Runs | What was done |
| --- | ---: | --- |
| Overlap with this run's own GPU evaluation (about 1.4 cores of data reads), found after the fact | 56 | Validity line lowered from 6 cores to 1 (the 17% slowdown above), all 56 re-timed; evaluation thereafter only under `timed.lock` |
| O-emp under the first CPU accounting (exited threads counted as "others") | 18 | Accounting fixed to process-level counters at 17:31 UTC; only O-emp configurations without a valid record re-run. The 45 valid O-emp records from before the fix stand (their times come from inside the trainer) but their "others" column is inflated by about 1 core |
| Background above 1 core (owner's services, a web build) | 4 | Repeated; second attempts valid (none needed the "background 1 to 2 cores" keep rule) |
| MONET 65,536 ran in float16 (the 40 GiB switch) | 1 | Re-timed in float32 (the float16 time, 585 s, kept as a data point) |
| MONET 262,144 L-hr returned zero centroids (trainer assertion) | 2 | Not retried further; reported above |

Wall time in invalid runs: about 1.8 hours, mostly the two zero-centroid L-hr runs (34 minutes each); the threshold is 1 core of others' CPU averaged over any 60 s, chosen from the measured 17% slowdown at 1.4 cores.

## Resources

| | Used | Ceiling |
| --- | ---: | ---: |
| GPU-stage hours (lease-held, failures included; O-gpu training, evaluation, UMAP, scores, the N1x steps' own ledger in `lm-mirror/gpu-ledger.md`) | 4.76 | 5 (3 before the amendment) |
| CPU core-hours (systemd's per-unit accounting of every `trainers-*` unit, failures and invalid runs included; plus about 1 core-hour of inline checks and conversions) | about 119 | 250 (150 before the amendment) |
| New storage in the output folder (excluding the hard-link table clones, which copy no bytes) | 35 GiB at the end; **46 GiB at the peak (12:10 UTC on 2026-11-22), over the 45 GiB ceiling for about 30 minutes**; 33 GiB at 01:46 UTC against the then 25 GiB ceiling | 45 GiB (25 before 01:50 UTC) |
| `/data2` free | 200 GiB at the end; lowest 193 GiB (minute samples) | floor 200, then 150 / stop at 155 (owner) |
| `/data` | nothing written; 469 GiB free | floor 400 |
| GPU free memory | lowest 9.2 GB in minute samples; no allocation failure; no `nvidia_uvm` / soft-lockup / general-protection kernel line | stop under 1 GB |

What was deleted, exactly: the Rust target directory and extracted crate sources (twice; build by-products, the harness binary was copied out first), the rustup and cargo homes after the builds, scratch files; the centroid sets of 79 invalid or superseded timed runs (1.1 GiB, before the owner's keep-everything instruction; their timing records are kept); 294 evaluated non-primary centroid sets (seeds 1 and 2, sweep points) rewritten as float16 (`centroids.f16.npy`, 4.4 GiB saved; their measures were taken on the float32 output); after the instruction only working files: the exact partition files of searched sets (inputs to the index builds, regenerable from the centroids), the per-row 15-nearest-centroid files of the I1 maps after their placements, the N1 / N2 layers and fine / mid centroid files of the N1x runs after their scores (the N1x layer, queries, containers and scores kept), the 262,144 rescaled centroid sets rewritten as float16, every benchmark Lance index after its measurement, and the I1 layers rewritten as float16 after scoring.
