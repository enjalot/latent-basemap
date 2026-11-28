# D2: global spherical e-means on 100M MiniLM rows, on one GPU

**Question.** Can the clustering stage of a 100M build run as a few streamed passes over the memmaps on the 5090?

**Setup.**
- **Rows.** 100M MiniLM rows (384-d): the first 33,333,334 of fineweb-edu and 33,333,333 each of RedPajama-V2 and the Pile, read lazily from the raw float32 shards under `gsv:/data/embeddings/`.
- **Zero rows.** A scan found 3,128 all-zero rows (0.003%), clustered in fineweb shard 17. They cannot be put on the sphere, so they are excluded from every pass and their ids are saved.
- **Fit.** `faiss.contrib.e_means.Emeans` (faiss 1.16.0, torch 2.11, `env/emeans`), spherical, 3 epochs, default scaling laws, seed 20261112. Starting centroids are random rows.
- **Streaming.** Each batch is normalized and checked finite on the GPU. Batches are streamed as 1M-row pieces: `accumulate` on each piece, then `update` once per batch.
- **Pass order (deviation).** Each pass reads 64K-row contiguous blocks in a fresh random order, with rows shuffled within each piece. This replaces a per-row permutation, which would make every batch random single-row reads.

**Result.**

| Centroids | Batch | Forecast at 10% | Fit | Seconds per epoch | Read GB/s | GPU peak | Backend |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| 2^18 (262,144) | 4.19M | 0.61 h | 767 s (0.21 h) | 348, 210, 209 | 0.44, 0.73, 0.74 | 19.6 GB | Triton |
| 2^21 (2,097,152) | 8.39M | 0.78 h | 2,681 s (0.74 h) | 895, 892, 892 | 0.17 | 19.3 GB | Triton |

- **IVF assignment was not needed.** Neither fit used IVF-assisted assignment: brute-force Triton assignment of 100M rows against 2M centroids takes about 15 minutes per pass.
- **Bound.** The 2^18 fit is read-bound after the first pass, at about 0.74 GB/s from the memmaps. The 2^21 fit is compute-bound.
- **Host memory.** Peak resident memory was 88 to 92 GB, nearly all mapped shard pages, which the kernel can reclaim. The process's own memory stays bounded by the piece size.
- **Error.** The training error per pass (summed while centroids move) falls 65.9 → 62.7 → 61.5M at 2^18 and 61.0 → 55.7 → 52.9M at 2^21.

**Cost.** 0.95 GPU-stage hours for the two fits, plus 0.13 hours lost, against the 3-hour stop. The lost time is the zero-row scan, made while holding the GPU lease, and a first 2^21 attempt. That attempt held 8.4M-row batches (12.9 GB each) in a prefetch queue and was killed when host memory passed its 48 GB cap.

**What changed our understanding.**
- **Clustering is no longer the expensive stage of a 100M build.** Three passes at 2^21 centroids take 45 minutes on one GPU. The remaining costs are layout and insertion (see G3).
- **At these sizes the limit is the disk at 2^18 and the GPU at 2^21.** A faster reader (pinned buffers on a separate stream, as in faiss's `ssd_streaming.py`) would help only the smaller fit.

**Not measured here.** Quality of these centroids on held-out MiniLM rows; D1 measured quality on OpenAlex.

**Assets.** Centroids and fit records are in `gsv:/data/latent-basemap/ruler-20261109-overflow/d/d2-k{262144,2097152}/` (`centroids.npy`, `fit.json`). They were saved there because /data2 was under its 60 GiB floor, filled by another session. The zero-row list is `gsv:/data2/latent-basemap-research/ruler-20261109/d/d2-zero-rows.npy`. Code: `experiments/ruler_20261109/d2.py`.
