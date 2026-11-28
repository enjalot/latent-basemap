# Cost review: MONET CLIP instead of the 4M SigLIP2 demo

**Date:** 2026-09-05. **Status:** recommendation for the owner's current decision; no GPU scheduling changes made by this review. The overseer has already picked up the [previous handoff](plan-basemap-chain-and-image-demo.md), so an execution switch must be reflected in its live queue. The eight-hour text-chain allocation is unchanged.

**Recommendation:** use the shipped MONET CLIP embeddings for the near-term large image demo. First inspect a full-pool projection from the existing 2M CLIP checkpoint; then spend one training slot on a 4M CLIP model if the held-out/visual comparison justifies it. This removes the image-encoding critical path while retaining text and image retrieval. Keep SigLIP2's completed 2M results as the quality comparison and defer encoding its larger pool.

## What is already paid for

The local pool has **19,344,847 rows**, with a complete row-aligned D512 float32 CLIP array at `gsv:/data2/monet/pool-20m/clip512.f32.npy`. The manifest records all 2,015 shards and a sampled zero-row fraction of zero. Its payload is **39.62 GB**. This is stronger than “embeddings are available to download”: the relevant pool is already on disk.

The publisher identifies the embedding as **CLIP ViT-B/32**, with image/text alignment. Its retrieval implementation uses `open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")`, the corresponding tokenizer, and L2-normalized image/text features. This establishes a concrete compatible query path. Pin the weights, package version and preprocessing when implementing it. Sources: [MONET dataset card](https://huggingface.co/datasets/jasperai/monet), [publisher embedders](https://huggingface.co/spaces/jasperai/monet-retrieval/blob/main/embedders.py), inspected 2026-09-05.

The existing map checkpoint is `gsv:/data/latent-basemap/sandbox/monet-random-clip-2m/champion-bs16k/model.pt`. It trained on 2,008,321 images. It can supply a full-pool projection without another training run, subject to validating held-out placement and the row/image join.

## Side-by-side costs for the local ~20M pool

All GB/MB below are decimal. Memory figures are vector payloads only, excluding graph, activations, runtime and retrieval-index overhead. Training on 4M does not by itself make the checkpoint larger than training the same architecture on 2M.

| Item | MONET CLIP | SigLIP2 |
| --- | ---: | ---: |
| Input dimensions | 512 | 1,152 |
| Existing embedded rows | 19,344,847 | 2,008,321 |
| Additional corpus image encoding | **None** | 17,336,526 rows, ~15.84h at 304 images/s |
| 4M training vectors, fp16 | 4.10 GB | 9.22 GB |
| Full local pool vectors, fp32 | 39.62 GB, already local | 89.14 GB, mostly uncomputed |
| Full local pool vectors, fp16 | 19.81 GB | 44.57 GB |
| Existing map checkpoint file | 48.29 MB | 53.53 MB |
| Recorded 2M x4 training wall | 2.64h | 1.73h raw; 1.65h centered |
| Working estimate: 4M x4 training | **4–6h** | ~3.5h linear estimate; prior plan reserves 4–6h with graph work |
| Working estimate: evaluated/searchable local-pool demo from new 4M model | **7–13h** | **22–31h**, prior handoff budget |

The map checkpoint is about **9.8% smaller**, not 56% smaller. The vectors are **55.6% smaller**. Hidden layers remain the same width, so the dimensionality saving mostly affects input storage and the first layer. An image/text query encoder is a separate serving component, excluded from the map-checkpoint sizes.

Do not promise faster CLIP training from dimension alone. Its measured run took longer: 9,505 seconds for 336,749 updates versus SigLIP2's 6,240 seconds for 325,753 updates. The CLIP log's early epochs were about 9.5 minutes each and later ones about 18 minutes; SigLIP2 stayed near 9.5 minutes. The cause of that slowdown has not been established. Extrapolating the whole CLIP run to 4M gives about 5.26 hours, hence the conservative 4–6h allowance pending a current canary. This is not a controlled encoder-speed comparison.

The largest defensible saving is approximately **16 encoder GPU-hours**, with additional reductions in storage and data-pipeline work. Wall-clock savings depend on training and integration: compare the 7–13h and 22–31h planning bands, rather than presenting their difference as a measured benchmark. These are incremental image-phase costs after the GPU slot is available; they exclude the text chain and existing sunk runs. No cloud spend is required by either local plan, and electricity has not been priced.

## CLIP phase budget

| Task | Wall allowance | Evidence/status |
| --- | --- | --- |
| Freeze 4M row selection, validity and disjoint validation/test sets; gather/normalize vectors | 0.5–1h | Existing local pool and provenance; engineering allowance |
| Build 4M exact-k15/fuzzy training graph | 0.25–0.75h | 2M CLIP kNN took 124s, fuzzy 25s; 4M allowance is unmeasured |
| Train one x4 h2048 champion, rank-negative window 1M | 4–6h | 2M measured wall scaled to 4M, with canary required |
| Stream 19.34M vectors through frozen head; write coordinates and IDs | 0.25–1h | **Allowance, not a projection benchmark**; replace after timing 100K–1M rows including read/normalize/write |
| Held-out evaluation, search integration, viewer/export checks | 2–4h | Engineering allowance using existing viewer and retrieval components; reassess if major viewer work is required |
| **Total** | **7–13h** | Rounded sum; reserve roughly one GPU workday for the trained demo |

The GPU work is dominated by 4–6h training. Preparation and viewer work have CPU/I/O components, so the full elapsed allowance is not all GPU occupancy. Build only a 4M training graph; there is no need for a 19.34M training graph to project the pool. Stream vectors even though the fp16 pool payload is smaller than the card's capacity: index/runtime overhead and a concurrent service can still exceed available memory.

**Fast alternative:** reuse the 2M CLIP checkpoint and budget **3–6h** for row checks, full-pool projection, evaluation and a first searchable viewer. This is an engineering estimate; no new training or image encoding is required. It is the quickest way to learn whether the larger image map already looks compelling. The 4M run buys a chance at better coverage/reception; it is not needed merely to display 19.34M points and has no demonstrated quality gain yet.

If both 2M and 4M versions are produced, keep their coordinates and receipts separate. Switching trained models can move existing points. Within each version, adding projected rows uses the same frozen model and frame; do not conflate that with stability across retraining.

## Image and text interaction

Yes: text queries and image queries can both use this CLIP space. The publisher already exposes both modes. The demo path should be:

1. Encode a text query or uploaded image with the matching CLIP tower and normalize it. For an image already in the pool, reuse its stored vector.
2. Retrieve similar images by cosine similarity / inner product in the **512-dimensional space**.
3. Join retrieved MONET IDs to the frozen map coordinates and highlight or navigate to those images.

Image queries outside the pool require only encoding that one query, not re-embedding the corpus. Directly projecting the text vector through the image-trained 2D head is a separate, unvalidated feature; reliable retrieval-and-highlight does not depend on it.

The publisher's compressed CLIP FAISS index is already at `gsv:/data2/monet/retrieval-storage/clip/embedding_clip-vit-base-patch32.faiss`. It covers a broader corpus: verify its metadata-to-MONET-ID join and filter/overfetch to the displayed pool, or build a pool-specific index. Do not assume FAISS ordinals equal pool ordinals. Full-corpus results can otherwise highlight nonexistent map rows. Existing notes record that the installed FAISS GPU package lacks the 5090's sm_120 kernels; use a working CPU search path or the validated cuVS path, with measured query latency and approximate-recall checks. The earlier cuVS rarity job did not by itself create a deployed search service.

For the first viewer, CPU query encoding and a compact CPU search index may also keep the training GPU free. Benchmark rather than assuming interactive latency. Record a small repeatable suite of text and image queries, retrieval relevance, map highlighting accuracy, and end-to-end latency.

## Quality tradeoff and selection gate

Recorded 2M legacy FFR is **0.64903 CLIP**, **0.73094 raw SigLIP2**, **0.72896 centered SigLIP2**. The apparent raw gap is 0.08191 absolute. These summaries still use `quick_ffr_at_0.1pct`, not persisted `quick_ffr_v2`, and each encoder supplies its own neighbor truth. This is evidence of different neighborhood preservation, not a measurement that CLIP search or visual usefulness is “8% worse.” Centering did not improve the observed SigLIP2 legacy FFR.

Keep the prior plan's held-out/row-identity corrections: exclude the union of compared training draws, persist exact query/reference truth, measure both held-out internal neighborhoods and new-to-existing-map reception, and split member/unseen/source results. Thumbnail failures need explicit accounting but do **not** automatically invalidate an existing CLIP vector: distinguish valid embedding rows from rows with a locally displayable thumbnail.

Use the same held-out CLIP population to compare 2M and 4M models. Freeze a regression tolerance before scoring (the previous plan proposes 0.02 absolute for both held-out FFR and reception), show source-specific/visual failures, and retain the 2M fallback if 4M regresses. Do not tune a 4M checkpoint to a repeatedly inspected final test set. Cross-encoder semantic preference needs a common retrieval/query evaluation, not just each space's own FFR.

For the public preview, spend the saved encoder time on this evaluation, a convincing thumbnail viewer, search, and concrete tours of the map. Those determine whether the 19.34M points communicate useful structure.

## If “whole dataset” means all MONET

The **local 19.34M pool** is ready for this plan. The publisher's full dataset is over 100M rows (its card currently states 103.8M; the viewer rounds to 104M). CLIP removes encoder compute there too, but the remaining embeddings, provenance and thumbnails still need downloading/assembling. That is a separate I/O plan. Source: [MONET dataset card](https://huggingface.co/datasets/jasperai/monet).

At a nominal 104M rows, CLIP vector payload alone is ~213 GB fp32 / ~106.5 GB fp16, before metadata and thumbnails. Roughly 173 GB fp32 is beyond the current local pool. These are decoded array sizes, not measured download volumes; column projection, Parquet layout, network throughput and thumbnail size determine actual transfer time. Do not apply the local-pool 7–13h estimate to the full release. A frozen 4M model can be streamed over it after data arrives, with separate unseen-quality checks.

## Evidence locations

- Local CLIP manifest: `gsv:/data2/monet/pool-20m/clip512-manifest.json`.
- Training receipts: `gsv:/data/latent-basemap/sandbox/{monet-random-clip-2m,monet-siglip-random-2m,monet-siglip-random-2m-centered}/champion-bs16k/summary.json`.
- CLIP timing log: `gsv:/data/latent-basemap/sandbox/logs/pplan-monet-item1.log`; detailed epochs in `gsv:/data/latent-basemap/sandbox/logs/monet-monet-random-clip-2m-train.log`.
- SigLIP2 encoding rate: `gsv:/data/latent-basemap/sandbox/logs/siglip-embed.log`, fresh run starting at `resume@0`.
- Compatible query implementation: [publisher embedders.py](https://huggingface.co/spaces/jasperai/monet-retrieval/blob/main/embedders.py).

Suggested overseer delta: replace the SigLIP2 image phase with the shipped CLIP D512 substrate; leave the text deadline intact. Start with the existing 2M head's full-pool projection/held-out check, then one 4M champion if useful; skip image re-embedding. Retain search-by-text and search-by-image via matching CLIP retrieval and ID-to-coordinate highlighting. Record revised timings from canaries and keep the image model versions explicit.
