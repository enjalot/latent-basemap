# Plan: a YFCC100M image corpus for the basemap benchmark

**Status: parked (owner, 2026-11-14).** This plan is ready to run, but no jobs, disk or GPU time are allocated. Before starting, re-check the facts in "What we know". The bucket, the disk headroom and the benchmark rules may all have changed.

**Origin:** the [DINO10B assessment](../research/reviews/2026-11-12-dino10b-dataset-assessment.md). DINO10B's patch vectors failed as a MONET-level benchmark because they carry no image ids, thumbnails or captions. Embedding the YFCC images ourselves would give us every one of those.

## Why

- **A second vision corpus.** Every vision result we have rests on MONET. The [universality reassessment](../research/reviews/2026-10-27-basemap-draw-universality-reassessment.md) asks for more than one corpus per modality. YFCC supplies a different photo distribution (Flickr, 2004–2014) with full metadata.
- **A newer encoder.** DINOv3 ViT-L/16 against MONET's DINOv2-g/14, with a CLIP twin for retention, so results can be compared condition by condition.
- **Natural families.** YFCC records the uploader and date for every photo. Same-user bursts are the near-duplicate groups that role splits must keep together, and SSCD catches the rest.
- **A future patch layer.** If DINO10B's image ids are ever released, its patches attach to this image layer. That would give a vision analogue of token maps, with items made of parts.

## What we know (measured 2026-11-14)

| Fact | Value |
| --- | --- |
| Images | `s3://multimedia-commons/data/images/`, 99,171,688 files keyed by photo hash; public, anonymous list and GET work |
| Image size | 500 px long side (p5 = p50 = p95 = 500); mean 121 KB, p95 198 KB → ~12 TB for all |
| Metadata | `s3://multimedia-commons/tools/etc/yfcc100m_dataset.sql`, 65.6 GB SQLite: photo id, hash, user id, dates, title, description, tags, geo, license |
| Download rate | 210 images/s (26 MB/s) with `xargs curl` at 64–256 parallel; an async client is untested |
| Old features | `features/image/` has hybrid-CNN, VGG-VLAD, GIST, SIFT and others: historical, not useful as a representation |
| Missing media | a small fraction of photos were gone before the bucket was filled |

**Overlap with MONET.** MONET (`jasperai/monet`) is not independent of YFCC. In its 19.34M pool, CommonCatalog CC-BY, which is built from YFCC100M, is 10.5% (2.04M rows). Megalith-10M, a separate Flickr CC0 and public-domain scrape, is 8.0%. In a 1.46M-URL sample, 17.6% of pool URLs are Flickr-hosted. Flickr URLs contain the photo id, so the overlap can be measured exactly against the metadata.

**Prior embeddings of YFCC** (none meet our needs):
- OpenAI's YFCC15M, an id list only;
- the Big-ANN NeurIPS'23 filtered track (10M CLIP vectors plus tags; whether it carries photo ids is unverified);
- CommonCatalog's BLIP-2 captions for ~70M CC images;
- DINO10B patches (~60M images, no ids).

## Design

**Sample.** 20M photos at random, after exclusions. That is above the 13.01M pool floor in [plan-basemap-benchmark](plan-basemap-benchmark.md), leaving room for roles and family removals. Go to all 99M only if a density ladder needs it.

**Exclusions**, applied before sampling:
- videos;
- photos whose Flickr photo id appears in any MONET URL;
- photos missing from the bucket;
- photos failing a safety filter (DINO10B's source path says `processed_safe`, so its authors filtered too).

Record every excluded id with its reason.

**Representations** (fp16, row-aligned, one pass per image):

| Representation | Dim | Role |
| --- | ---: | --- |
| DINOv3 ViT-L/16 global (CLS) token | 1024 | primary map space |
| DINOv3 mean of patch tokens | 1024 | comparison with pooled DINO10B patches |
| CLIP (match MONET's CLIP-512 model) | 512 | retention twin, text queries |
| SSCD | 512 | duplicate families |

Run cone stats (mean norm of unit vectors) on each representation before mapping. Center and renormalize wherever it is above ~0.3, the threshold where cosine kNN starts mapping the cone instead of content.

**Families.** Group photos by uploader into time windows, then merge in SSCD duplicate clusters, using the same threshold as MONET. Roles are disjoint by family.

**Roles and truth.** Use the same layout as MONET so the corpora compare one to one:
- nested 512K / 2M / 4M training sets;
- dev and test sets of 4,096 queries each;
- a 1M reference holdout;
- projection sets at 2× the training size;
- exact top-15 truth in each space;
- B15, B250 and B2000 metrics.

**Readable side.**
- 256 px thumbnails in the MONET packed-blob format (read through `lsvoxel.monet_thumbs`).
- Captions: CommonCatalog BLIP-2 captions where the photo is covered, otherwise title, tags and description.
- Geo and date as free side labels, which MONET lacks.
- Per-photo license kept with each row. Viewers that leave gsv show only licenses that permit it.

## Phases and gates

| Phase | Work | Cost | Gate to continue |
| --- | --- | --- | --- |
| P0 Metadata | Pull the 65.6 GB SQLite to /data. Parse it to parquet (id, hash, user, date, license, geo, text). Count licenses and the MONET overlap by photo id. | CPU, ~1 h download | overlap measured; ≥ 25M eligible photos after exclusions |
| P1 Pilot, 100K | Async downloader (aiohttp or s5cmd). Encoder pass for DINOv3, CLIP and SSCD. Cone stats. Intrinsic dimension and contrast against MONET and DINO10B. | ~1 GPU-h, ~10 GB | sustained ≥ 400 images/s download, or an accepted longer schedule; GPU ≥ 800 images/s; no encoder output checked only by call success (assert on shapes and values) |
| P2 Build, 20M | Stream, decode, embed and thumbnail in one resumable pass with flock GPU claims, under a systemd unit. Originals are discarded. | ~26 h download at the measured rate (less if P1 is faster), ~5–6 GPU-h (estimate), ~240 GB | row counts, hashes and per-shard completion records match; ≤ 1% failed fetches |
| P3 Admission | Families, roles, exact top-15 truth and ruler panels. Register it as a condition beside MONET in [benchmarks](../research/benchmarks.md). | CPU plus a little GPU | role disjointness audited; pilot B15 for the champion recipe in range |
| P4 Patch layer (optional) | Only if DINO10B image ids and patch positions are released. Join its patches to these images and build the parts-of-items condition. | depends on release | ids join to ≥ 95% of the DINO10B images |
| P5 Full 99M (optional) | Only for density ladders past 20M. | ~5.5 days download, ~1–1.5 GPU-days, ~400 GB embeddings, ~790 GB thumbnails on /archive | a concrete experiment that needs it |

GPU estimates assume about 61 GFLOPs per image for ViT-L/16 at 224 px. They are not yet measured on the 5090, and P1 measures them. The download is the bottleneck and overlaps the GPU work.

## Storage (fp16 embeddings)

| Item | 20M | 99M |
| --- | ---: | ---: |
| Metadata parquet | ~15 GB | ~15 GB |
| DINOv3 global + mean patch | 82 GB | 406 GB |
| CLIP-512 + SSCD-512 | 41 GB | 203 GB |
| Thumbnails 256 px | ~160 GB | ~790 GB |
| Truth, roles, panels | ~5 GB | ~10 GB |
| **Total** | **~300 GB** on /data or /data2 | **~1.4 TB**, thumbnails on /archive |

Nothing goes on the root disk. Check live `df` first: /data had 535 GB free on 2026-11-12.

## Risks

- **Licensing.** YFCC licenses vary from CC-BY to NC and ND. Research use is fine. Anything shown off gsv must filter by license. The DINOv3 model license also needs checking before release of derived vectors.
- **Bucket availability.** The bucket dates from 2019. It works today but could change, so P0 should land the metadata first.
- **Distribution skew.** The photos are 2004–2014, skewed toward Western users, with many personal snapshot bursts. That skew is the point (a different distribution), but it should be reported.
- **Overlap leakage.** Exclusion by photo id misses re-uploads of the same picture under new ids. An SSCD check against MONET's pool closes most of that.

## Open decisions for the owner

1. Sample size: 20M (recommended) or all 99M from the start.
2. Whether to restrict to commercial-use licenses so viewers can be public, at the cost of a smaller pool.
3. Whether to ask the DINO10B authors for an image-id and patch-position sidecar, which is needed for P4.
4. Which CLIP model serves as the twin: match MONET exactly, or use a newer one.

## Restart checklist

- [ ] Re-probe the bucket (list `data/images/` and fetch a few images).
- [ ] Check `df` on /data, /data2 and /archive against the storage table.
- [ ] Re-read the current benchmark rules for any size or role changes.
- [ ] Confirm the GPU backlog and claim rules so P2 doesn't collide with other work.
