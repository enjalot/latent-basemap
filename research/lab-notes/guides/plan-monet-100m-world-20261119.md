# Plan: a map world of all 103.8M MONET images

Written 2026-11-19. **Approved by the owner on 2026-11-19 with every default in the decision table; D1 answered: host with the 128px thumbnails.** For an executing agent.

**Goal.** One map of the whole MONET corpus (103,816,750 images), built the way the 69.7M working build is built, with the three world levels the hunt prototype already has (about 150 containers, about 2,048 sub-containers, leaves), and a tested way to place an image that was not in the build.

**What "the three levels we have now" means here.** Two things, and both are kept:
- **Centroid levels:** 2^15, 2^18 and 2^20, the chain `c20-18-15` of the 69.7M build. The finest level stays at 2^20; at 103.8M that is 99 images per centroid (66 today).
- **World levels:** containers, sub-containers, leaves, as in `world-monet-v1`.

## What exists and what is new

| Piece | Today | For this plan |
| --- | --- | --- |
| Rows | Ruler build: 69,722,800 clean references. Hunt worlds: the 19.3M pool | All 103,816,750, less held and sealed rows (67,072 by M1's count) |
| Vectors | DINOv2 ViT-g 1536-d float16 for all rows (`gsv:/data2/monet/pool-20m/`, `pool-complement-88m/`); PCA-768 copies for the 69.7M and for the pool | PCA-768 for the rows that have none (same frozen PCA, `gsv:/data2/monet/random-dino-6m/pca768-model.npz`) |
| Top | Network N6 (`h/h2/monet/fits/monet-n6000000-w2048-d3-s42/model-u650874.pt`) | Reused as is. No training |
| Centroids | 2^18 and 2^20 fitted on 69.7M | Refitted on the full set |
| World | 145 containers, 2,049 sub-containers, leaves at 2^16 or 2^18, on 19.3M | Same recipe on the full set, leaves at 2^18 or 2^20 |
| Pictures | 256px WebP thumbnails for all 103,816,750 images on gsv (`gsv:/data2/monet/pool-20m-thumbs256`, 828 GB; the folder name is historical); a 128px copy of all of them already on R2 | Unchanged. See "Images" and "Hosting" below |

## Steps

Outputs go under `gsv:/data2/latent-basemap-research/ruler-20261109/n/monet-104m/`. Code extends `experiments/ruler_20261109/m1.py` (the pool world) and `h2.py` (the 69.7M build); the lab side extends `pipeline/cluster/monet_world.py` and `proto/cluster/build_monet_aux.py` in `gsv:~/code/latent-hunt-lab`.

| Step | What | Forecast |
| --- | --- | --- |
| N0 | **Disk and inputs.** Record free space; find which PCA-768 stores already exist (the 69.7M head and staged tail, the pool copy under `m/hunt-monet/`); list the rows with none. Forecast storage before anything is written. | minutes |
| N1 | **Rows and roles.** One row order for the whole corpus (pool first, then complement, as `vector-sources.json`). Drop every row in a held, sealed or query role, by identity, before any vector is read (M1's C1 rule). Hold out a further 100,000 rows, drawn uniformly, as "new images" that no fit and no map ever sees. Draw 4,096 development queries from the kept rows. | minutes, CPU |
| N2 | **PCA-768** for the rows that lack it, float16, digests recorded. | about 20 CPU-minutes; up to 130 GB |
| N3 | **Centroids:** spherical e-means, 3 epochs, at 2^15, 2^18 and 2^20, plus one centroid per 500 rows (about 207,000) for containers. | about 1.5 GPU-hours |
| N4 | **Search:** every row's exact 15 nearest 2^20 centroids; each 2^20 centroid against 2^18, each 2^18 against 2^15; the queries' exact top 0.1%. | about 2 GPU-hours; ids 6.2 GB, truth 1.7 GB |
| N5 | **Map:** N6 positions the 2^15 centroids; chain down with 15 parents at radius 0.45; every row placed among its 15 nearest finest centroids (`micro_source10`). | about 45 minutes on 12 processes; positions 1.25 GB |
| N6 | **Client file:** pq64 codes, positions and codebook for the 2^20 centroids, plus float16 vectors for the rerank. | same size as today: 80.5 MB file, 1.6 GB of vectors, about 77 KB fetched per lookup |
| N7 | **Scores,** on the 4,096 queries: the wider score at 15 / 100 / 400 / 2,000 / 10,000 neighbors, shares at 0.1% and 1%, B15, against the network alone and against the 69.7M build's numbers. | about 15 GPU-minutes |
| N8 | **New images.** Place the 100,000 held-out rows through the client path only (pq64 shortlist of 50, rerank, placement). Score how many of their exact 15 nearest centroids the lookup finds, and how far each lands from where exact placement puts it. Then the same for the 34M rows the 69.7M centroids never saw, using the old centroid file, as a second and larger test. | under 30 GPU-minutes |
| N9 | **World:** Leiden over the 207,000 centroids with the balance rule, target 150; the nested level at about 2,048; leaves from the 2^18 centroids (about 400 images) and from the 2^20 centroids (about 100), with M1's split and merge rule. Travel, spread and home per container (C8). | about 1 hour CPU for containers; leaves are the slow step (M1: 56 minutes per leaf set at 19.3M; not timed at this size) |
| N10 | **Bundles for the prototype:** `world-monet-104m-leaf18` and `-leaf20`. Sizes, counts and pictures from all rows. Thumbnail refs use the full store's `(shard, local row)` key. The 159,617 images whose source failed to decode (0.15%) have no picture and are never chosen as a leaf's pictures. | CPU; bundle sizes not known, see risks |
| N11 | **Check on studio** (Chrome on Metal): top level, a large and a small container, a sub-container at both leaf sizes, 60 fps, download sizes. | CPU on gsv |
| N10b | **Original URLs for the complement** (`url`, `width`, `height` per row, as `pool-20m-urls`), then a check of whether 10,000 sampled URLs still resolve. Network only, no GPU. | about 30 minutes; about 4 GB |
| N12 | **Records:** one learning page, a `build.json` beside the 69.7M one, log entries, local commits. | |
| N13 | **Prepare the R2 publication, dry run only:** the file list with sizes, every file under 1 GB, the bundle's thumbnail refs checked against the R2 128px manifest. Stop for the owner before any upload. | CPU |

**Totals (forecast).** About 4.5 GPU-hours, under 150 GB of new storage on `/data2` (130 of it the PCA-768 copy, which can be deleted or moved to `/archive` afterwards). `/data2` has 540 GiB free against a 300 GiB floor. Ceilings to hold the run to: 8 GPU-stage hours, 100 CPU-core hours, 160 GiB.

**GPU rules** carry over from the recovery: every job under the lease, the fail-closed memory wait, torch capped at 26 GiB per process, one GPU job at a time, stop and report at under 1 GB free.

## What we would expect

- **Near and middle range like the 69.7M build** (99.4 / 97.2 / 91.4 at 15 / 100 / 400). The method is unchanged.
- **Slightly less fine detail.** At 99 images per centroid the exact-15 score should fall between the 69.7M build's two measured points: 13.4 at 66 per centroid and 7.7 at 266.
- **New images.** On MONET the client lookup found 57% of the exact 15 nearest centroids at 2^20 with the older 32-byte codes, which is why the build moved to 64-byte codes. N8 measures the 64-byte path on rows the build never saw; no such number exists yet.

## Trade-offs and decisions for the owner

| | Decision | Default |
| --- | --- | --- |
| D1 | **Picture size when hosted.** 128px for every image is already on R2. 256px exists on gsv only. | Host with the 128px store. Uploading the 256px store adds 828 GB (about $12 a month). See "Hosting". |
| D2 | **Finest level.** 2^20 keeps the client file at 80.5 MB. 2^21 would recover fine detail (16.6 against 13.4 exact-15 at 69.7M) and double the file. | 2^20, as the owner said. |
| D3 | **World sizes.** With 150 containers and 2,048 sub-containers, a container holds about 690,000 images and a sub-container about 50,000 (9,000 in the 19.3M world), so a sub-container has about 125 or 500 leaves. | Keep 150 and 2,048 and see how it flies. The alternative is about 10,000 sub-containers to keep their size as it is today. |
| D4 | **Refit or reuse the centroids.** Reusing the 69.7M centroids skips N3 and makes the 34M extra rows a pure growth test. | Refit (1.5 GPU-hours) for the product map; N8 still runs the growth test with the old file. |
| D5 | **Top.** The existing network, or a 25-minute network trained on the new 2^15 centroids. | The existing network. On MONET it is the better top at 10,000 neighbors (64.7 against 63.4). |

## Images: what we have and what "full resolution" can mean

Checked on disk and on R2 on 2026-11-19. An earlier draft of this plan said only the 19.3M pool had thumbnails; that was wrong (it came from a log entry written the day before the full pull finished).

| Size | Coverage | Where | Note |
| --- | --- | --- | --- |
| 128px WebP | all 103,816,750 | R2, `https://assets.latent.download/monet/thumbs/full-128-20260908a/` (293.5 GB, live, read by byte range) | Published for latent-craft |
| 256px WebP | all 103,816,750 | `gsv:/data2/monet/pool-20m-thumbs256/shards/` (10,880 blobs, 828 GB, about 8 KB an image) | Streamed from the Hub on 2026-09-05; 159,617 failed decodes (0.15%) |
| 384px | all | Only inside `hf:jasperai/monet` (6.7 TB of parquet). Not stored here | The largest size the dataset ships. A full re-stream is about 32 hours at the earlier rate and about 1.9 TB (estimate), which fits on `/archive` |
| Original image | crawl sources only | A URL to the source site | 87% of pool rows carry a URL (16,852,836 of 19,344,847). Synthetic sources (13.4% of the complement) have none: 384px is the largest that exists for them |

- **Link out to the original:** the URL table exists for the pool only (`gsv:/data2/monet/pool-20m-urls/`, 874 MB). Pulling it for the other 8,865 shards is about 30 minutes at the earlier rate and about 4 GB (estimate). Step N10b does this.
- **Not known:** how many of those URLs still resolve. They point at the open web (LAION, COYO, CC12M, Megalith, CommonCatalog). Measure a sample of 10,000 before promising a "full size" button.

## Hosting: what goes on R2 to make it playable

latent-craft already serves MONET from the R2 bucket `latent-craft` at `assets.latent.download`, so the largest piece is in place.

| Piece | Size | On R2 today | Monthly storage at $0.015/GB |
| --- | ---: | --- | ---: |
| 128px thumbnails, all images | 293.5 GB | yes | $4.40 |
| Thumbnail offsets | 0.83 GB | yes | $0.01 |
| World bundle, leaves of about 400 | about 3 GB (estimate) | no | $0.05 |
| World bundle, leaves of about 100 | about 6 GB (estimate) | no | $0.09 |
| Lookup file for placing new images | 80.5 MB, plus 1.6 GB of vectors read by range | no | $0.03 |
| Original-URL table, all rows | about 5 GB (estimate; 1.9 GB as published for the pool) | pool only | $0.08 |
| **New, required** | **about 11 GB** | | **about $0.20** |
| Optional: 256px thumbnails | 828 GB | no | $12.42 |

- **Bundle estimates** scale the 19.3M bundles: about 3.6 KB of baked pictures per leaf (measured on both leaf sizes) and about 18 bytes per image of row lists and thumbnail refs.
- **Traffic:** R2 charges nothing for bytes sent. Reads are $0.36 per million. A cold thumbnail is two reads (a 16-byte offset pair, then the picture), so a visitor who looks at 5,000 pictures costs about a third of a cent. The first 10 million reads a month are free account-wide.
- **What a visitor downloads** (estimates, from the 19.3M world measured on studio): about 5 MB before flight; about 0.8 MB to enter a container; 1 to 3 MB to enter a sub-container, which is larger than today's 0.2 to 0.6 MB because a sub-container holds about five times as many images.
- **Not on R2:** placing a new picture needs the DINOv2 ViT-g model, so it needs a small service with the model (latent-craft's text search runs this way). Everything else is static files.
- **Large files:** on this bucket a first request to a file over about 1.9 GB returned the whole object, not the range. Keep every bundle file under 1 GB, or add the cache exception latent-craft uses.
- **Publishing is a separate, outward-facing step.** Nothing in N0 to N12 uploads anything. Step N13 prepares the upload and stops for the owner.

## Risks and things not known

- **Placing a real new image needs the encoder.** The map is in DINOv2 ViT-g space reduced by a fixed PCA. A new picture has to go through that model (about 1.1 billion parameters) before the 77 KB lookup. That means a server with the model, not the browser. This plan tests placement from vectors; it does not build the service.
- **Bundle size.** The 19.3M leaf-18 bundle is 1.3 GB at 292,343 leaves. A million leaves could be several GB of picture atlases. Forecast it in N10 before writing, and cap pictures per leaf if needed.
- **A third of images sit far from their container's center** on either existing MONET map (C8). A bigger collection will not improve that.
- **Nothing here has run above 69.7M rows on MONET.** The largest chained build of any kind is MiniLM at 84.7M.
- **Sealed rows stay closed.** Scores use development queries only.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-monet-100m-world-20261119.md
steps N0 to N12, with the defaults in its decision table unless the owner's
answers are written beside them.

Read first: that plan; m1-learning.md, h2-learning.md, i1-learning.md and
k1-learning.md in latent-labs/research/campaigns/basemap-ruler-20261109/;
guides/plan-hunt-monet-world-20261117.md (lab steps); and the standing rules
at the end of guides/plan-basemap-ruler-and-reference-layer-20261109.md.

Ceilings: 8 GPU-stage hours, 100 CPU-core hours, 160 GiB new, keeping 300 GiB
free on /data2 and 400 GiB on /data. Forecast storage in N0 and again before
N2 and N10. If a step's forecast breaks a ceiling, skip it, say so, carry on.

GPU: every job under the lease with the fail-closed wait and the 26 GiB torch
cap; one GPU job at a time; long jobs through systemd-run --user; stop and
report at under 1 GB free while allocating or on any nvidia_uvm, soft lockup
or general protection kernel line.

Roles: development queries only. Drop held, sealed and query rows by identity
before reading vectors. The 100,000 new-image rows are never fitted or placed
except in N8.

Score every map at 15, 100, 400, 2,000 and 10,000 neighbors and at 0.1% and
1% of the collection. Persist centroids, neighbor ids and positions. Write
the learning page and log entries as each step ends. Local commits only.
Do not change the prototype's default world or hub/hub.json.
N13 is a dry run: upload nothing. Stop after N13 and report: the score table against the 69.7M build, the
new-image test, world sizes and picture coverage, download sizes on studio,
GPU hours and disk against the ceilings, and what was skipped.
```
