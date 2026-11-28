# DINO10B: a validation case for the basemap, not a MONET-level benchmark

**November 12, 2026.** [DINO10B](https://swannbessa.github.io/blog/dino10b/) is 10 billion DINOv3 ViT-L/16 patch vectors (1024-d uint8, L2), released as nested prefixes from 100K to 10B, with exact top-10 truth at every prefix. We probed it on gsv and found it unsuitable as a benchmark on par with MONET. It lacks the metadata our benchmark rules need, and its unit is a patch rather than an item. It is a useful **validation and stress case** for the parts of the pipeline that need only vectors and exact neighbors: e-means and centroid layers, scale laws, ANN/graph recall, and behaviour in high intrinsic dimension.

## What the dataset is

| Property | Value |
| --- | --- |
| Encoder | `facebook/dinov3-vitl16-pretrain-lvd1689m`, patch tokens |
| Source | about 60M YFCC100M images × 196 patches, hash-deduplicated, block-shuffled |
| Format | `.bvecs`: int32 dim header + 1024 uint8 per record; 50 chunks × 200M rows × 205.6 GB (10.3 TB total) |
| Subsets | nested prefixes 100K … 10B |
| Queries | 100K held out (`queries_clean.bvecs`) plus 99M training queries |
| Ground truth | top-10 L2, int64 `.npy`, one per prefix (8 MB each) |
| Metadata | **none**: no image id, patch position, caption or label |
| License | README is silent; the paper says CC-BY 4.0 |
| Access | `https://dl.fbaipublicfiles.com/large_objects/dino_vitl_10B/`; supports HTTP range; about 56 MB/s from gsv |

## What we measured (probe of 1M base + 100K queries + remote NN fetches)

Data: `gsv:/data/latent-basemap/dino10b-probe-20261111/` (`compare_geometry.json`, `profile_slim.json`, `remote_nn_*.npy`).

### Geometry versus MONET DINOv2-g/14 (1M rows each)

| Measure | DINO10B raw | DINO10B centered+unit | MONET raw unit | MONET centered |
| --- | ---: | ---: | ---: | ---: |
| Intrinsic dim (NN1 scaling 100K→1M) | 27.7 | 28.0 | 15.5 | 16.2 |
| Contrast NN1 / random | 0.575 | 0.580 | 0.429 | 0.431 |
| Contrast NN15 / random | 0.645 | 0.651 | 0.523 | 0.523 |
| NN1 / NN15 | 0.891 | 0.890 | 0.820 | 0.824 |
| Cone (unit mean norm) | **0.986** | 0.004 | 0.142 | 0.001 |
| PCA dims for 50/80/90% | 94/377/588 | 92/375/587 | 205/632/924 | 203/630/923 |
| Participation ratio | 145 | 143 | 464 | 458 |

DINO10B is the harder space to map. Its intrinsic dimension is about 1.8× MONET's. Neighbours are less distinct from random pairs, and the 15 nearest sit at nearly the same distance. That makes it a tougher test of B15-style retention. The raw cone (0.986) comes from the uint8 offset (byte mean 112, per-dimension means 95 to 136). Centering removes it.

### Scale and truth checks

- Median NN1 L2 shrinks with prefix size: 495.5 at 1M, 458.1 at 10M, 360.2 at 10B. The random-pair median is 860.8. Even at 10B, near-duplicates are rare: 0.3% of queries have an NN1 below 10% of the random distance. Distances follow a smooth power law, so the scale ladder has no plateau or regime break.
- The released truth is exact. Our brute-force raw-L2 search reproduces `gt_1M` with top-10 recall 1.000 and NN1 match 1.000 over 500 queries.
- The prefixes are uniformly shuffled. The share of truth ids below 1M is 0.0997 at 10M and 9×10⁻⁵ at 10B, matching the expected 0.1 and 10⁻⁴.
- No exact duplicate rows exist in 1M, and no query or 200K training-query row appears in the 1M base. Training queries have the same NN1 distribution as test queries (median 496.0 vs 495.8), so the 99M training queries are a usable second query pool.
- **Metric matters.** Raw cosine agrees with L2 on 97.5% of top-10 neighbors. Centered cosine, our usual convention after cone checks, agrees on only 87.9%. If we run on centered vectors, the released truth is approximate, and we must compute our own top-15 (cheap at ≤10M).

## Why it is not a MONET-level benchmark

Our benchmark rules ([plan-basemap-benchmark](../../guides/plan-basemap-benchmark.md)) require roles to be disjoint by document family, exact top-15 truth, a CLIP or human-legible twin for retention, and a pool of at least 13.01M rows. DINO10B meets only the size requirement.

1. **No item or family ids.** Patches from one image cannot be kept together, so roles cannot be split by image. With about 167 surviving patches per image, a 13M pool holds about 0.22 siblings per patch. The leak is small on average, but its pattern is invisible and cannot be audited, and sibling patches are exactly the near-neighbors B15 rewards.
2. **Nothing to read.** There are no thumbnails, captions, labels or CLIP twin. Without them we cannot run CLIP retention, label purity, the human review pass or the task study. MONET carries thumbnails, SSCD families, captions and a row-aligned CLIP-512 twin.
3. **Wrong unit.** These are patch vectors, not item embeddings. A patch map answers a different question from the image and text maps in the eight-condition matrix.
4. **Different metric and dtype.** Uint8 L2 is not our unit-cosine convention, and the released truth covers top-10 L2 only.

## How to use it

In priority order:

1. **Scale-law and density stress test (recommended first).** Take nested 1M → 10M → 100M prefixes: about 1 GB, 10 GB and 103 GB on `/data`, roughly 30 minutes of download for 100M. Fit the champion recipe and the ruler centroid layer (net3) at each size. Score B10 against the released raw-L2 truth, and our own centered top-15 at ≤10M. This is a clean, leak-free test of retention vs. N at intrinsic dimension 28, where MONET and MiniLM sit near 16. It tells us whether the forecasts in G3/G5 hold in a harder space.
2. **ANN and graph-builder recall at 100M.** Measure cuVS / IVF-PQ / e-means-IVF candidate graphs against exact truth for free. Use it to probe the pq32 code ceiling from G5. Codes lose more in a space with a participation ratio of 145 and NN1/NN15 of 0.89, so this is a natural place to test the untested pq64 and sq8 levers.
3. **e-means paper parity (low cost, low priority).** Ruler Part D already ran Triton spherical e-means on the 5090. A 1M/10M DINO10B run with the paper's settings (divide=4096, query split `RandomState(1234)`) would confirm our build reproduces the paper's numbers. Do it only if Part D's results come into question.
4. **Optional patch-map analogue.** DINO10B could model the "many correlated vectors per item" regime of token maps, but without image ids we cannot measure how siblings cluster. This is not worth doing unless image ids are published.

Do **not**:

- download the full 10.3 TB (two days; only `/archive` has room);
- add DINO10B to the eight-condition benchmark matrix;
- report its numbers alongside MONET's as the same kind of evidence.

**If the authors release image ids and patch positions**, reconsider. That would enable family-disjoint roles, and YFCC ids lead back to images for a legible twin.

**Follow-up (2026-11-14):** we can embed the YFCC images ourselves. That gives image ids, thumbnails, captions and families, everything DINO10B lacks. The plan is parked in [plan-yfcc-image-corpus-20261114](../../guides/plan-yfcc-image-corpus-20261114.md). MONET overlaps YFCC: CommonCatalog CC-BY, which is built from YFCC100M, is 10.5% of MONET's pool.
