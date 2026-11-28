# E3 worlds: both level-1 cuts built, for flying side by side

**Built 2026-11-22, 3:35 to 4:35 PM Eastern, on gsv (CPU only); checked on studio** (Chrome on Metal, plus the phone-sized emulation). This was the owner's decision at the E3 gate ([e3-c18-cuts.md](e3-c18-cuts.md)): build both level-1 cuts. Code is on branch `tiles-20261122`:

- `pipeline/cluster/e3_world_labels.py`, `monet_world_e3.py`, `e3_world_aux.py`;
- `monet_flat.py`, which now takes a level-2 label file;
- `proto/cluster/e3-check.cjs`.

## Fly them

| world | tier | link |
| --- | --- | --- |
| skeleton cut, three levels | mobile | http://gsv.local:8800/hunt-lab/tiles-proto-e3-mobile/#world=world-monet-v1-e3skel |
| Voronoi cut, three levels | mobile | http://gsv.local:8800/hunt-lab/tiles-proto-e3-mobile/#world=world-monet-v1-e3dbal |
| skeleton cut, flat 1,841 | web | http://gsv.local:8800/hunt-lab/tiles-proto-e3-web/#world=world-monet-v1-e3skel-flat |
| Voronoi cut, flat 1,805 | web | http://gsv.local:8800/hunt-lab/tiles-proto-e3-web/#world=world-monet-v1-e3dbal-flat |

**Switching between worlds:**

- **N** cycles today's three-level world (`world-monet-v1-leaf16`) → e3skel → e3dbal → leaf18 … It keeps your place through each world's `twins`, which hold today's world and the other E3 world. Going from leaf16 into an E3 world starts at its top, because leaf16 has no twins to the new worlds and was not edited.
- **The "clustering" menu (K)** lists all four new worlds beside the existing ones.
- **Checked by script on studio:** e3skel → e3dbal → leaf16 → e3skel, each switch landing at the matching container.

**Not built, to save disk:** the desktop tier and the Electron bundle.

## Fixed rules (committed before the run, `c7a79a3`)

- **Level 1:** exactly the E3 arrays as scored.
  - `c18-L-skel-cos-p1q0-150-m16k`: 147 containers, sha256 `278cd162…ca9ac05`.
  - `c18-D-map-bal-150-m16k`: 138 containers, sha256 `38a11cd8…b3701a`.

  The full hashes are in each world's README.
- **Level 2:** inside each container, its 2^18 centroids, cut by mass-weighted 3D k-means on map position (n_init 2, seed 0, the same call as E3's scored `--l2-kmeans`) into `max(2, round(2049 × share))` parts.
  - Then the minimum-size merge: a sub-container under **0.3 × the world's mean sub-container size** joins the sub-container in the same container it shares the most 3D 15-NN edges with (else the nearest centre), smallest first, into non-dwarfs only. The threshold came to 2,831 and 2,839 images.
- **Leaves:** inside each sub-container, its 2^18 centroids, cut by mass-weighted 3D k-means (n_init 1, seed 0) into `round(mass / 255)` parts. 255 is the mean leaf of `world-monet-v1-leaf16` (19.3M / 75,661). A leaf never crosses a sub-container.
- **Pictures:** 4 per leaf, taken from the leaf's 8 members nearest its mean PCA-768 vector, using only rows that have a thumbnail.

The merge removed 208 and 238 small sub-containers, so the worlds have **1,841 and 1,805 sub-containers, not about 2,049**. The rule was fixed beforehand and applied as written.

## What was built

| | e3skel | e3dbal | today (leaf16) |
| --- | ---: | ---: | ---: |
| containers (min / median / max images) | 147 (35.7K / 124K / 309K) | 138 (39.7K / 130K / 297K) | 145 (36K / 126K / 312K) |
| sub-containers (min / median / max) | 1,841 (2,834 / 9,082 / 43,450) | 1,805 (2,848 / 9,224 / 43,591) | 2,049 (232 / 8,932 / 35,161) |
| leaves (min / median / mean / max) | 75,842 (6 / 183 / 255 / 3,737) | 75,806 (7 / 182 / 255 / 3,737) | 75,661 (1 / 210 / 255 / 1,609) |
| images in leaves over 300 | 60.9% | 61.1% | 51.6% |
| leaves with no picture | 0 | 0 | |
| images without a thumbnail (never pictures) | 21,703 | 21,703 | |
| world build (wall) | 481 s | 475 s | 6,197 s (2026-11-18) |

Bundles, each with its own README: `gsv:/data2/hunt-lab/cluster/world-monet-v1-e3{skel,dbal}` and `…-flat`.

- **Sidecars:** refs, shapes, faces, map hulls and wrap2 shells, under `proto-aux/*/world-monet-v1-e3*`.
- **Tiles:** mobile 229 and 224 MB (top level plus every sub-world); web 243 and 239 MB (the flat worlds).
- **Layout:** the flat worlds carry a precomputed `tilesLayout` (spacing took 2.7 and 2.6 s in the page).

## Level-2 scores (E3 scorer), beside the E3 level-2 table

| level 2 | k | true-15 | top-0.1% | cohesion | home | fill | one piece | wrap | purity | size min / median / max | Gini |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| today-l2 (labels-l2) | 2,049 | 79.37 | 33.14 | 0.6877 | 56.1 | 1.38 | 0.3% | 5.71 | 42.8 (29) | 232 / 8.9K / 35K | 0.293 |
| E3: L-skel-cos → kmeans (no merge) | 2,049 | 77.44 | 32.60 | 0.6525 | 96.8 | 2.45 | 11.8% | 3.13 | 59.6 (3) | 155 / 8.0K / 42K | 0.358 |
| E3: D-map → kmeans (no merge) | 2,048 | 77.14 | 32.23 | 0.6489 | 96.1 | 2.37 | 10.1% | 3.22 | 59.3 (3) | 155 / 8.0K / 42K | 0.364 |
| **e3skel, as built (merge added)** | 1,841 | 77.67 | 32.98 | 0.6488 | 96.3 | 2.51 | 12.4% | 3.08 | 60.1 (3) | 2,834 / 9.1K / 43K | 0.308 |
| **e3dbal, as built (merge added)** | 1,805 | 77.44 | 32.77 | 0.6433 | 95.5 | 2.50 | 13.0% | 3.12 | 60.3 (3) | 2,848 / 9.2K / 44K | 0.310 |

The merge removed every sub-container under about 2.8K images, brought Gini down from 0.36 to 0.31, and nudged every other number up by a small amount.

## Names read (Haiku 5.5, the same 15-lowest-cohesion check as E3)

The read uses the new sub-container names. A container counts as a join when it holds two plainly unrelated subjects, named or present at about 10% or more.

**e3skel: 4 of 15.**

- 76 "Decorative throw pillow products": with beetles, Lepidoptera and lobster.
- 34 "Photographed stone and bronze sculptures": with 13% night fireworks.
- 99 "Paper craft decorations": bows, Christmas trees, photo collages and gemstones.
- 37 "Fitness workout exercise poses": with 11% children on playgrounds and 10% crowds.

**e3dbal: 3 of 15.**

- 86 "Craft and makeup supplies".
- 43 "Beach-themed home decor products": 23% honey bees, 19% throw pillows, lobster and scallops.
- 108 "Cemetery statue sculptures outdoors": with 16% Minecraft brick scenes.

Notes:

- **The same weak spots show in both worlds:** the "decor products with insects and seafood" region and the "statues with an unrelated neighbour" region. That points to the map placing them together, not to either cut.
- **Against E3's read of the same level-1 cuts** (2 of 15 and 3 of 15, using today's sub-container names), the finer new sub-container names expose one more join in the skeleton cut.
- **The pre-registered category rule** (E3) is unchanged for these level-1 arrays: 31.3% for e3skel and 27.5% for e3dbal, against 28.3% today.
- **Smaller oddities:** dbal 9 "Metal hardware" holds 8% wooden chests; skel 33 "gadgets" holds 7% grand-piano pianists.
- **Every container and sub-container is named** (0 missing), and all names are distinct within each run.

## Measured on studio

**Mobile tier**, three-level worlds:

| | e3skel desktop size | e3skel phone emulation | e3dbal desktop size | e3dbal phone emulation |
| --- | ---: | ---: | ---: | ---: |
| ready | 0.9 s | 5.3 s | 0.8 s | 5.3 s |
| bytes before flight | 3.20 MB | 3.08 MB | 3.10 MB | 3.10 MB |
| fps at the top level (min / median) | 60 / 60 | 60 / 60 | 60 / 60 | 60 / 60 |
| largest container: entered, bytes, fps | 1 (309K, 31 subs): 0.25 s, 4.5 MB, 60 | 1.27 s, 4.0 MB, 60 | 36 (297K, 29 subs): 0.24 s, 3.4 MB, 60 | 1.27 s, 3.4 MB, 60 |
| smallest container | 144 (36K, 3 subs): 3.5 MB, 60 | 4.4 MB, 60 | 134 (40K, 3 subs): 4.5 MB, 60 | 4.5 MB, 60 |
| a sub-container opened (leaves) | yes, 60 fps | yes, 60 | yes, 60 | yes, 60 |
| names on every cluster | 147 / 147 (31 / 31 inside) | yes | 138 / 138 | yes |
| total for the whole check | 12.2 MB | 12.4 MB | 11.9 MB | 11.7 MB |

**Web tier**, flat worlds, with the 60 s route through 12 clusters:

| | e3skel-flat desktop size | phone emulation | e3dbal-flat desktop size | phone emulation | today (leaf16-tiles, earlier) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ready | 0.9 s | 8.5 s | 0.8 s | 8.4 s | 0.8 s |
| bytes before flight | 6.48 MB | 6.48 MB | 6.41 MB (a 13.0 MB run caught a mid page before "ready") | 6.41 MB | 5.96 MB |
| after a minute of flying | 41.3 MB | 41.3 MB | 41.9 MB | 41.9 MB | 41.7 MB |
| tile GPU memory | 59.5 MB | | 56.7 MB | | 61.7 MB |
| fps in flight (min / median) | 58 / 60 | 60 / 60 | 56 / 60 | 56 / 60 | 58 / 60 |

- **Largest and smallest cluster in the flat worlds:** e3skel 802 (43K images) and 746 (2.8K); e3dbal 217 (44K) and 763 (2.8K).
- **Opening each:** 3.4 to 7.0 MB, 60 fps.
- **Errors:** the only 404 is `favicon.ico`.
- **Signs and names** show in the screenshots (`gsv:/data2/hunt-lab/cluster/shots/tiles/e3w/`).

## What differs between the two when flown

- **Shell shapes:** from E3's level-1 scores, which are the same arrays as built here.
  - e3skel: one piece 50.3% of containers, wrap 2.31, fill 5.42%. Its containers follow density valleys, so they are less convex (aspect p90 2.0, median 1.45).
  - e3dbal: one piece 46.4%, wrap 2.86, fill 5.08%. Its shells are rounder Voronoi cells.
- **Home:** 86.6 for e3skel against 97.0 for e3dbal. In e3skel, about one image in seven sits nearer another container's centre than its own.
- **Leaving a container by crossing a nearby boundary.** Measured on a 1M-row sample, each row with its 15 nearest rows on the map:

  | cut | neighbour pairs crossing a container boundary | rows with at least one such neighbour |
  | --- | ---: | ---: |
  | today 145 | 15.5% | 42.6% |
  | b98 | 15.8% | 42.9% |
  | **e3skel L1** | **0.06%** | **0.20%** |
  | **e3dbal L1** | **0.06%** | **0.25%** |
  | today's sub-containers | 30.7% | 67.8% |
  | e3skel L2 | 0.69% | 2.10% |
  | e3dbal L2 | 0.71% | 2.15% |

  Both E3 worlds remove the scattering that made today's containers interleave (a 250-fold drop at level 1). They are equal on this measure; the difference between them is shape and home, not contiguity.
- **Visible from the scripted top views:** e3skel's containers look more like branching regions, e3dbal's more like packed cells (`*-mobile-desk-top.png`).

## Budget

- **Wall time:** about 75 minutes (3:35 to 4:35 PM Eastern).
- **CPU:** 7.8 core-hours of the 12 ceiling.

  | step | core-hours |
  | --- | ---: |
  | labels and pictures | 0.04 |
  | world builds | 1.5 |
  | sidecars | 0.28 |
  | names (sampling) | 1.34 |
  | mobile tiles | 1.88 |
  | web tiles | 2.77 |
  | checks and interactive work | about 0.1 |
- **GPU:** 0; the lease was not taken.
- **Disk:** 3.3 GiB new (worlds and flats 2.0 GiB including sidecars, tiles 0.93 GiB, labels 0.2 GiB, naming sheets 0.39 GiB) of the 10 GiB ceiling.
  - `/data2` free went from 246 to 201 GiB. Most of that drop is another session's `openalex-search-20261122` writes, not this build.
- **Dollars:** $1.988 of $2.00.

  | step | cost |
  | --- | ---: |
  | captions, containers | $0.083 |
  | names, containers | $0.066 |
  | captions, sub-containers (160 px sheets) | $0.818 |
  | names, sub-containers | $1.021 |

  Sub-container sheets were made at 160 px cells instead of 256 to fit the ceiling.
