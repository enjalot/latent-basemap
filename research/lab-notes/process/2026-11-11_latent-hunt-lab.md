# 2026-11-11 — latent-hunt-lab: two-level world studies (grid vs clusters)

**Machine:** GSV (CPU only; GPU was held by the basemap ruler job)
**Hub:** http://gsv.local:8800/hunt-lab/
**Repo:** `gsv:~/code/latent-hunt-lab` (local commits, no remote). Brief for agents: `AGENTS.md`.
**Data:** `gsv:/data2/hunt-lab/` (14 GB), served at `http://gsv.local:8800/hunt-lab/data/`.

Owner asked to prototype a two-level Latent Hunt map two ways and compare: a coarse grid of
big blocks, or 100–200 clusters; in both you shrink and fly into a container and arrive in a
fresh UMAP of its contents. Run as parallel subagents: scale substrates, grid study, cluster
study, rendering/transition study, then two prototypes and two moonshine articles.

## Assets

| what | where |
| --- | --- |
| Scale substrates (BL 1.08M, MONET 2M/12M/19.3M/104M, OpenAlex 2M/24.26M; coords in [0,1]³) | `gsv:/data2/hunt-lab/scale/README.md` |
| Grid study + bundle (375 blocks, 86,328 leaves) | `gsv:~/code/latent-hunt-lab/studies/grid/README.md`, `gsv:/data2/hunt-lab/grid/world-v1/` |
| Cluster study + bundles (e-means k=150, balanced Leiden 171, EVoC 126 + 200 motes) | `gsv:~/code/latent-hunt-lab/studies/cluster/README.md`, `gsv:/data2/hunt-lab/cluster/world-v1{,-leiden,-alt}/` |
| Rendering study + shared three.js modules | `gsv:~/code/latent-hunt-lab/studies/render/README.md`, `gsv:~/code/latent-hunt-lab/proto/shared/` |
| Prototypes | http://gsv.local:8800/hunt-lab/grid-proto/ , http://gsv.local:8800/hunt-lab/cluster-proto/ |
| Articles (moonshine still, on /data2 with symlinks) | http://gsv.local:5200/ (`hunt-grid`), http://gsv.local:5201/ (`hunt-cluster`) |
| Galleries | http://gsv.local:8800/hunt-lab/{grid,cluster,render}-gallery/ |

## Findings (BL N = 1,080,814 unless stated)

Grid
- Recommended: fresh 3D UMAP (PCA96, min_dist 0.6), uniform G=12, T=10 → 375 blocks; interiors
  are per-block 3D UMAPs blended half-way to equal-mass, ~12-image leaves.
- min_dist is the density dial: coarsening the existing map to G=12 gives a typical block of
  35K (max 93K) in 8 islands; min_dist 0.6 gives 9.2K (max 25K) in one mass, at the cost of
  same-block neighbour recall 83% → 64% (about ten points even at equal block size).
- T is cosmetic at G=12 (38 blocks, 160 images). 74% of images sit in fully enclosed blocks;
  drawing cubes at 55% of the cell raises blocks in view 24 → 76 (ray proxy, not rendered).
- Block count is set by G, not N (209 → 333 at G=12 from MONET 2M to 104M); blocks are very
  unequal at scale (104M, G=12: median 46K, largest 3.04M). A third level is forced between
  2M and 19M.

Cluster
- e-means (faiss-cpu 1.16) equals Lloyd at k=150 (68% neighbours kept, cohesion 0.673) in
  13.5 s vs 136 s; seed ARI 0.54.
- EVoC labels 66% of BL as noise at 126 clusters; the noise is scenes/landscapes/portraits,
  the kept cores (ARI 0.92 across seeds) are initials/ornaments/bindings.
- Balanced Leiden kept 75.0% of neighbours vs 68.1% for e-means at the same balance (thin:
  two seeds, one resolution, no path past a few million rows).
- Top level needs its own placement: spheres at old-map means overlap 27–38%; centroid UMAP +
  relaxation gives zero overlap, 82% adjacent to most similar cluster.
- Full-corpus assignment to 2M-trained centroids, k=150: MONET 104M median 654,903 / largest
  2,350,383 (Gini 0.20, 17 min); MONET 19.3M 121,758 / 435,556; OpenAlex 24.26M 156,904 /
  309,557 (Gini 0.13), field purity 51.2% (chance 17%). Two levels hold ~1.67M images.

Rendering
- Top level fits in one 2048² KTX2 atlas: < 0.7 MB wire, 2.7 MB GPU, up to 256 containers.
- Grid look: interior-mapping shader (≈1.7× flat mosaic, flat with count). Cluster look:
  mosaic spheres to a few hundred, impostor discs beyond, "cell" look near only.
- Surface thumbnails: medoids of k-means modes beat random; farthest-point is worse than random.
- Transition: "breach" (world scales 6× around the player; interior is real geometry behind a
  tearing shell, no extra pass), "dive" as fallback.

Prototypes (headless Chromium, software GL only — no phone, no real GPU)
- Grid: 2.51 MB before flight, 89 KB median per entered block; big interiors read as a wall.
- Cluster: 740 KB (e-means) / 852 KB (Leiden) / 1,634 KB (EVoC) before flight, 725 KB median
  per entered cluster; interiors read as places. Wrong-container entry costs ~2.5–3.5 s in both.

## Incident

`gsv:/` filled to 100% mid-run: `~/.cache/uv` is a real directory on `/` again (not the
symlink to `/data/cache/uv`), and `uv run --with` pulled torch/CUDA wheels into it. Removed
the 34 archive entries created that evening (5.8 GB, none mapped by a running process).
Rule now in the lab brief: `UV_CACHE_DIR=/data/cache/uv`, npm cache and `node_modules` on
`/data2`. `uv cache prune` hangs while long-lived `uv run` servers hold the cache lock.

## Open (owner)

Grid vs cluster; solid vs lattice; 64% recall vs hot/cold; fresh layout vs current map;
k=100 vs 150; e-means vs Leiden; wilderness or not; third level vs sampled interiors at
MONET scale. Nothing has been played on a real GPU or phone.

## 2026-11-12 follow-up — F4 on British Library: `world-v1-cleiden`

Ruler F4 (`research/campaigns/basemap-ruler-20261109/f4-learning.md`) suggested 150 containers from
Leiden over centroids with interiors as rescaled global positions. Built on BL 1.08M as a fourth
bundle in the cluster prototype (key `4`): `gsv:/data2/hunt-lab/cluster/world-v1-cleiden/` (README),
http://gsv.local:8800/hunt-lab/cluster-proto/#world=world-v1-cleiden. Full table:
`gsv:~/code/latent-hunt-lab/studies/cluster/README.md`, last section. CPU only.

- Containers: Leiden CPM over 2,048 e-means centroids → 153 clusters, 1,863 / 6,744 / 17,633 images,
  Gini 0.27. True 15 nearest in the same container 70.8% (second seed 71.4%) against e-means 68.1% and
  point-level Leiden 75.0%. The lead over e-means is +2.7 to +3.3, under F4's +8.0 / +5.9.
- Interiors, same 153 containers, share of the true 15 found among the 15 nearest in 3D: fresh
  per-container UMAP 26.0%; existing BL map 14.0%; fresh global UMAPs 9.9–12.7%; global positions with
  a 65,536-centroid layer (ruler `micro_source10` placement) 21.3–21.6%. So the layer recovers most of
  the gap but stays 4.4–4.8 points (± 0.4) under a fresh UMAP; F4's tie did not reproduce on BL.
- Rescaled global interiors are clumpy: 65–72% of images in leaves over 300, against 6% for a fresh UMAP.
- The bundle ships the layer arm that keeps the existing BL geography (centroids at member means).
- Not done: interior seeds, other centroid counts, equal-mass blending, second homes. Flown only by
  script in headless Chromium.

## 2026-11-17 follow-up — hull shapes, the original map, cube leaves, methods article

**Machine:** GSV
**Assets:** `gsv:~/code/latent-hunt-lab` (commit `1b667bb`, local only); `gsv:/data2/hunt-lab/cluster/proto-aux/map/`; `gsv:/data2/hunt-lab/methods-article/hunt-methods` (http://gsv.local:5204/, tmux `hunt-methods-dev`); screenshots `gsv:/data2/hunt-lab/cluster/shots/proto2/`

Owner feedback after flying the cluster prototype, and what was built for each point.

- **Hull shapes.** Clusters are not convex in the existing BL 3D UMAP: the hull of all members has median purity 1.3–1.7% and 97–98% of images lie inside three or more hulls (e-means 150, Leiden 171, centroid Leiden 153). Half of a cluster is within 0.021 of its densest spot (map width 1), 90% within 0.10. The prototype draws the hull of the densest 30% (purity 53–76%, median 41 vertices). The earlier "blob" shape was shader noise, not data.
- **Map layout** (key `M`): clusters at their place in the original map, with all 1,080,814 images as points (or a sample), the game's 160³ grid (14,688 voxels) and hulls as separate toggles. Aiming at a hull lights its cluster's points.
- **Cube leaves** (key `B`): cube volume and frame brightness follow the leaf's image count. On the global-position interiors the clumping is visible as a few very large cubes.
- **Glow now means count** (linear in images); one colour by default, six-by-region or per-cluster as options.
- **Flight:** 60 m/s beside a cluster (was 18), up to 8× in open space; the grid prototype got the same rule. Lighting is neutral and brighter, fog starts farther out, 8×8 mosaics for the nearest ten.
- **Article:** "How e-means, Leiden and EVoC cut a collection into clusters". Five figures that run the methods in the page on 608 toy points (e-means EMA update, Leiden CPM phase by phase, an HDBSCAN-style density tree standing in for EVoC, Leiden over centroids), with the BL and ruler numbers (F4, Q8, Q10, J2) in prose.
- Not done: non-convex cluster shapes from the voxel grid; an EVoC-cores naming layer (J2's suggestion); nothing was tried on a real GPU or phone.

## 2026-11-18 follow-up — three MONET worlds (plan `guides/plan-hunt-monet-world-20261117.md`)

**Machine:** GSV (compute ~13 GPU-min under the ruler lease; lab steps CPU only)
**Assets:** compute `gsv:/data2/latent-basemap-research/ruler-20261109/m/hunt-monet/` (page `research/campaigns/basemap-ruler-20261109/m1-learning.md`); bundles `gsv:/data2/hunt-lab/cluster/world-monet-{v0,v1-leaf16,v1-leaf18}/` (READMEs) and their `proto-aux` sidecars; thumbnails served by the symlink `gsv:/data2/hunt-lab/monet-thumbs256` → `/data2/monet/pool-20m-thumbs256/shards`; code `gsv:~/code/latent-hunt-lab` commit `15bce93` (`pipeline/cluster/monet_world.py`, `proto/cluster/build_monet_aux.py`), `gsv:~/code/latent-basemap` commit `4bb520a` (`experiments/ruler_20261109/m1.py`). Studio screenshots `gsv:/data2/hunt-lab/cluster/shots/monet1/`.

- **Worlds:**
  - http://gsv.local:8800/hunt-lab/cluster-proto/#world=world-monet-v0
  - http://gsv.local:8800/hunt-lab/cluster-proto/#world=world-monet-v1-leaf16
  - http://gsv.local:8800/hunt-lab/cluster-proto/#world=world-monet-v1-leaf18
  - A sub-world also opens directly, e.g. `#world=world-monet-v1-leaf16/sub/4`.
- **Keys and navigation:**
  - The bundle bar and the `1`–`9`, `0` keys pick a world.
  - `N` cycles the three MONET worlds and keeps your place: the same container, or for v0 its twin, the cluster sharing most images.
  - `J` switches the 2^16 / 2^18 leaf sets inside a v1 sub-container.
  - Clicking a v1 container opens its sub-containers. `Esc` or the crumb goes back up.
- **What the worlds are:**
  - **v0:** 150 e-means clusters on the 12M head's map, with grid leaves (94,401 leaves, 93% of images in leaves over 300).
  - **v1:** the chained map.
    - 145 Leiden containers holding 2,049 sub-containers.
    - Leaves are 2^16 centroids (75,661, median 210 images) or 2^18 centroids (292,343, median 55).
- **Travel fields:** every container and sub-container record carries C8's `travel_median`, `spread` and `home`.
- **Studio check (M2 Max, Chrome/Metal):**
  - 60 fps at the top of each world, inside a large and a small cluster or container, inside a sub-container at both leaf sizes, and with a leaf open.
  - `J`, `N`, `Esc`-up and a direct sub-world URL all work.
  - British Library `world-v1` still enters as before.
  - The only 404s are the `names.json` files of the naming layer, which only the British Library bundles have.
- **Client downloads, measured on studio, against the plan's estimates:**
  - Top level before flight: v0 6.4 MB, v1 5.3 MB (estimate 4 to 5).
  - Entering a mid-size v0 cluster: 4.8 MB (estimate about 2). It has 668 grid leaves, and its row refs alone are 1 MB.
  - Entering a v1 container: 0.75 to 0.8 MB (estimate 0.3).
  - Entering a v1 sub-container, static files: median 222 KB at 2^16 and 590 KB at 2^18 (estimates 0.2 and 0.7 MB). Entering the largest sub-container of the largest container measured 0.85 and 1.95 MB.
- **Disk, against the plan's estimates:**
  - Interior atlases: v0 230 MB (estimate 270), leaf16 272 MB (estimate 350), leaf18 1.05 GB (estimate 1.4 GB).
  - Bundles: 422 MB, 494 MB and 1.3 GB. The leaf18 world shares leaf16's mosaics through symlinks.
  - All new bundles, sidecars and shots: 2.95 GiB, under the 5 GiB ceiling.
- **Incident:** the leaf16 sidecar build failed on one degenerate hull, a sub-container core collapsed at the frame edge. `build_monet_aux.py` now falls back to a small ball, and the leaf16 and leaf18 sidecars were rebuilt.
- **Limits:**
  - Names are still the 195-phrase CLIP vocabulary, so sub-containers repeat names: "game" three times in golf, "hotel" in house.
  - The naming session's place names are not built for MONET.
  - Nothing was tried on a phone.

## 2026-11-18 follow-up — names from images, signposts, Leiden grain sweep, the 65,536-centroid world

Written after the gsv crash recovery (`guides/plan-recovery-20261118.md`, Phases 5 and 6). Times Eastern.

- **Naming pipeline** (`gsv:~/code/latent-hunt-lab/pipeline/naming/`): per group, 12 images (8 nearest the median vector, 4 random), one contact sheet, a caption by a vision model, then a 2 to 4 word name written against the 5 nearest groups' captions, with a pass that renames duplicates. Model claude-haiku-5.5 through OpenRouter for every run. Runs (groups, cost, wall): EVoC cores 289, $0.091, 91 s; world-v1 150, $0.047; Leiden 171, $0.053; EVoC + wilderness 326, $0.103; centroid Leiden (worlds 4 to 7) 153, $0.048; world 8 145, $0.044, 46 s. Outputs `gsv:/data2/hunt-lab/naming/<run>/`. `publish.py` now derives each container's places (EVoC cores inside it) from the bundle's member lists.
- **Prototype:** names replace the 195-phrase CLIP vocabulary by default (knob "names from": places / vocabulary). Outside, names are signposts in the scene, small until aimed and planted on the top surface; inside, the header lists the places over 5% of the container.
- **Leiden grain sweep** (`studies/cluster/leiden-sweep/`, two seeds): neighbour share 70.8 / 72.8 / 74.0 / 75.5 / 79.9% (seed 1) for Leiden over 2,048, 8,192, 32,768 and 65,536 centroids and over every image; seed ARI 0.52 / 0.50 / 0.48 / 0.69 / 0.64; every image costs 2,574 to 4,230 s per seed against 66 to 79 s at 65,536. Table in `studies/cluster/README.md`.
- **World 8, `world-v2-cleiden65k`** (Leiden over the 65,536 layer centroids, 145 containers, refined interiors, built 2026-11-17 10:24 PM): against world 7 (2,048 centroids) it keeps 75.5% of true neighbours in the container against 70.8%, and the interior score is 29.4% against 25.4% (global truth); images in leaves over 300 fall from 5.0 to 3.4%; landmark coherence 80.4 against 82.7%.
- **Checked on studio** (Chrome on Metal, 2026-11-18 about 2:03 PM): 145 clusters, 60 fps at the top and inside, entering the largest and the median container works, signs and names draw; no console errors except a `favicon.ico` 404. Shots `gsv:/data2/hunt-lab/cluster/shots/cleiden65k/`.
- **Recommendation for the owner:** make world 8 the default (the owner asked for the best as the default; it leads world 7 on both scores and checked clean). Not changed: the default is still world 7 until the owner has flown world 8.
- `hunt-monet-travel.service` shows failed at 03:39 UTC (10:39 PM on November 17), but the travel fields are in the MONET bundles' `top.json`; nothing is missing.
- **Not done:** the MONET naming adapter in `pipeline/naming/sample.py` (pending, not started); no phone check.
- Commit: `gsv:~/code/latent-hunt-lab` (hash in the basemap topic entry of the same date).

## 2026-11-20 follow-up — two MONET worlds of all 103.6M images (plan `guides/plan-monet-100m-world-20261119.md`, N10 to N11)

- **Worlds:** `world-monet-104m-leaf18` and `world-monet-104m-leaf20` (`gsv:/data2/hunt-lab/cluster/`), the 19.3M v1 recipe on the ruler's 104M build (`n/monet-104m`):
  - 146 Leiden containers > 2,078 nested sub-containers > 293,287 (2^18, median 294 images) or 1,145,357 (2^20, median 77) centroid leaves, 4 pictures each;
  - rows in the bundles are global MONET rows; thumbnails come from the full 256px store by the global (shard, local row) key; 159,386 images without a thumbnail are never pictures.
- **Code:** `pipeline/cluster/monet_world104.py` (wraps `monet_world.py`; parallel sub-worlds and `MADV_RANDOM` reads made the build 47 + 14 minutes instead of about 11 hours) and `proto/cluster/build_monet_aux104.py`. Shrink-wrap shells come from the lab's `build_hull.py`.
- **Prototype:** both worlds registered at the end of the world list (no existing key moved); J toggles their leaf size in place; the default world is unchanged. Deployed with `proto/cluster/deploy.sh`.
- **Checked on studio** (Chrome on Metal, 2026-11-20 about 12:50 AM): top level, largest (1.67M images) and smallest (187K) container, and a sub-container in each, at both leaf sizes. 58 to 60 fps everywhere.
  - Downloads: 6.7 MB before flight; 0.12 to 1.29 MB per container; 2.3 to 2.8 MB (2^18) and 3.9 to 4.4 MB (2^20) per sub-container.
  - The only 404s are `names.json` (no names layer for MONET) and the favicon.
  - Shots: `gsv:/data2/hunt-lab/cluster/shots/monet104/`.
- **Not done:** names from images for MONET (the adapter is still unstarted); the N key cannot keep your place between the 19.3M and 104M worlds, which hold different rows.

## 2026-11-22 follow-up — tiles and three delivery tiers (plan `guides/plan-hunt-tiles-three-tiers-20261122.md`, steps 1 to 6)

**Machine:** GSV (CPU only), measurements on studio (Chrome on Metal; phone emulation, no real phone)
**Assets:** `gsv:~/code/latent-hunt-lab-tiles` (branch `tiles-20261122`: 7d84204, f7af7dc, 6851e83, 2c0ea5b; not merged, not pushed), `gsv:/data2/hunt-lab/cluster/world-monet-v1-leaf16-b98/`, `gsv:/data2/hunt-lab/cluster/proto-aux/tiles/`, `gsv:/data2/hunt-lab/bundle/out/`, `gsv:/data2/hunt-lab/cluster/work/e/` (cuts and scores)
**Campaign pages:** `research/campaigns/hunt-tiles-20261122/` (README is the report)

- **Step 1, E1 fails** (about 10 AM to 11:45 AM): about 300 containers made every shape number worse. Fill went from 2.23% to 1.85% (the line was 4.46%), and one piece from 1.4% to 1.1%.
- **Step 1, E2: box fill is capped near 3% by the map's geometry,** for every arm including map-only k-means.
  - The rule's winner: B a = 1 over 65,536 centroids. Fill 3.33%, true-15 89.89, but 59 containers, and it does not nest.
  - Built instead: the same arm over the 2,049 sub-containers. `world-monet-v1-leaf16-b98`: 98 containers, fill 2.50%, true-15 89.47 (today 89.65), home 75.9 (67.3).
  - Named for $0.051 (haiku-5.5 through OpenRouter). About 1 in 15 containers reads as two subjects.
- **Step 2, the tile format: our own manifest,** using 3D Tiles' scheduling ideas. 3D Tiles content is glTF; ours is atlas pages for instanced shells. The tooling claims were checked against current documentation: `tile-format.md`.
- **Step 3, KTX2** on the flat atlas: ETC1S q 255 is 8.6 MB (WebP is 11.7 MB) and about 23 MB on the GPU (WebP about 180 MB). UASTC is 42 MB and is used for the desktop mid atlas.
- **Steps 4 to 6, the tiers** (studio, 12:00 to 12:50 PM):
  - **web, flat 2,049:** 5.96 MB before flight, 41.7 MB after a minute, 61.7 MB of tile GPU memory, 58 to 60 fps.
  - **mobile, b98 in phone emulation:** 2.77 MB before flight, 8.2 MB after a minute; entering a container adds 1.5 MB; 60 fps.
  - **desktop tier:** 170 MB at ready (local in the bundle), 521 MB of tile GPU memory as ASTC, 58 to 60 fps.
- **Step 6, the bundle:** Electron 45 with `@electron/packager`, for Linux and macOS (unsigned). 1.18 GB of assets as hard links, plus a 0.27 GB runtime. Paths not in the bundle (leaf thumbnails, interior atlases) come from the LAN server.
  - The Linux bundle was smoke-tested headless with SwiftShader: it loads entirely from disk.
  - The macOS app has not been opened.
- **Ceilings:** about 15 CPU core-hours of 60; GPU 0; about 3 GiB new on `/data2` (206 GiB free at the end); $0.0512 of $1.
- **Not done:** no real phone; desktop "containers as regions you can see into". The owner's phone checklist and open decisions are in the report.

## 2026-11-22 follow-up — E3: map-aligned container cuts over 2^18 (plan `guides/plan-cluster-cuts-c18-20261122.md`), stopped at the owner gate

**Machine:** GSV (CPU only, about 1:45 to 2:50 PM Eastern)
**Assets:** `gsv:/data2/hunt-lab/cluster/work/e3/` (scores.json, row labels, audit.json, e3-curve.png), `gsv:/data2/hunt-lab/naming/e3-*/`, branch `tiles-20261122` (`pipeline/cluster/regroup_c18.py`, `regroup_c18_curve.py`, `regroup_c18_names.py`)
**Page:** `research/campaigns/hunt-tiles-20261122/e3-c18-cuts.md`

- **Correction to E1/E2:** "the map caps box fill near 3%" was wrong. E1/E2 cut node sets that do not line up with the map: 12.0% (sub-containers) and 8.2% (2^16) of images sit more than a container spacing from their node, against 0.00% for the 2^18 anchors. A correction is noted at the top of `e1-e2-regroup.md` and the campaign README.
- **Stage 0 passed:** today-145 reproduced exactly. c18-D-map-150 gave fill 4.73 (the plan said 4.90), one piece 46.7% and true-15 88.26.
- **Level 1:** no cut passes all of the bar.
  - L-skel-cos p1 q0 on M16K micro-cells: fill 5.42, one piece 50.3%, purity 94, wrap 2.31, true-15 89.26, top-0.1% 64.8. It fails home (86.6).
  - D-map-bal: fill 5.08, home 97, Gini 0.22, true-15 88.44, top-0.1% 63.7. It fails one piece (46.4%).
  - Today for comparison: fill 2.23, one piece 1.4%, true-15 89.65, top-0.1% 68.6.
- **Direct 2^18 Leiden is not usable on the plan's 15-NN graph,** which has 839 components. On a 30-NN graph it matches but does not beat the micro-cells, at 5 to 10× the time.
- **Level 2 over 2^18** (3D k-means inside containers) against today's labels-l2: home 56 → 97, fill 1.4 → 2.5, one piece 0.3 → 12%, true-15 −1.9, top-0.1% −0.5.
- **Frames:** net-c100 and q25 recover top-0.1% (67.7 to 68.7) and true-15 (90.0 to 90.8), but halve the one-piece shells (15 to 27%).
- **Spatially splitting labels-l2** moves 39.5% of images and scores worse at level 2.
- **The naming rule** (fixed before reading) counts 24 to 34% category joins for every cut, today and b98 included (b98: 30.6% against 6.1% by the earlier read). It does not separate cuts. Reading the 15 lowest-cohesion containers: 2 of 15 are joins for the skeleton cut, 3 of 15 for Voronoi.
- **Ceilings:** CPU about 2.6 of 30 core-hours. GPU 0. Disk peaked at 5.4 GiB, briefly over the 5 GiB ceiling, then 4.0 GiB after shrinking label files. $0.1983 of $0.30.
- **Stopped for the owner** before any world, tile or bundle rebuild. The recommendation and rebuild estimate are in the page.

## 2026-11-22 follow-up — E3 worlds: both level-1 cuts built for flying side by side

**Machine:** GSV (CPU only, 3:35 to 4:35 PM Eastern), checks on studio
**Assets:** `gsv:/data2/hunt-lab/cluster/world-monet-v1-e3{skel,dbal}{,-flat}/`, `gsv:/data2/hunt-lab/cluster/proto-aux/tiles/world-monet-v1-e3*/`, `gsv:/data2/hunt-lab/cluster/work/e3w/`, `gsv:/data2/hunt-lab/naming/e3w-*`, http://gsv.local:8800/hunt-lab/tiles-proto-e3-mobile/ and http://gsv.local:8800/hunt-lab/tiles-proto-e3-web/
**Page:** `research/campaigns/hunt-tiles-20261122/e3-worlds.md`

- **Built:** e3skel (147 containers, 1,841 sub-containers, 75,842 leaves) and e3dbal (138, 1,805, 75,806).
  - Level 2: 3D k-means inside containers, then the fixed minimum-size merge (under 0.3 × the mean size), which removed 208 and 238 sub-containers.
  - Leaves: merged 2^18 centroids, median 183 and 182 images; none without a picture.
  - Each world has a flat counterpart, Haiku names (0 missing), mobile tiles (three levels) and web tiles (flat).
- **Level 2 as built:** true-15 77.7 / 77.4 against today's 79.4; home 96 / 95.5 against 56; fill 2.5 against 1.4; one piece 12–13% against 0.3%; purity 60 against 43.
- **Local boundary crossings** (15 nearest rows on the map): 0.06% of neighbour pairs at level 1 for both worlds, against 15.5% today.
- **Measured on studio:**
  - mobile: 3.1–3.2 MB before flight, 5.3 s ready in phone emulation, 60 fps at the top, in the largest and smallest container, and in an opened sub-container;
  - web flats: 6.4–6.5 MB before flight, 41–42 MB after a minute, 56–60 fps.
- **Names read (15 lowest-cohesion containers):** 4 joins of 15 in e3skel, 3 of 15 in e3dbal. The weak spots are shared by both worlds (decor products with insects and seafood; statues with an unrelated neighbour).
- **Ceilings:** CPU 7.8 of 12 core-hours; GPU 0; disk 3.3 of 10 GiB; $1.988 of $2.00 (sub-container sheets at 160 px to fit).
- **Skipped:** the desktop tier and the Electron bundle.

## 2026-11-22 follow-up — one prototype; British Library cut along the map; colour ring

**Machine:** GSV (CPU only, about 5:35 to 6:00 PM Eastern), checks on studio (Chrome on Metal; phone figures are emulation)
**Assets:** `gsv:~/code/latent-hunt-lab` master `fa2088b` (branch `tiles-20261122` merged); http://gsv.local:8800/hunt-lab/cluster-proto/ ; `gsv:/data2/hunt-lab/cluster/world-v3-voronoi/`; tiles `gsv:/data2/hunt-lab/cluster/proto-aux/tiles/{world-v3-voronoi,world-monet-v1-e3dbal-flat}/`; shots `gsv:/data2/hunt-lab/cluster/shots/{own,bug}/`

- **Owner decisions:** the Voronoi (map k-means) cut wins; flat on every tier; the desktop tier is retired; the older British Library worlds are retired from the list (files kept); this session owns the hunt prototypes; `cluster-proto` is the one prototype; PRISM spacing at 1.5; settings closed behind a gear icon; no hunt or layout buttons.
- **British Library, map-aligned** (`world-v3-voronoi`, the default): k-means on map position, balanced, 138 clusters. True-15 77.5% (65K-centroid world 75.5%), own centre nearest 96.6% (49.7%), within one cluster spacing 87.8% (47.6%). Cut in 4.4 s; world, sidecars, names and both tile tiers in about 15 minutes under load. 1.4 MB before flight.
- **Colour ring:** one mean colour per picture (126 KB for 1,805 clusters); distant faces are flat colours that become pictures between about 4 and 10 px. MONET Voronoi flat, web: 4.0 MB before flight (was 6.4).
- **MONET flat on the mobile budget:** 3.9 MB before flight, 5.8 MB after flying to one region, 9.7 MB of tile GPU memory, 58 to 60 fps in emulation. Not run on a phone.
- **Exit freeze fixed:** flying out through a wall keeps the controls live while the world shrinks back.
- **Open:** the wrong-preview report (a cluster showing another's pictures from some angles) was not reproduced; `copy view link` in the settings was added so the exact view can be sent. Another session's MONET story page (`storymonet.*`) is in the tree uncommitted and untouched.


## 2026-11-22 follow-up — wrong-preview bug found and fixed; world list cut to three

**Machine:** GSV (CPU only, about 6:10 to 6:30 PM Eastern), checks on studio (Chrome)
**Assets:** `gsv:~/code/latent-hunt-lab` master (branch `tiles-20261122` merged); tiles `gsv:/data2/hunt-lab/cluster/proto-aux/tiles/{world-v3-voronoi,world-monet-v1-e3dbal-flat}/` (previous builds in `gsv:/data2/hunt-lab/cluster/proto-aux/tiles/_old-20261122/`); shots `gsv:/data2/hunt-lab/cluster/shots/bug2/`

- **Cause:** a face shows picture (its number mod cells²) of whichever ring is drawn. The mid ring held 25 pictures per cluster (16 on mobile) and the near ring 144 (64), so most faces changed picture, and so colour, when a cluster came near. The cluster-to-block mapping was checked and was right (0 of 62,518 faces on another cluster's block); colours matched the mid pictures face by face.
- **Fix:** mid and near rings now hold the same pictures in the same grid: web 8 × 8 (mid 32 px on BL, 23 px on MONET; near 72 px), mobile 6 × 6 (mid 24 px on BL, 14 px on MONET; near 80 px). Checked on both worlds by shooting one view with the near ring on and with it blocked: same pictures, sharper.
- **Cost:** MONET web mid atlas 12.1 → 16.5 MB, colour image 126 → 320 KB; 4.1 MB before flight (was 4.0), 18.8 MB after flying to one cluster. Rebuild took 47 s (BL web), 11 min (MONET web), 4.6 min (MONET mobile).
- **World list:** `world-v3-voronoi` (default), `world-v2-cleiden65k`, `world-monet-v1-e3dbal-flat`. Other worlds stay on disk and open by `#world=<name>`.
- **Next:** a 103.6M version of the MONET Voronoi flat world; the E3 scripts read the 19.3M build only and need the same adapter `monet_world104.py` gave the older recipe.

## 2026-11-22 follow-up — MONET 103.6M, cut along the map, flat, with tiles

**Machine:** GSV (CPU only, about 6:35 to 7:10 PM Eastern), checks on studio (Chrome)
**Assets:** `gsv:/data2/hunt-lab/cluster/world-monet-104m-voronoi-flat/` (1.3 GB), `gsv:/data2/hunt-lab/cluster/proto-aux/{tiles,shapes,names,faces,map}/world-monet-104m-voronoi-flat/`, refs `gsv:/data2/hunt-lab/cluster/proto-aux/world-monet-104m-voronoi-flat/refs/` (795 MB), labels and logs `gsv:/data2/hunt-lab/cluster/work/e3w104/`, naming run `gsv:/data2/hunt-lab/naming/monet104-voronoi-flat/`, code `pipeline/cluster/monet_flat104.py` (master), http://gsv.local:8800/hunt-lab/cluster-proto/#world=world-monet-104m-voronoi-flat, shots `gsv:/data2/hunt-lab/cluster/shots/m104v/`

- **World:** 103,649,675 images, 1,786 clusters at the top level (13,007 / 50,070 / 234,706 images, min / median / max), 75,660 leaves (median 877 images, 99th percentile 8,801, largest 39,710).
- **Recipe:** the 19.3M `dbal` recipe on the ruler's 104M build, with the build's 293,287 2^18 leaves as nodes. Level 1: 135 regions (3D k-means, map-aware balance). Level 2: k-means inside each, split count 2,400 (2,049 gave 1,577 after the under-0.3-×-mean merge; 2,400 gives 1,786, 615 merged). The three-level world was not built.
- **Differences forced by the data:** leaf pictures come from the build's `leaves-18.json` and surface pictures and neighbours from CLIP-512, because a quarter of the PCA-768 vectors is deleted. No neighbours-kept score was computed for this cut.
- **Time (measured):** cut 11 s, thumbnail refs 13 s, world 140 s (24 workers), sidecars 18 s, tiles 6.5 min web + 3.8 min mobile. The 3-hour estimate assumed the three-level build (47 min last time) and an hour of adapter work.
- **Checked on studio:** loads and flies with tiles on the web budget at 60 fps; 9.2 MB fetched after flying to one cluster; a cluster opens; its largest leaf (3,863 images) opens.
- **Leaf sheet:** thumbnails were already fetched only as they scroll into view; the cards themselves are now also made 600 at a time (was all at once).
- **Open:** not run on a phone; leaves over about 9,000 images (1%) could be split further.

## 2026-11-23 follow-up — MONET 103.6M: finer leaves, names, more sharp clusters; list down to two worlds

**Machine:** GSV (CPU only, about 7:10 to 7:30 PM Eastern on 2026-11-22), checks on studio (Chrome)
**Assets:** `gsv:/data2/hunt-lab/cluster/world-monet-104m-voronoi-flat/` (2.1 GB, rebuilt), its sidecars and tiles under `gsv:/data2/hunt-lab/cluster/proto-aux/`, the first (coarse-leaf) build set aside in `gsv:/data2/hunt-lab/cluster/work/e3w104/{world,aux-refs,tiles}-coarse-leaves`, naming run `gsv:/data2/hunt-lab/naming/monet104-voronoi-flat/`

- **Leaves (owner):** every 2^18 leaf of the build is now a leaf of the world: 293,287 leaves, median 294 images (99th percentile 1,188, largest 2,810), about 164 per cluster, against 75,660 merged leaves of median 877 before. Clusters unchanged (1,786). `monet_flat104.py leaves18`.
- **Rebuild (measured):** world 191 s, sidecars 14 s, web tiles 6.5 min, mobile tiles about 4 min. Interior picture atlases 1.06 GB (was 0.27).
- **Names:** Haiku 5.5 from images, 1,786 of 1,786 named, all distinct, $0.91 (captions $0.41, names $0.50). Samples come from the three quarters of rows that still have vectors.
- **Sharp pictures:** the near ring now covers the nearest 40 clusters on the web budget and 16 on mobile (was 10 and 4). Measured on studio near one cluster: 15 in range, 43 MB of tile GPU memory, 60 fps; 60 fps inside a cluster of 262 leaves.
- **World list:** British Library (Voronoi) and MONET 103.6M. The 19.3M world is on disk and opens by name.
- **How the 103.6M map was made (from `n/monet-104m/map/meta.json` and the N6 fit record):** DINOv2 vectors reduced to 768 by PCA; centroids at 2^15, 2^18 and 2^20 fit on all 103.6M (spherical e-means); the N6 network (parametric UMAP, 3D, trained on a 6M-image sample) positions the 2^15 centroids; each finer centroid is placed among its 15 nearest coarser ones, and each image among its 15 nearest 2^20 centroids.

## 2026-11-23 follow-up — MONET 103.6M was cut on the wrong level; re-cut on the 2^20 centroids

**Machine:** GSV (CPU only, about 8:00 to 8:30 PM Eastern on 2026-11-22), checks on studio (Chrome)
**Assets:** `gsv:/data2/hunt-lab/cluster/world-monet-104m-voronoi-flat/` (re-cut), the first cut kept as `gsv:/data2/hunt-lab/cluster/world-monet-104m-voronoi-flat-n18/` with its sidecars and tiles under the same name in `proto-aux/`, labels of both in `gsv:/data2/hunt-lab/cluster/work/e3w104/` (`v1-nodes18/` for the first), naming run `gsv:/data2/hunt-lab/naming/monet104-voronoi-flat-v2/`

- **What was wrong (found by the owner in the MONET story, where cells travelled far):** the first cut used the build's 2^18 leaves as nodes. The 104M map (chain c20-18-15) places every image among its nearest 2^20 centroids, so a 2^18 leaf's images are spread over the map. The 19.3M recipe cut on 2^18 because that map placed images around 2^18. The 2^18 leaves were chosen for their ready-made pictures; alignment was not checked.
- **Measured (2% sample of rows, map width = 1):**

| | first cut (2^18 nodes) | re-cut (2^20 nodes) |
| --- | --- | --- |
| clusters | 1,786 | 1,790 |
| image nearest its own cluster's centre | 61.7% | 98.8% |
| distance to own cluster centre, median / 90% / 99% | 0.0039 / 0.0425 / 0.198 | 0.0014 / 0.0031 / 0.0092 |
| distance to own leaf centre, 90% / 99% | 0.041 / 0.196 | 0.0000 / 0.0000 |
| leaves | 293,287, median 294 | 292,994, median 255 (largest 14,934) |

- **Re-cut:** nodes are each row's nearest 2^20 centroid (`top15-20[:, 0]`, 1,048,455 live). Level 1: 146 regions; level 2 with the unchanged 19.3M split count (2,049) gives 1,790 after 261 merges; leaves are the nodes merged inside each cluster by 3D k-means to about 350 images. Pictures are the build's `leaves-20.json` picks, routed to the leaf holding the row.
- **Time (measured):** cut 45 s, world 191 s, sidecars 23 s, web tiles 6.5 min.
- **Checked on studio:** re-cut world loads, 60 fps inside a 249-leaf cluster, 29 clusters sharp near a dense spot; the comparison world still loads. Interiors of the re-cut are clumpier, because leaves now sit where their images are.
- **List:** British Library, MONET 103.6M (re-cut), MONET 103.6M first cut (comparison).
- **Names (re-cut):** Haiku 5.5 from images, 1,790 of 1,790 named, $0.88; mobile tiles 3.8 min.
- **Rule for next time:** before cutting a map, check that images sit at the nodes being cut (distance to own node centre), and score home agreement before building.

## 2026-11-23 follow-up — information on single pictures; leaf tap no longer opens a picture

**Machine:** GSV (CPU only, about 10:20 to 10:35 PM Eastern on 2026-11-22), checks on studio (Chrome)
**Assets:** `gsv:/data2/hunt-lab/cluster/proto-aux/info/world-v3-voronoi/` (288 MB), `gsv:/data2/hunt-lab/cluster/proto-aux/info/world-monet-104m-voronoi-flat/` (14 GB), code `proto/cluster/build_info.py` (master), shots `gsv:/data2/hunt-lab/cluster/shots/info/`

- **Where it shows:** only in the single-image viewer, as up to three lines under the picture.
- **British Library** (from `gsv:/data/latent-craft/metadata/bl-20260907a-v1/metadata.sqlite`; a world row is its `row_id`): title; author, place and publisher, year; the library's book number, volume, page and a Flickr link. 1,080,814 images, built in 4 s.
- **MONET 103.6M:** source collection (from the shard's folder; agrees with the pool's `source` column on a 1,940-row sample), original width and height, and a link to the original URL. 89,849,606 of 103,649,675 images have a URL. Built in 112 s (24 workers).
- **Format:** per cluster, `<id>.txt` (one JSON object per image, in interior-file order) and `<id>.idx` (u32 offsets). The page reads 8 bytes of the index and one record by HTTP range, so a picture's information costs under 1 KB and nothing is fetched until a picture is opened.
- **Tap bug:** on touch, the tap that opened a leaf was followed by the browser's click, which landed on a picture and opened it. Pictures now ignore clicks for 0.5 s after a leaf opens. Not yet confirmed on a touch device.
- **Also fixed:** the viewer's card is square whatever the picture's shape and leaves room for the caption (a tall picture used to overflow it).
- **Not built:** information for the comparison world (`-n18`) and the older worlds.

## 2026-11-24 follow-up — cluster previews: four times the pictures at half the size

**Machine:** GSV (CPU only, about 7:30 to 7:45 AM Eastern), checks on studio (Chrome)
**Assets:** tiles `gsv:/data2/hunt-lab/cluster/proto-aux/tiles/{world-v3-voronoi,world-monet-104m-voronoi-flat}/`, the previous 64-picture tiles in `gsv:/data2/hunt-lab/cluster/proto-aux/tiles/_prev-64pictures/`, code `proto/cluster/build_tiles.py` (master), shots `gsv:/data2/hunt-lab/cluster/shots/t256/`

- **Owner's call:** distinct pictures matter more than clear ones on a cluster's surface.
- **Spec:** web 16 × 16 = 256 pictures per cluster (was 64), near 36 px (was 72); mobile 12 × 12 = 144 (was 36), near 40 px (was 80). Mid pictures: BL 16 px web / 12 px mobile; MONET 11 px web / 7 px mobile, set by the largest texture (8,192 and 4,096 px).
- **Which pictures:** every leaf's first picture, then every leaf's second, so the set covers as many leaves as possible (was the largest leaves' four each); then other members spread evenly if a cluster is still short. Before the fill, 8% of MONET clusters had fewer than 256 distinct pictures.
- **Size on disk (measured):** MONET web 238 → 253 MB, mobile 171 → 186 MB; BL web 17 → 18 MB, mobile 12 → 13 MB. The colour image for MONET web grew from 0.32 to 1.29 MB, which is fetched before flight.
- **Loading on studio (web budget):** MONET 1.8 MB of tiles before flight; 11.7 MB after flying to one cluster (was 9.6), 45 MB of tile GPU memory, 60 fps. BL 5.5 MB after flying to one cluster, 58 fps.
- **Cost:** pictures are visibly soft from very close; the sharp ring no longer sharpens much.
- **Build:** BL 46 s both tiers; MONET web 6.7 min, mobile 5.5 min. The phone atlas needed the picture-size floor lowered (8 → 5 px) to fit 4,096 px.

## 2026-11-24 follow-up — staged loading with a progress bar; MONET first frame 4.2 s → 0.9 s

**Machine:** GSV, checks on studio (Chrome, over the LAN)
**Assets:** `gsv:~/code/latent-hunt-lab` master; `tilesLayout` added to `gsv:/data2/hunt-lab/cluster/{world-v3-voronoi,world-monet-104m-voronoi-flat}/top.json`; `.gz` copies of `top.json`, `shapes.bin`, `wrap2.bin`, `names.json` beside the originals; shots `gsv:/data2/hunt-lab/cluster/shots/load/`

- **Where the time went (measured, MONET 103.6M):** of 4.24 s to the first frame, 3.38 s was the page computing the spaced layout; fetching was 0.4 s on the LAN.
- **Layout precomputed:** each world's spaced positions (PRISM, expand 1.5, wrap shapes) captured from the page and stored as `tilesLayout` in `top.json`; `top.js` uses it when the knobs match. Re-capture after any change to the cut, shapes or spacing defaults (`proto/cluster/tiles-capture.cjs`, or the same eval through the studio harness).
- **Startup files compressed:** MONET `top.json` 1.69 MB → 0.29, `wrap2.bin` 9.06 → 4.55, `shapes.bin` 1.20 → 0.86, `names.json` 0.46 → 0.13 (the new worlds had no `.gz` copies; the page already preferred them). `monet_flat104.py aux` now writes them.
- **Order on screen:** space and the ship render from the first moment (no curtain); clusters appear as flat-coloured shapes as soon as the world file, shapes and names are in; the far-colour image and far atlas are no longer waited for and fade in over 0.5 s; mid pictures follow as before.
- **Progress bar** beside the ship: space, cluster shapes, clusters, colours, pictures n of m, ready. It returns while more pictures are being fetched in flight.
- **Measured after:** MONET first frame at 0.88 s, pictures near the start in by 1.0 s; BL first frame at 0.64 s.
- **Not measured:** a slow connection or a phone. Over a slow link the 4.5 MB of shrink-wrap shells is now the largest thing before the clusters appear, and the 6.4 MB ship model arrives after.
- **List:** British Library and MONET 103.6M; the first MONET cut is on disk and opens by name.
- **Later the same day (owner):** the tag under the ship now starts below the ship's engines instead of over them (offset scales with screen height), and the loading bar is a row inside that tag; with the HUD off the bar is drawn on its own beside the ship. Checked with the ship on, the ship off and the HUD off.

## 2026-11-26 follow-up — the local-surgery world in the main prototype; experiment controls; settings trimmed

**Machine:** GSV (CPU only), checks on studio (Chrome)
**Assets:** `gsv:~/code/latent-hunt-lab` master (`dc1ed73` by an Opus agent, then the experiment commit); `gsv:/data2/hunt-lab/cluster/proto-aux/experiment/surgery-r5-seq-e3dbal-flat/experiment.json`; `gsv:/data2/hunt-lab/cluster/proto-aux/tiles/surgery-r5-seq-e3dbal-flat/mobile/` (196 MB); `gsv:/data2/hunt-lab/cluster/surgery-r5-seq-e3dbal-flat/top.json` (layout replaced; original kept as `top.json.orig-20261126`); shots `gsv:/data2/hunt-lab/cluster/shots/{surg,exp}/`; http://gsv.local:8800/hunt-lab/cluster-proto/#world=surgery-r5-seq-e3dbal-flat

- **World on the list (Opus agent):** `surgery-r5-seq-e3dbal-flat` (MONET 19.3M + 7 out-of-distribution collections, 1,886 clusters, the other session's local-surgery R5) opens in the main prototype. Faults found: not in the world list (the link silently opened British Library); thumbnails of the added images live in the world's own `thumbs-<shard>.blob` files (shards 65529 and up), which the page did not read; the stored layout was for the old spacing defaults, so the page recomputed it (3.7 s); no `.gz` copies; no phone tiles; `build_tiles.py` read added rows as MONET rows. All fixed; first frame 4.3 s → 0.63 s; 7 added collections and 2 MONET rooms checked on both budgets.
- **Still open for that world:** no picture information; web tiles are the surgery builder's 8 × 8 (not rebuilt, its files); the surgery session's own viewer reads the same `top.json`, so it now shows the replaced layout too.
- **Experiment controls (`proto/cluster/experiment.js`, `build_experiment.py`):** a world may carry `proto-aux/experiment/<world>/experiment.json` with named groups of clusters; the settings panel then gets one row per group with a slider (how solid it is drawn, down to see-through) and a "light up" button. Nothing in the page is specific to this experiment. The view is kept in the link (`#exp=original~0.15;new:bl250k~1~h`). See-through is a screen-door pattern in the shape shader (no sorting); a group drawn fully away cannot be picked.
- **Groups in R5 (compared with `world-monet-v1-e3dbal-flat`):** 1,805 original clusters, 81 new rooms (BL 21, RxRx3 19, Galaxy Zoo 14, RxRx1 12, histology 8, chest X-rays 4, Prelinger 3), and 0 original clusters with new arrivals: all 899,343 added images are in new rooms.
- **Settings panel:** shows the world picker (and the experiment section when present); every other knob is behind "all knobs" (or `?knobs` in the address), and still works by link and key.
- **Checked on studio:** originals at 0.15 and British Library lit, far and near, 60 fps; British Library world shows the picker only.

## 2026-11-26 follow-up — article on the technique for adding data (first draft)

**Machine:** GSV, checks on studio (Chrome, 1280 px wide)
**Assets:** `gsv:/data2/moonshine-articles/growing-the-map/` (symlink `gsv:~/.agent/moonshine/growing-the-map`), http://gsv.local:5218/ (systemd user unit `growing-map-dev`); source data `gsv:/data2/latent-basemap-research/local-surgery-20261123/r5/forward_end_state/`

- A separate moonshine article from the experiments record (`gsv:~/.agent/moonshine/local-surgery`, another session's): "Adding collections to a map without rebuilding it". First draft with four figures: the real map with the seven collections streaming in (70,000 original and up to 7,000 arriving points per collection, real positions), a diagram of the steps, a two-dimensional cartoon that runs the steps on made-up points, and strips of arriving images beside what the map already held.
- **Found in the campaign state:** 44,048 of the 943,391 arriving images joined existing rooms (British Library 38,246 into 1,038 rooms; Prelinger 4,806 into 881). The flyable world `surgery-r5-seq-e3dbal-flat` holds only the 899,343 in new rooms, which is why its "original clusters with new arrivals" group is empty. Examples: 453 BL engravings in "Gothic church exteriors", 692 in "Historical sailing ship seascapes", 1,293 in "Flat political reference maps".
- **Not yet checked:** phone width, dark mode, the built site in a browser. Numbers quoted from the campaign reports are listed for the owner to confirm.

## 2026-11-26 follow-up — joined arrivals put in their rooms; article corrections

**Machine:** GSV (CPU only), checks on studio (Chrome)
**Assets:** `gsv:/data2/hunt-lab/cluster/surgery-r5-joined-e3dbal-flat/` (new thumbnails `thumbs-65528.blob`, 334 MB; the rest symlinks), `gsv:/data2/hunt-lab/cluster/proto-aux/{experiment,refs via surgery-r5-joined-e3dbal-flat}/`, `gsv:/data2/hunt-lab/cluster/work/surgery-joined/gained.json`, code `pipeline/cluster/surgery_joined_world.py` (master), http://gsv.local:8800/hunt-lab/cluster-proto/#world=surgery-r5-joined-e3dbal-flat&exp=original~0.2;arrivals~1~h , article `gsv:/data2/moonshine-articles/growing-the-map/`

- **Why the flyable world lacked them:** the surgery builder symlinked all 1,805 original clusters from `world-monet-v1-e3dbal-flat` and added only the new rooms, so the 44,048 arrivals the update placed in existing rooms were in no room. No reason is recorded. It also made "every untouched tile is byte-identical" true by construction.
- **Sibling world built (41 s):** each joined image goes to the cluster and leaf of the fine centroid the campaign placed it on (`c0_arrivals` → `node-l2`, `node-leaf`; all 44,048 resolved, no fallback), at the cluster's own cube applied to its map position. 1,247 of 1,805 original clusters gained images (largest: "Elderly Men in Cravats" +3,164, "Flat political reference maps" +1,659; "Gothic church exteriors" +614; "Alien planet CGI renders" +816, of which 763 galaxies). Leaf pictures and tiles are unchanged; the other session's world is untouched.
- **Prototype:** the list entry now points at the new world; its experiment groups are 558 untouched original clusters, 1,247 with new arrivals, 81 new rooms. A world that is off the list now opens by `#world=<name>` (before, an unlisted name silently opened the default; earlier log lines saying off-list worlds "open by name" were wrong until this change).
- **Score meaning confirmed** (`guides/plan-basemap-ruler-and-reference-layer-20261109.md`, I3): the share of an image's k nearest map neighbours that are in its true top 0.1% by vector. RxRx1: 62.2 appended, 97.8 after surgery, at k = 15.
- **Do old rooms move (measured, 1,933 campaign rooms):** on the map, no image moves and room centres shift by at most 0.09 radius (median 0.0001), only because joined images change the mean. In the spaced layout the flyable world uses, 95% move under 0.18 radius, 91 move more than 0.2 and 14 more than one radius (largest 2.07).
- **Article:** score explained in place; the two layouts explained with those numbers; the byte-identical tile claim removed; galaxy and cell-microscopy examples added.

## 2026-11-27 follow-up — surgery branch merged into hunt-lab; repo pushed as `enjalot/latent-space` (private)

**Machine:** GSV
**Assets:** `gsv:~/code/latent-hunt-lab` master `868bf7c` (merge `99c5bcf`); https://github.com/enjalot/latent-space (private; branches `master`, `tiles-20261122`, `surgery-20261123` as pushed before this merge); `pipeline/cluster/README-surgery.md`

- **Remote:** `latent-hunt-lab` had no remote. It is now the private repo `enjalot/latent-space` (owner's name for it), on the way to open source. History scanned before pushing: 26 MB, no credentials.
- **Merge:** `surgery-20261123` (the surgery session's world builders for rounds 2 to 5, `interior.py`, the 3D diff page) merged with `--no-ff`, no conflicts. Its uncommitted round 6 builder and screenshot runner were committed on that branch first (`762f06c`), as found.
- **Made independent of the worktree:** every builder inserted `~/code/latent-hunt-lab-surgery/...` into `sys.path`; now file-relative. The collections table (`DS_CONFIG`) and the local naming rule moved to `surgery_datasets.py`, still exported by `r4_d4_seq_hunt_world.py`. `surgery_joined_world.py` takes `--src/--dst/--state`. All ten modules import from the merged tree.
- **Not done, on purpose:** the six round builders are still a chain of near-copies (`r6` imports `r5`, `r4_d4`, `r2_b6_bl`); folding them into one builder needs a rebuild of a world to prove nothing changed and should wait until the placement rule is settled (round 6 "outskirts" is new). Their `--stage viewer` (copy the prototype and patch `world.js` by text replacement) is now unnecessary and is documented as legacy, not removed.
- **Not pushed:** the merge and follow-up are local only.
- Also today: `latent-labs` pushed to its private remote (229 commits); `latent-basemap` branch `basemap-coarse-20261109` pushed to the public remote as is; an audit of `latent-labs` for opening recommends a curated subset in a new repo (photos of third parties, private network detail and other projects are in history).

## 2026-11-27 follow-up — one surgery world builder, round 6 adopted; pushed

**Machine:** GSV (CPU only, about 10:40 PM to 11:00 PM Eastern on 2026-11-26), checks on studio (Chrome)
**Assets:** `gsv:~/code/latent-hunt-lab` master `74d1746`, pushed to https://github.com/enjalot/latent-space (private); world `gsv:/data2/hunt-lab/cluster/surgery-r6-e3dbal-flat/` with sidecars under `proto-aux/`; build record `gsv:/data2/hunt-lab/cluster/work/surgery/surgery-r6-e3dbal-flat/` (build.log, compare-*.json, gained.json); shots `gsv:/data2/hunt-lab/cluster/shots/surg/r6sheet.png`

- **Owner's call:** round 6 (far-novel collections on islands outside the map, near-novel ones docked beside their neighbours, base rooms pinned) is adopted.
- **`pipeline/cluster/surgery_world.py`** replaces the six per-round builders. Stages: place, rooms, joined, top, aux, tiles, compare. It uses the shared tools for shapes, shells and tiles, writes one thumbnail blob per collection (joined images included), makes no viewer copy, and names new rooms at no cost (labels for non-commercial collections, names reused by image overlap from `--names-from`).
- **Checked against the round 6 builder's world** (`surgery-r6-outskirts-e3dbal-flat`): 86 of 86 new rooms at identical scene positions (difference 0) and layout positions (0), with identical image sets and identical names. Interiors are not bit-identical: leaf counts match in 5 of 86 rooms (median 169 against 159.5 leaves), because the UMAP inside `interior.py` does not repeat exactly between runs.
- **Joined images in this run:** 63,953 into 1,333 of the 1,805 base clusters (the round 5 run had 44,048 into 1,247). World total 20,277,544 images, 1,891 clusters.
- **Time (measured, 20 workers):** place 82 s, thumbnails of 943,391 images about 5 min, 86 interiors 2.3 min, joined 3 s, top 13 s, shapes and shells 8 s, tiles 6.4 min web + 3.5 min mobile. About 19 minutes in all.
- **Pinned layout:** the stored layout of the round 6 world was made for the old spacing defaults, so the page ignored it and recomputed, which threw away the island placement. `tilesLayout.pinned` now makes the page use a builder's positions whatever the spacing knobs say. First frame 0.66 s.
- **Prototype list:** British Library, MONET 103.6M, and `surgery-r6-e3dbal-flat` as the experimental entry. `surgery-r5-joined-e3dbal-flat` and the round builders' worlds stay on disk and open by name.
- **Record kept:** the per-round builders and their screenshot runners moved to `pipeline/cluster/surgery_rounds/` with imports fixed; all seven modules import there.
- **Not done:** picture information for this world; a fresh naming run (names are inherited from round 5); a phone check.
