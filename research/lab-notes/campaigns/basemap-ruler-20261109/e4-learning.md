# E4: the centroid layer in the 3D viewer (OpenAlex)

**Link (staging, LAN):** `http://gsv.local:5302/?dataset=openalex-ruler-net3-4m-512-20261112`. It is served by `ruler-e4-vite` (Vite text entry on port 5302) and `ruler-e4-data` (the pipeline's data server on 8812). Both are systemd user units. Nothing is deployed or published, and the live tree on 5300 is untouched.

**What was built.**
- **Arm.** E1 named net3, a 3D arm, so it is used directly.
- **Points.** The 4M clean references (`proj_8m` prefix) at their net3 placed positions. Each point's item view shows its title, then field, subfield, topic and year, joined from the metadata parquets on `store_row`. Its link is the DOI when there is one.
- **Path.** This is the viewer's own text-map path: `pipeline/scripts/build_text_map.py`, `audit_text_map.py`, `build_text_view.py` (`reading-v2`) and `build_text_composition.py` (`composition-v1`), as `docs/text-demo.md` describes.
- **Fields as sources.** The builder groups rows into named source blocks. Here a block is an OpenAlex field: 27 blocks, including 15,568 references with no field. So the viewer's Sources mode labels voxels by field, and its nearby composition charts show each voxel's exact field mix.
- **Inputs.** The builder's audit expects 100K-row embedding units, so the DenseOn reference vectors were written as float16 shards (5.8 GB). The paired 2D projection for the minimap is E1's net2 cell (same centroids, `UC_W2048_D2`).
- **Audits.** The builder and audits pass: all posting joins, every row exactly once, file hashes, every voxel total and every field count. The pack is 677 MB, mostly 518 MB of compressed text pages.

**Viewer changes in staging.**
- **Brought staging up to date.** The staging branch was fast-forwarded to `master`: 36 already-reviewed commits that add the text-map path, which the staging tree lacked.
- **Dataset registration** (`frontend/src/text/main.ts`, +21 / −5, staging commit `08c4f8b`). It adds the dataset ID and picker label, a per-dataset About heading and note, and turns off the Jina search service for this dataset, since no OpenAlex search service exists.
- **Nothing else.** No renderer, streaming or format code changed.

**The four zoom levels** (1200 × 760, GPU-rendered headless Chromium; bytes are ranged data responses from the pack, cumulative):

| Level | Screenshot | What is drawn | Data loaded so far |
| --- | --- | --- | --- |
| Whole collection | `e4-screens/L1-whole.png` | From outside the cloud, the 3D view shows only a faint fogged haze; the viewer's fog and distance-ranked streaming are built for flying inside a map. The overview is the 2D minimap (net2), which draws all 4M points. | 717 requests, 1.78 MB |
| Region | `e4-screens/L2-region.png` | After 9 s of flight at 8 voxels/s: the X-ray density heatmap of occupied voxels, with near voxels as cubes and farther structure as hierarchical proxies. | 669 requests, 1.68 MB |
| Neighborhood | `e4-screens/L3-neighborhood.png` | The start view in Sources mode. Each nearby voxel shows its count and exact field mix, for example "224 passages: Agricultural and Biological Sciences 40%, Social Sciences 25%, Economics 8%, other 27%". Farther voxels show their representative field. | 412 requests, 0.89 MB |
| One item | `e4-screens/L4-item.png` | The reader for one voxel (224 works), showing titles with field, subfield, topic and year, eight per page, with save and find-similar. | 430 requests, 0.94 MB |

The boot itself loads 0.85 MB of ranged data. The JS heap stays at about 64 MB throughout.

**What the map looks like.**
- **Points are dense in a small part of the frame.** the 1st to 99th percentiles of each axis lie within about −14 to +12 units, while the viewer's robust 0.1–99.9 percentile frame spans about 63 × 63 × 63 units. So the 4M points occupy only 72,774 voxels of the 512³ grid, in 583 chunks. The densest voxel holds 8,462 works, and the mean is about 55.
- **Voxels mix fields at this grid size.** In Sources mode most nearby voxels hold two to four fields, with the majority field at 40 to 80%. This matches D3's finding that cells read as fields only loosely.
- **The voxel grid, not the centroid layer, sets the visible resolution.** A voxel holds about 55 works on average; there are 262K centroids, so about 15 works per centroid.

**Levels from D3's bottom-up tree: computed, not shown.** For each cell at 512, 8,192 and 262K, the mass-weighted mean net3 position of its references, mass, majority field and subfield with purity, and three most common topics are in `gsv:/data2/latent-basemap-research/ruler-20261109/e/e4-levels/`. A reference's leaf is the centroid it is placed against.
- **Level 1 (512 cells):** 271 cells have a majority field at ≥ 50% purity (median purity 51%). Medicine has 84 such cells, Engineering 48, Social Sciences 43 and Computer Science 21.
- **Level 2 (8,192 cells):** 2,862 have a subfield at ≥ 50% purity (median 40%).

These cells are an e-means grid, not topics. A label would describe a cell's majority, and the page would have to say so.

**Showing the levels needs viewer code beyond adding a dataset, so per the plan it was not built.** Options, smallest first:

| Option | What it is | Size |
| --- | --- | --- |
| A. Labels on the minimap | Draw level-1 field names (and level-2 subfields when zoomed) at the cells' 2D positions on the existing minimap canvas, only where purity ≥ 50%. | About 80–120 lines in the minimap module, plus a 20–200 KB labels JSON per level. No change to 3D rendering. |
| B. Cells as landmarks | Emit the 271 labelled level-1 cells as the pack's landmarks, so the existing Settings "jump to" list flies to them. | A builder flag in `textpack.py`, about 30 lines. It changes what "landmarks" means for this pack (today: real rows per source and the densest voxel). |
| C. Far-field labels in 3D | A distance-gated sprite label layer at level-1 and level-2 cell centers, fading in as the camera leaves the dense region, and fog tuned so the whole collection is visible from outside. | About 250–400 lines across the engine and text entry, plus a shared label atlas. Interacts with the residency and transparency budgets. |

Option A gives the "whole collection" level something to read for the least code. Option C is what the 3D view lacks at whole-collection zoom.

**Cost.** About 0.1 CPU-core hours for metadata, inputs and levels, and 2 minutes for the pack build and audits, plus screenshots. New storage: 7.2 GB (5.8 GB of it embedding shards).

**Assets.**
- Pack: `gsv:/data2/latent-basemap-research/ruler-20261109/e/e4-viewer/text/openalex-ruler-net3-4m-512-20261112/`.
- Inputs: `e/e4-input/`, with `order.npy` mapping viewer row to reference index and `meta.parquet`. Levels: `e/e4-levels/`.
- Code: `experiments/ruler_20261109/e4.py`, `e4_build.sh`. Screenshots: `e4-screens/`.
