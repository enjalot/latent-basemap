# Local Surgery Round 2 — B6: Real Updated Hunt Worlds (Selective Tile Rebuild)

Date: 2026-11-24
Plan: `latent-labs/guides/plan-local-surgery-round2-20261124.md` (Part B6)
Code: `~/code/latent-hunt-lab-surgery/pipeline/cluster/r2_b6_bl_hunt_world.py`, `r2_b6_rxrx3_hunt_world.py`, `r2_b6_screenshots.mjs`
Artifacts: `gsv:/data2/latent-basemap-research/local-surgery-20261123/r2/b6_hunt_world/{b6_summary.json,b6_rxrx3_summary.json,screenshots_report.json,screenshots_rxrx3_report.json}`

## Summary (with caveats)

Using Round 2's frozen settings (`rule 1e` local layout + pinned `home` spacing), we built **two real, flyable updated hunt worlds** selectively from `world-monet-v1-e3dbal-flat` (`19,334,153` MONET images, `1,805` rooms) without modifying `world-monet-v1-e3dbal-flat`, `~/code/latent-hunt-lab`, or any served prototype:

1. **British Library 250K (`surgery-r2-bl-e3dbal-flat`)** — `1,827` rooms (`1,805` pinned MONET + `22` new British Library rooms holding `224,901` BL images):
   - **LAN link:** `http://gsv.local:8800/hunt-lab/data/cluster/surgery-r2-viewer/#world=surgery-r2-bl-e3dbal-flat`
   - **Untouched KTX2 tile SHA-256 verification:** **`1,815 / 1,815` (`100.000%`, `0` mismatches)** across all `1,805` original `near/{0..1804}.ktx2` files and `10` original `mid-{0..9}.ktx2` pages (`247.10 MB`).
   - **Rebuilt tile diff:** **`26 / 1,841` tile files (`1.41%`)**, **`4.32 MB / 251.43 MB` (`1.72%` of KTX2 tile bytes)** — `22` new BL `near/{1805..1826}.ktx2` (`2.46 MB`) + rebuilt tail page `mid-10.ktx2` (`0.99 MB`) + updated `far.ktx2` (`0.53 MB`) + `colour.png` (`0.32 MB`) + `manifest.json`.
   - **Total world & sidecar file diff (excluding new BL 256px thumbnail blob):** **`148 / 10,988` files (`1.35%`)**, **`36.72 MB / 940.97 MB` (`3.90%` of bytes)** — includes new BL interiors (`clusters/*.{bin,json}`), interior atlases, mosaics, `refs/*.bin`, plus rewritten shared manifests (`top.json`, `top-atlas.webp`, `faces.webp`, `shapes.bin`, `wrap.bin`, `wrap2.bin`, `hulls.json`, `names.json`). The new BL 256px WebP thumbnail pool (`bl-thumbs.blob`) adds `1.66 GB` (`136.2 s` to encode once).
   - **Build time & naming spend:** **`342.9 s` (`5.7 min`) end-to-end** (`78.0 s` placement + pinned spacing, `136.2 s` BL 256px WebP blob encoding, `82.0 s` Haiku contrastive naming, `30.6 s` selective KTX2 tile encoding, `16.1 s` sidecars/verify). Contrastive Haiku naming for the `22` new BL rooms cost **`$0.0081`** (limit `$3.00`).
2. **RxRx3-core 222.6K (`surgery-r2-rxrx3-e3dbal-flat`, optional second world)** — `1,827` rooms (`1,805` pinned MONET + `22` new HUVEC microscopy rooms holding `222,562` wells):
   - **LAN link:** `http://gsv.local:8800/hunt-lab/data/cluster/surgery-r2-viewer/#world=surgery-r2-rxrx3-e3dbal-flat`
   - **Untouched KTX2 tile SHA-256 verification:** **`1,815 / 1,815` (`100.000%`, `0` mismatches)**.
   - **Rebuilt tile diff:** **`26 / 1,841` tile files (`1.41%`)**, **`4.81 MB / 251.92 MB` (`1.91%` of KTX2 tile bytes)**.
   - **Total world & sidecar diff (excluding `4.65 GB` sharded pre-encoded `rxrx3-thumbs-{0,1}.blob`):** **`148 / 10,988` files (`1.35%`)**, **`38.78 MB / 943.03 MB` (`4.11%`)**.
   - **Build time & data locality:** **`144.8 s` (`2.4 min`) end-to-end** (`76.5 s` placement + pinned spacing, `3.9 s` raw WebP blob packing, `47.5 s` selective KTX2 tiles). Named strictly from local `meta.parquet` fields (`$0.00`); **zero RxRx3 images ever left this machine**.

**Plain caveats:**
- **Shared monolithic sidecars still rewrite in full:** While every per-room file and `1,815/1,815` untouched KTX2 tiles stay byte-identical via symlinks, the existing viewer format stores `shapes.bin`, `wrap.bin`, `wrap2.bin`, `top-atlas.webp`, `faces.webp`, `far.ktx2`, `colour.png`, and `top.json` as single world-wide files, so appending 22 rooms rewrites those shared files (`32.4 MB` non-tile + `1.85 MB` shared tile files). Splitting them by shard or delta-append would reduce that overhead further, but was out of scope for keeping compatibility with the existing viewer.
- **Coordinate frame transfer:** `world-monet-v1-e3dbal-flat` uses a slightly different 3D E3 Voronoi layout (`tilesLayout`) than our Round 1/2 `H2-N6` research coordinates. B6 anchors each new room smoothly via inverse-distance weighting to its 5 nearest MONET rooms in shared `H2-N6` space and then runs pinned spacing (`0/1,805` existing MONET rooms moved) in `tilesLayout` metres.
- **Harmless optional `.gz` probes:** Playwright logged `0` JS errors on both desktop and phone viewports; `3` HTTP 404s came from `fetchGz` probing optional `names.json.gz`, `shapes.bin.gz`, and `wrap2.bin.gz` before cleanly loading the uncompressed files.

## Measured File, Byte, and Time Accounting

| Metric | British Library (`surgery-r2-bl-e3dbal-flat`) | RxRx3-core (`surgery-r2-rxrx3-e3dbal-flat`) |
| --- | ---: | ---: |
| Rooms (`orig` + `new` = `total`) | `1,805 + 22 = 1,827` | `1,805 + 22 = 1,827` |
| Existing MONET rooms moved in `tilesLayout` | **`0 / 1,805` (`0.0%`)** | **`0 / 1,805` (`0.0%`)** |
| Untouched KTX2 tile files SHA-256 identical | **`1,815 / 1,815` (`100.0%`)** | **`1,815 / 1,815` (`100.0%`)** |
| Rebuilt KTX2 tile files / total | `26 / 1,841` (`1.41%`) | `26 / 1,841` (`1.41%`) |
| Rebuilt KTX2 tile bytes / total | `4.32 MB / 251.43 MB` (`1.72%`) | `4.81 MB / 251.92 MB` (`1.91%`) |
| Rebuilt world+sidecar files / total (excl. thumb blob) | `148 / 10,988` (`1.35%`) | `148 / 10,988` (`1.35%`) |
| Rebuilt world+sidecar bytes / total (excl. thumb blob) | `36.72 MB / 940.97 MB` (`3.90%`) | `38.78 MB / 943.03 MB` (`4.11%`) |
| New 256px thumbnail pool blob | `1,657.3 MB` (`1` shard) | `4,653.4 MB` (`2` shards, raw copy) |
| Placement + pinned spacing time | `78.0 s` | `76.5 s` |
| Thumbnail blob packing time | `136.2 s` | `3.9 s` |
| Selective KTX2 tile encoding time (`basisu`) | `30.6 s` | `47.5 s` |
| Naming time & API cost | `82.0 s` · **`$0.0081`** (Haiku, 22 rooms) | `<0.1 s` · **`$0.00`** (local metadata) |
| **Total end-to-end build time** | **`342.9 s` (`5.7 min`)** | **`144.8 s` (`2.4 min`)** |

## Sample New Room Names (BL Contrastive Haiku vs MONET Neighbors)

- `1805` (`34,241` images): **Victorian Book Engravings** — black-and-white engraved and lithographed book illustrations of gentlemen, seated conversations, oval portraits, hearths, and domestic interiors beside printed text.
- `1806` (`25,277` images): **Victorian Ornament Embellishments**
- `1807` (`5,554` images): **Engraved Architectural Views**
- `1809` (`6,958` images): **Historical Engineering Diagrams**
- `1812` (`6,919` images): **Engraved Woodland and Cabin Plates**
- `1813` (`4,769` images): **Engraved Harbour Vessels**
- `1814` (`35,256` images): **Victorian Ornamental Engravings**

## Automated Playwright Verification (Desktop `1440×900` & Phone `390×844`)

All screenshots saved under `gsv:/data2/hunt-lab/cluster/surgery-view/shots/` and visually inspected:

- **British Library (`0` JS page errors on desktop & phone, `spacingMode = precomputed (cartogram)`):**
  - Desktop (`1440×900`): `r2-b6-desktop-overview.png`, `r2-b6-desktop-new-bl-1805.png` (Victorian Book Engravings shrink-wrap shell with crisp 19th-century engravings next to MONET illustration rooms), `r2-b6-desktop-new-bl-1812.png` (Engraved Woodland and Cabin Plates), `r2-b6-desktop-inside-bl-1805.png` (verified entry into cluster `1805`, `34,241` images in `36` leaves), and three untouched MONET rooms: `r2-b6-desktop-untouched-monet-0.png`, `r2-b6-desktop-untouched-monet-100.png`, `r2-b6-desktop-untouched-monet-500.png`.
  - Phone (`390×844`): `r2-b6-phone-overview.png`, `r2-b6-phone-new-bl-1805.png`, `r2-b6-phone-new-bl-1812.png`, `r2-b6-phone-untouched-monet-0.png`, `r2-b6-phone-untouched-monet-100.png`, `r2-b6-phone-untouched-monet-500.png`.
- **RxRx3-core (`0` JS page errors on desktop & phone):**
  - `r2-b6-rxrx3-desktop-overview.png`, `r2-b6-rxrx3-desktop-new-rxrx3-1805.png` (`RxRx3 CRISPR · compound-001 (#1)`, `12,522` glowing fluorescence microscopy wells on shrink-wrap shell), `r2-b6-rxrx3-phone-overview.png`, `r2-b6-rxrx3-phone-new-rxrx3-1805.png`.

Both worlds are live on the LAN viewer ready for human flight and visual inspection; stopped here at the Round 2 gate.
