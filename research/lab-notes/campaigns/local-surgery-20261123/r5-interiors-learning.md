# Local Surgery Round 5 — Balanced Leaves and Room Sizes for New Rooms (`surgery-r5-seq-e3dbal-flat`)

Date: 2026-11-26  
Plan: `latent-labs/guides/plan-local-surgery-interiors-20261126.md`  
Code: `~/code/latent-basemap/experiments/local_surgery_20261123/{r5_sequence_balanced,r5_tables}.py`, `~/code/latent-hunt-lab-surgery/pipeline/cluster/{interior.py,r5_seq_hunt_world.py,r5_screenshots.mjs}`  
Frozen settings: `gsv:/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-r5.json` (`sha256: ff73d68ef3485d194c57068fe3879496e84b8eae2f72febcfffb8dbb91739612`, generated programmatically from `frozen-settings-final.json`, verified by `r5_tables.py`)  
Rebuilt hunt world (LAN): http://gsv.local:8800/hunt-lab/data/cluster/surgery-r5-viewer/#world=surgery-r5-seq-e3dbal-flat  
Round 4 comparison world (kept untouched): http://gsv.local:8800/hunt-lab/data/cluster/surgery-r4-viewer/#world=surgery-r4-seq-e3dbal-flat  
Artifacts: `gsv:/data2/latent-basemap-research/local-surgery-20261123/r5/{sequence_forward_r5,r5_sequence_summary,stop_gate_coupled_diagnosis,r5_tables_summary}.json`, `r5/hunt_world/{r5_hunt_summary,screenshots_report}.json`, screenshots `gsv:/data2/hunt-lab/cluster/surgery-view/shots/r5-*.png`

---

## Summary

- **Builder fix (standard interiors via `pipeline/cluster/interior.py`):** Replaced the Round 2–4 fixed `8×8×8` global-map-position voxel shortcut with reusable functions exposed directly from `pipeline/cluster/interior.py` (`build_room_interior_from_vectors`: room-level randomized `PCA(50)` + 3D `UMAP` on each room's own 768-d frozen-PCA vectors, `cubify`, equal-mass blend `alpha = 0.5`, grid selected by `TARGET_LEAF = 74`, sub-cluster landmarks, `PER_LEAF = 8`). All **81 / 81** new rooms ran through room-level UMAP with **`0` fallbacks** in **`326.1 s` wall** (`3,195.2 s` CPU across 10 workers; vs `46.4 s` wall for Round 4's fixed `8×8×8` shortcut).
  - *Build-record note:* Reading `world-monet-v1-e3dbal/README.md` and `pipeline/cluster/e3_world_labels.py` showed that `world-monet-v1-e3dbal-flat`'s 1,805 existing rooms actually used `monet_world.interior_v1` (centroid 3D k-means leaves, mean target `255`, no `alpha` equal-mass blend). Across `latent-hunt-lab-surgery` (`pipeline/cluster/run_worlds.sh` `world-v1-cleiden-blend` and Study 4b), `interior.py`'s equal-mass blend is **`alpha = 0.5`**, which we used here.
- **Balanced new-room cut (base-world thresholds, decoupled from obstacle spheres):**
  - Read exact thresholds from `work/e3w/dbal/labels.json` (`sub_dwarf_threshold = 2,839` = `0.3 ×` base mean; `sub_sizes.median = 9,224`) and `pipeline/cluster/balance.py` (`max_ratio = 2.5` → `23,060`; `part_ratio = 1.5` → `13,836`), applied strictly within each arriving dataset (`same_arrival_only`, never merged or split with existing rooms).
  - **Coupled stop-gate finding (reported and resolved):** When balanced rooms were fed back into `push_outside_spheres` and home-spring obstacle spheres (`obs_cen`, `obs_rad`) during sequential arrivals, merging scattered dwarfs across disconnected pockets (`bl250k` up to `8.97` units = `39` MONET radii apart; `prelinger` up to `28.8 × med0`) inflated RMS bounding spheres (`bl250k` max `rad/med0`: `9.17 → 21.33`; `nct_crc`: `2.82 → 9.76`; `rxrx1`: `4.10 → 6.94`; `rxrx3`: `1.34 → 5.37`). That tripped the `> 0.3` pt stop gate (`rxrx3` `+0.34 / +0.40` in a zero-jitter paired causal check; `nct_crc -0.70` / `gz2 -0.47` when compounded with `_gpu_emeans` CUDA float32 atomic non-determinism) and pushed `disp_p95` from `0.180` to `0.499`.
  - **Approved fix (`new_room_balance_decoupled_from_obs_spheres: true`):** Keep obstacle spheres on the compact unbalanced k-means rooms during placement and apply `balance_new_rooms` cleanly per arrival to the display rooms. Re-scoring the R5 end-state on GPU confirms **`0.00 / 0.00 / 0.00` delta** across MONET and all 7 arriving datasets, **`100.0%` existing rows unmoved**, and `disp_p95 = 0.1805` radii (end-state balanced RMS diagnostic `0.1086`).
- **All 4 pass lines FAIL on Round 4 (4/4 FAIL) and PASS on Round 5 (4/4 PASS):**
  - Largest-leaf share median dropped from **`25.74%` → `2.88%`** (95th percentile **`70.13%` → `5.70%`**; existing rooms `10.88%` / `24.81%`).
  - Largest leaf anywhere in new rooms dropped from **`24,693` → `607`** images (existing max `3,737`; limit `<= 4,000`).
  - New rooms with a leaf `> 25%` (`>= 300` images) dropped from **`45` → `0`**.
  - New rooms below the base world's `2,839`-image dwarf threshold dropped from **`24` (`min 156`) → `0` (`min 2,853`)** across `81` balanced new rooms (`1,886` total rooms).
  - Former room `1805` ("Heraldic Civic Seals", `43,347` images, `63` leaves, max leaf `24,693` = `57.0%`) split into three rooms: `1825` *Decorative Initial Letters* (`22,458` images, `322` leaves, max leaf `445` = `1.98%`), `1805` *Decorated Book Covers* (`12,426` images, `180` leaves, max leaf `567` = `4.56%`), and `1823` *Heraldry and Coin Engravings* (`8,463` images, `138` leaves, max leaf `271` = `3.20%`).
  - Former 9-leaf histopathology room `1846` (`36,348` images, `9` leaves, max leaf `14,877` = `40.9%`) split into `1842` (`20,371` images, `321` leaves, max `392` = `1.92%`), `1844` (`10,852` images, `216` leaves, max `266` = `2.45%`), and `1845` (`5,125` images, `96` leaves, max `338` = `6.60%`).
- **Untouched integrity & automated viewer verification:**
  - **`1,815 / 1,815`** untouched MONET KTX2 tiles (`247.10 MB`) and **`5,415 / 5,415`** untouched MONET room files (`bin`, `json`, `mosaic`) verified **SHA-256 byte-identical (`0` mismatches)** against `world-monet-v1-e3dbal-flat`.
  - Reducing new rooms from `93 → 81` (`1,886` total) also brought the `mid` atlas back under the `8,192 px` texture cap (`7,912 × 8,096 px`, `fits_8192 = True`; only `mid-10.ktx2` rebuilt).
  - Licence-safe naming: `46` rooms with identical Round 4 membership reused exact Round 4 names (`$0.00`), `16` changed commercial-safe rooms named via Haiku (`$0.00588` total, `<= $1.00` cap), `19` changed non-commercial rooms (`rxrx1`, `rxrx3`, `gz2`) named strictly from local metadata (`0` non-commercial images sent externally).
  - Automated Playwright screenshots (`30` total: `15` desktop `1440×900`, `15` phone `390×844`): **`0` JS page errors** on both viewports (only the viewer's 3 standard optional `.gz` probes returned 404 before clean fallback). Visual inspection of desktop and phone interior shots (`1825` Decorative Initial Letters, `1805` Decorated Book Covers, `1842` Colorectal Tissue Micrographs, `1877` Spiral Unbarred Galaxies 10) confirmed evenly populated 3D leaf grids and landmarks.

---

## Tables (generated by `r5_tables.py`)

### 1. Settings Diff (`frozen-settings-final.json` → `frozen-settings-r5.json`)

| Setting | Round 4 Final | Round 5 | Status |
| --- | :---: | :---: | :---: |
| `new_room_balance_decoupled_from_obs_spheres` | — | `true` | `added` |
| `new_room_balance_dwarf_min_rows` | — | `2839` | `added` |
| `new_room_balance_enabled` | — | `true` | `added` |
| `new_room_balance_giant_max_rows` | — | `23060` | `added` |
| `new_room_balance_giant_part_rows` | — | `13836` | `added` |
| `new_room_balance_scope` | — | `"same_arrival_only"` | `added` |

All 21 Round 4 core recipe settings are unchanged. `frozen-settings-final.json` SHA-256: `618d6bd55b892611c81e4dab39e0932bbecaae6aafbd81862ac746588b90a53f`; `frozen-settings-r5.json` SHA-256: `ff73d68ef3485d194c57068fe3879496e84b8eae2f72febcfffb8dbb91739612`.

### 2. Leaf Distribution: Existing Rooms vs Round 4 New vs Round 5 New

| Metric | Existing rooms (1,805) | Round 4 new (93) | Round 5 new (81) |
| --- | ---: | ---: | ---: |
| Largest leaf as share of its room, median | 10.88% | 25.74% | 2.88% |
| Same, 95th percentile | 24.81% | 70.13% | 5.70% |
| Largest leaf anywhere (images) | 3,737 | 24,693 | 607 |
| Leaves per room, median | 36.0 | 27.0 | 157.0 |
| Leaves with ≤ 10 images (count / share) | 32 (0.04%) | 1,206 (39.61%) | 3,308 (21.35%) |
| Rooms with a leaf > 50% of room | 0 | 14 | 0 |
| Rooms with a leaf > 25% of room (all / ≥ 300 imgs) | 88 / 88 | 49 / 45 | 0 / 0 |
| Rooms with a leaf > 5,000 images | 0 | 17 | 0 |
| Grid `g` (min / median / max) | 5 / 6 / 12 | 8 / 8 / 8 | 4 / 8 / 16 |

### 3. Pass Lines Checked on Round 4 (Confirming Failure) and Round 5

| Pass Line | Round 4 New (93) | R4 Status | Round 5 New (81) | R5 Status |
| --- | :---: | :---: | :---: | :---: |
| No new room has a leaf > 25% of its images (unless room < 300 images) | 45 rooms | **FAIL** | 0 rooms | **PASS** |
| Largest leaf in any new room <= 4,000 images (existing max: 3,737) | 24,693 images | **FAIL** | 607 images | **PASS** |
| Median largest-leaf share of new rooms <= existing 10.88% (~11%) | 25.74% | **FAIL** | 2.88% | **PASS** |
| No new room < base world dwarf threshold (2,839 images, unless dataset < 2,839) | 24 rooms (min 156) | **FAIL** | 0 rooms (min 2,853) | **PASS** |

### 4. Room Sizes Before and After Balancing (Base Dwarf Threshold: 2,839; Giant Split: > 23,060)

| Dataset | R4 Rooms (`<2k` / `<2,839` / `>20k`) | R4 Min / Med / Max | R5 Rooms (`<2k` / `<2,839` / `>20k`) | R5 Min / Med / Max |
| --- | :---: | :---: | :---: | :---: |
| `bl250k` | 21 (1 / 3 / 2) | 1,650 / 6,797 / 43,347 | 21 (0 / 0 / 1) | 3,975 / 7,699 / 22,458 |
| `rxrx1` | 13 (1 / 2 / 1) | 1,994 / 8,965 / 27,287 | 12 (0 / 0 / 1) | 2,964 / 10,278 / 21,573 |
| `nct_crc` | 10 (2 / 4 / 2) | 1,317 / 3,274 / 36,348 | 8 (0 / 0 / 2) | 3,064 / 10,716 / 21,755 |
| `rxrx3` | 22 (3 / 4 / 2) | 194 / 9,635 / 23,604 | 19 (0 / 0 / 1) | 6,601 / 9,988 / 20,939 |
| `prelinger` | 4 (0 / 1 / 0) | 2,108 / 4,041 / 8,074 | 3 (0 / 0 / 0) | 3,088 / 7,102 / 8,074 |
| `gz2` | 17 (7 / 8 / 3) | 156 / 3,022 / 45,758 | 14 (0 / 0 / 1) | 2,853 / 12,350 / 25,842 |
| `nih_cxr` | 6 (2 / 2 / 1) | 530 / 5,370 / 23,738 | 4 (0 / 0 / 2) | 4,748 / 13,408 / 23,738 |
| **All new rooms** | **93 (16 / 24 / 11)** | **156 / 6,978 / 45,758** | **81 (0 / 0 / 8)** | **2,853 / 9,988 / 25,842** |
| *Existing MONET ref* | *1,805 (0 / 0 / 163)* | *2,848 / 9,224 / 43,591* | — | — |

### 5. Standard Seven-Dataset Sequence Scores Before and After Balancing

| Dataset | Round 4 End (`15 / 100 / 400`) | Round 5 End (`15 / 100 / 400`) | Delta (`15 / 100 / 400`) |
| --- | :---: | :---: | :---: |
| `monet` | 98.78 / 95.16 / 88.12 | 98.78 / 95.16 / 88.12 | +0.00 / +0.00 / +0.00 |
| `bl250k` | 98.94 / 94.00 / 85.04 | 98.94 / 94.00 / 85.04 | +0.00 / +0.00 / +0.00 |
| `rxrx1` | 97.81 / 93.23 / 83.82 | 97.81 / 93.23 / 83.82 | +0.00 / +0.00 / +0.00 |
| `nct_crc` | 98.76 / 96.82 / 91.34 | 98.76 / 96.82 / 91.34 | +0.00 / +0.00 / +0.00 |
| `rxrx3` | 94.98 / 88.42 / 71.52 | 94.98 / 88.42 / 71.52 | +0.00 / +0.00 / +0.00 |
| `prelinger` | 97.97 / 90.20 / 76.31 | 97.97 / 90.20 / 76.31 | +0.00 / +0.00 / +0.00 |
| `gz2` | 95.70 / 89.94 / 74.27 | 95.70 / 89.94 / 74.27 | +0.00 / +0.00 / +0.00 |
| `nih_cxr` | 95.69 / 95.03 / 87.81 | 95.69 / 95.03 / 87.81 | +0.00 / +0.00 / +0.00 |

- **Existing rows unmoved:** `100.0%` (R4: `100.0%`).
- **Max |new-row score delta|:** `0.00` pt (gate `<= 0.30`: **PASS**).
- **Existing-room displacement `disp_p95`:** `0.1805` radii (R4: `0.1805` radii; end-state balanced RMS diagnostic: `0.1086` radii).

### 6. Key Rooms Before and After (Former Room 1805, 9-Leaf Histology Room 1846, Largest Galaxy Room 1882)

| Round 4 Room | R4 Images | R4 Leaves (`≤10`) | R4 Largest Leaf (Share) | Round 5 Descendant Room(s) (≥ 5% overlap) | R5 Images | R5 Grid | R5 Leaves (`≤10`) | R5 Largest Leaf (Share) |
| --- | ---: | :---: | :---: | --- | ---: | :---: | :---: | :---: |
| `1805` Heraldic Civic Seals | 43,347 | 63 (26) | 24,693 (57.0%) | `1825` Decorative Initial Letters (51.8% of R4) | 22,458 | 14 | 322 (55) | 445 (1.98%) |
| ↳ *(split part)* |  |  |  | `1805` Decorated Book Covers (28.7% of R4) | 12,426 | 10 | 180 (42) | 567 (4.56%) |
| ↳ *(split part)* |  |  |  | `1823` Heraldry and Coin Engravings (19.5% of R4) | 8,463 | 10 | 138 (25) | 271 (3.20%) |
| `1846` Colorectal Tissue Micrographs | 36,348 | 9 (3) | 14,877 (40.9%) | `1842` Colorectal Tissue Micrographs (56.0% of R4) | 20,371 | 14 | 321 (91) | 392 (1.92%) |
| ↳ *(split part)* |  |  |  | `1844` Colorectal Tissue Histology Slides (29.9% of R4) | 10,852 | 10 | 216 (59) | 266 (2.45%) |
| ↳ *(split part)* |  |  |  | `1845` Colorectal Tissue Histology (14.1% of R4) | 5,125 | 8 | 96 (20) | 338 (6.60%) |
| `1882` Smooth Elliptical Galaxies 8 | 45,758 | 19 (0) | 9,157 (20.0%) | `1871` Smooth Elliptical Galaxies 4 (42.5% of R4) | 19,456 | 10 | 369 (63) | 282 (1.45%) |
| ↳ *(split part)* |  |  |  | `1878` Smooth Elliptical Galaxies 11 (37.4% of R4) | 17,131 | 10 | 350 (73) | 269 (1.57%) |
| ↳ *(split part)* |  |  |  | `1880` Smooth Elliptical Galaxies 13 (13.8% of R4) | 6,318 | 6 | 123 (22) | 196 (3.10%) |
| ↳ *(split part)* |  |  |  | `1879` Smooth Round Galaxies 12 (6.2% of R4) | 2,853 | 4 | 57 (12) | 167 (5.85%) |

### 7. Tile Integrity, Shared Files Changed, and Interior Build Time

| Check | Value |
| --- | --- |
| Untouched MONET tiles SHA-256 byte-identical | `1815 / 1815` (`0` mismatches; `247.10 MB`) |
| Untouched MONET room files (`bin`/`json`/`mosaic`) SHA-256 identical | `5415 / 5415` (`0` mismatches) |
| Rebuilt KTX2 tile files | `85` files (`11.44 MB`, `4.42%` of tile bytes) |
| Shared monolithic files changed (16) | `top.json`, `top.json.gz`, `top-atlas.webp`, `proto-aux/faces/<world>/faces.webp`, `proto-aux/faces/<world>/faces.json`, `proto-aux/shapes/<world>/shapes.json`, `proto-aux/shapes/<world>/shapes.bin`, `proto-aux/shapes/<world>/wrap.bin`, `proto-aux/shapes/<world>/wrap2.json`, `proto-aux/shapes/<world>/wrap2.bin`, `proto-aux/map/<world>/hulls.json`, `proto-aux/names/<world>/names.json`, `proto-aux/tiles/<world>/web/far.ktx2`, `proto-aux/tiles/<world>/web/colour.png`, `proto-aux/tiles/<world>/web/manifest.json`, `proto-aux/tiles/<world>/web/mid-10.ktx2` |
| Standard interiors build time (`interior.py`, 10 workers) | `326.1 s` wall (`3195.2 s` CPU; `2793.9 s` UMAP+PCA+blend CPU; `0` fallbacks) |
| Round 4 fixed `8×8×8` shortcut build time (interiors + sidecars) | `46.4 s` wall (R4 total `874.0 s` vs R5 total `1042.8 s`) |
| Naming (`<= $1.00` cap) | `46` reused exact R4, `16` Haiku (`$0.00588`), `19` local metadata (`0` NC images sent) |
| Mid atlas dimensions | `7912×8096 px` (`fits_8192 = True`) |

---

## Automated Playwright Verification

- **Desktop (`1440×900`):** `15` screenshots (`overview`, 1 region per arriving domain, 3 untouched MONET rooms `0 / 100 / 500`, and 4 interiors: `1825` Decorative Initial Letters, `1805` Decorated Book Covers, `1842` Colorectal Tissue Micrographs, `1877` Spiral Unbarred Galaxies 10). **`0` JS page errors**; `3` standard optional `.gz` 404 probes before clean fallback.
- **Phone (`390×844`):** `15` screenshots covering the same 15 views including all 4 interiors (`hasCell = true` on all 4). **`0` JS page errors**; `3` standard optional `.gz` 404 probes.
- Files saved at `gsv:/data2/hunt-lab/cluster/surgery-view/shots/r5-{desktop,phone}-*.png`.

## Limits Used

- **Disk:** `6.8 / 10.0` GiB under `surgery-r5-*` + `proto-aux/*/surgery-r5-*` + `r5/` (`858 GiB` free on `/data2`, well above `150 GiB` floor; `0` on `/` or `/tmp`).
- **GPU:** `~0.10 / 1.0` GPU stage-hour (coupled diagnostic + causal isolation + decoupled end-state GPU score verification, all through `lease()` and 26 GiB cap).
- **CPU:** `~8.1 / 30` CPU core-hours (world build `3.95` core-h incl. `0.89` core-h for 81 `interior.py` rooms; Playwright `~4.0` core-h under SwiftShader; all via `systemd-run --user` with `MemoryMax` and `RuntimeMaxSec`).
- **Money:** `$0.00588 / $1.00` naming (`0` non-commercial images sent externally).
- **Wall clock:** `~1.2 / 4.0` hours. **Kernel alerts:** `0`.

## What Was Not Done

- **No changes to the map algorithm or existing worlds:** `world-monet-v1-e3dbal-flat`, `surgery-r2-*`, `surgery-r3-*`, `surgery-r4-*`, `~/code/latent-hunt-lab`, and both moonshine articles were left untouched.
- **No deterministic rewrite of `_gpu_emeans`:** We isolated CUDA float32 `index_add_` non-determinism in `r3_c4_whole_recipe._gpu_emeans` (`14/1,961` centroids on `rxrx1` differed across identical-seed calls) during the stop-gate diagnosis, but did not alter Round 3/4 code; decoupling room balancing from obstacle spheres kept R5's map coordinates bit-for-bit identical to Round 4.
- **No centroid-leaf (`e3_world_labels.py`) interior mode for new rooms:** New rooms used `interior.py` (`UMAP`, `alpha = 0.5`, `TARGET_LEAF = 74`, `PER_LEAF = 8`) per the plan rather than `monet_world.interior_v1`'s `2^18` centroid-leaf k-means (`mean 255`, `PER_LEAF = 4`), which explains why R5 new rooms have more leaves per room (median `157` vs `36`) and more `<= 10`-image edge cells (`21.35%` vs `0.04%`, still down sharply from R4's `39.61%`) alongside much smaller max leaves (`607` vs `3,737`).
- **Two rooms still slightly above `23,060` after final dwarf merges:** `gz2` room `1877` (`25,842`) and `nih_cxr` room `1885` (`23,738`) sit modestly above `23,060` (well below existing MONET's `43,591` max) because their sub-splits would have created `< 2,839` dwarfs or absorbed a dwarf on the final pass.
- **No remote git push:** All commits remain local on GSV.

---

Regenerate these tables:
```bash
/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python /home/enjalot/code/latent-basemap/experiments/local_surgery_20261123/r5_tables.py
```
