# Stage S5 — Sealed Multi-Seed Confirmation Matrix (Locked `FROZEN_RECIPE_V2`)

**Date:** 2026-11-30  
**Locked Recipe SHA-256:** `860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831`  
**Artifacts (SHA-256 verified):**
- `<artifacts>/recipe-v2-20261129/s5/vision_summary.json` (`.sha256`)
- `<artifacts>/recipe-v2-20261129/s5/text_summary.json` (`.sha256`)
- `<artifacts>/recipe-v2-20261129/s5/cli_104m_summary.json` (`.sha256`)
- `<artifacts>/recipe-v2-20261129/s5/summary.json` (`.sha256`)
**Code:** `experiments/recipe_v2_20261129/s5_vision.py`, `s5_text.py`, `s5_cli_104m.py`, `scripts/build_v2_tables.py`

## Key Findings & Honest Caveats (Top Summary)

1. **S5.1a — Vision 7-Dataset Sequential Confirmation on `MONET 19.33M` (Forward + Reverse, 3D & 2D, 3 Seeds):**
   - With zero retuning under locked `FROZEN_RECIPE_V2_SHA256`, sequential arrival order sensitivity stays tightly bounded: max Forward-vs-Reverse spread on `wide@400` is **`1.10 pt` in 3D** (`nct_crc`; `<= 0.70 pt` on the other 6 collections, down to `0.01–0.02 pt` on `nih_cxr`, `gz2`, `rxrx1`) and **`1.90 pt` in 2D** (`prelinger`; `<= 0.79 pt` on all others).
   - **Invariants hold across every seed and order:** `100.0%` of the 19.33M base $T_0$ rows remain bitwise unmoved (`3D=True`, `2D=True`), max cell occupancy stays `<= 5,906` (`<< 65,535`), and repeated GPU surgery replay is **100.0% bitwise deterministic** (`bl250k max_abs_diff=0.0`, `rxrx1 max_abs_diff=0.0`).
   - **Raw 1,536-d DINOv2 ViT-g vs. PCA-768 intra-collection truth** agrees within **`0.04–0.36 pt`** across all six collections that have raw 1,536-d embeddings on disk (`prelinger` only exists as PCA-768).
2. **S5.1b — Unseen Arrival Suite (`Quick, Draw!`, Native 1,152-d `SigLIP 2`) & Honest Coverage Note:**
   - **`Quick, Draw!` (`517.5K`):** The Stage S3 hubness-aware outskirt gate automatically detects its severe hub collapse (`uniq_top1 = 0.121`, vs. healthy arrivals `> 0.35`) and routes it cleanly into outskirts (`3D wide@400 = 59.89`, `B@15 = 11.11`; `2D wide@400 = 57.74`, `B@15 = 9.99`), resolving the legacy `2.479` vs. `2.5` threshold cliff without coastal tuning leakage.
   - **Native 1,152-d `SigLIP 2` (`2.01M` MONET + `1.08M` British Library):** Generalizes directly to a different vision-language embedding space with no parameter edits (`3D base old w@400 = 57.87`, `arr w@400 = 39.84`, `B@15 = 11.83`; `2D 54.27 / 38.27 / 10.76`).
   - **Honest absence on disk:** `Places365` (`1.80M`) and `Met` embeddings were **not materialized on disk** under `/data` or `/data2` on the workstation (`world104` contains the other 8 collections). Rather than downloading unapproved external datasets or fabricating rows, both are logged explicitly as absent in `s5/vision_summary.json` and Table S5.1b.
3. **S5.1c — 4-Way Mixed Batch Single-Call Routing (`500K` combined rows in one `apply_arrival` call):**
   - Concatenating `200K familiar MONET + 100K bl250k + 100K gz2 + 100K nih_cxr` into a single unlabeled batch cleanly routes all four regimes simultaneously via per-component mutual-5NN routing:
     - `familiar_monet`: `98.51%` inside $T_0$ $r_{95}$ (3D `w@400 = 81.28`, `B@15 = 19.00`);
     - `bl250k`: `99.97%` interior near-novel (3D `w@400 = 77.51`, `B@15 = 17.32`);
     - `gz2`: `99.94%` coastal island (3D `w@400 = 70.18`);
     - `nih_cxr`: `100.00%` distinct coastal island (3D `w@400 = 67.98`), separated from `gz2` by **`119.56 r_unit` in 3D** and **`191.54 r_unit` in 2D**.
4. **S5.2 — Native-Encoder Text Surgery (`OpenAlex 18.27M` & `MiniLM 42M`, 3D, 3 Seeds):**
   - **`OpenAlex 18.27M` Chronological (`15.22M < 2023` base + 3 annual waves `2023`, `2024`, `2025–2026`):** Completes in `224.0 s` with `100.0%` $T_0$ bitwise unmoved and matches a full 18.27M from-scratch rebuild within **`0.35 pt`** on `new wide@400` (`67.17` vs `67.52`) and **`0.48 pt`** on 15-NN `field` purity (`57.75%` vs `58.23%`).
   - **`OpenAlex 18.27M` 3-Subfield Withheld (`665.7K` arriving works, `52.5 s`):** Honest trade-off — `Recipe v2` trails full rebuild by `-5.77 pt` on `new wide@400` (`64.82` vs `70.59`), while **beating full rebuild on every 15-NN semantic purity metric**: `field 68.82% vs 65.27%` (`+3.55 pt`), `subfield 57.06% vs 52.23%` (`+4.83 pt`), and `topic 35.91% vs 33.82%` (`+2.09 pt`), because cohesive withheld-subfield surgery pockets resist cross-field mixing.
   - **`MiniLM 42M` (`41.96M` English Wikipedia base + 5 sequential arrivals: `code`, `bluesky 500K`, `danish`, `latin`, `cebuano`):** All 5 sequential arrivals finish in **`42.4 s` total** (`100.0%` $T_0$ bitwise unmoved; `old w@400 = 55.19`, arriving `w@400 = 48.00–79.30`).
5. **S5.3 — 103.65M MONET End-to-End `python -m basemap.recipe` CLI Confirmation (3D & 2D -> `106.03M` Rows):**
   - Executed end-to-end through the real CLI (`init -> top --dreams -> chain -> rows -> rooms -> client -> query -> 8 sequential update calls -> score`) in both 3D and 2D with zero script shortcuts.
   - **`top --dreams` runs in `46.7 s` (3D) and `45.7 s` (2D)**, producing 103.65M base maps with `3D in w@400 = 93.46 / w@10k = 73.75` and `2D in w@400 = 93.42 / w@10k = 71.59` — **improving 2D `wide@10k` by `+11.44 pt`** over the legacy `U05` 2D map (`60.15`) and **beating the 3-hour GPU `N6` 3D map (`68.58`) by `+5.17 pt` in 3D and `+3.01 pt` even in 2D**!
   - Client `pq64-d50` inductive OOS (`query` on `100,000` unseen `newimg-rows.npy` in `95.5 s` 3D / `98.3 s` 2D) matches in-map accuracy (`3D OOS w@400 = 93.92 / w@10k = 74.99`; `2D OOS w@400 = 93.69 / w@10k = 72.56`).
   - Across all 8 sequential `world104` CLI `update` calls (`+2,379,021` rows -> `106,028,696` total):
     - All `103,649,675` base coordinates are **100.0% SHA-256 bitwise unmoved** in both 3D and 2D.
     - Peak cell occupancy rises only from `869` to **`20,689`** (on `nih_cxr`) — **`2.01×` lower than legacy `world104` NIH pile-up (`41,603`) and `3.17×` below the `u16` `65,535` ceiling** — directly validating the Stage S3 `overload_factor = 2.0` child-splitting fix at 106M scale.
   - **Engineering note caught & fixed in Stage S5.3 / S6:** Running `rooms` on 1,048,576 centroids exposed a >30-minute CPU bottleneck in `space_rooms_numpy` and dense `KMeans` on `micro_cells`. Promoting GPU `space_rooms` in `basemap/recipe/__main__.py` and `MiniBatchKMeans` for `len(live) > 300_000` in `basemap/recipe/rooms.py` brought 104M `rooms` wall time down to `180 s` (3D) and `202 s` (2D).

---

## Verified Quantitative Tables (Emitted by `scripts/build_v2_tables.py --stage s5`)

> Verified locked `FROZEN_RECIPE_V2_SHA256 = 860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831` on `s5/summary.json`.

### Table S5.1a: Vision 7-Dataset Sequential Confirmation on `MONET 19.33M` (Forward + Reverse, 3D & 2D, 3 Seeds)

| Dim | Dataset | Fwd w@15 | Fwd w@400 | Fwd w@10k | Fwd B@15 | Fwd wide_t0@400 | Rev w@400 | Order Spread (w@400) | Intra PCA-768 / DINO-1536 w@400 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D | `bl250k` | 96.94 | 75.29 | 28.95 | 11.59 | 27.81 | 75.08 | 0.21 | 16.62 / 16.33 |
| 3D | `rxrx1` | 94.86 | 72.18 | 39.97 | 6.61 | 0.00 | 72.16 | 0.02 | 6.35 / 6.25 |
| 3D | `nct_crc` | 97.16 | 83.00 | 41.65 | 11.66 | 0.02 | 81.90 | 1.10 | 9.37 / 9.41 |
| 3D | `prelinger` | 94.73 | 66.67 | 18.83 | 8.42 | 30.59 | 67.37 | 0.70 | — (no 1536d) |
| 3D | `rxrx3` | 88.88 | 57.37 | 28.92 | 4.22 | 0.08 | 56.95 | 0.42 | 6.32 / 5.96 |
| 3D | `gz2` | 91.56 | 64.29 | 28.57 | 6.01 | 2.02 | 64.31 | 0.02 | 7.01 / 6.74 |
| 3D | `nih_cxr` | 88.41 | 75.10 | 37.39 | 3.94 | 0.01 | 75.11 | 0.01 | 3.49 / 3.40 |
| 2D | `bl250k` | 96.44 | 70.32 | 25.60 | 11.09 | 24.08 | 71.11 | 0.79 | 15.96 / 15.72 |
| 2D | `rxrx1` | 94.18 | 69.33 | 32.63 | 5.95 | 0.00 | 68.70 | 0.63 | 6.01 / 5.90 |
| 2D | `nct_crc` | 94.86 | 80.73 | 40.65 | 10.53 | 0.77 | 80.21 | 0.52 | 8.95 / 9.01 |
| 2D | `prelinger` | 94.26 | 56.24 | 16.55 | 7.98 | 30.01 | 54.34 | 1.90 | — (no 1536d) |
| 2D | `rxrx3` | 88.77 | 56.24 | 27.79 | 4.08 | 0.08 | 55.55 | 0.69 | 6.25 / 5.89 |
| 2D | `gz2` | 90.73 | 62.46 | 26.36 | 5.22 | 2.01 | 62.49 | 0.03 | 6.78 / 6.55 |
| 2D | `nih_cxr` | 87.27 | 74.17 | 36.25 | 3.28 | 0.00 | 74.20 | 0.03 | 3.41 / 3.31 |

- **Invariants:** 3D max order spread `wide@400 = 1.10 pt`, 2D max order spread `1.90 pt`; max cell occupancy `<= 5,906` (`<< 65,535`); 100.0% $T_0$ bitwise unmoved (`3D=True`, `2D=True`); GPU replay bitwise determinism: `bl250k max_diff=0.0`, `rxrx1 max_diff=0.0`.

### Table S5.1b: Unseen Arrival Suite (`Quick, Draw!` 517.5K & Native 1,152-d `SigLIP 2` 2.01M+1.08M, 3 Seeds)

| Unseen Arrival | Dim | Base Old w@400 | Arr w@15 | Arr w@400 | Arr w@10k | Arr B@15 | Arr wide_t0@400 | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Quick, Draw!` (`517.5K`) | 3D | 75.68 | 94.23 | 59.89 | 17.87 | 11.11 | 0.17 | hub collapse caught (`uniq_top1=0.121`) |
| `Quick, Draw!` (`517.5K`) | 2D | 74.57 | 93.84 | 57.74 | 16.31 | 9.99 | 0.00 | hub collapse caught (`uniq_top1=0.121`) |
| `SigLIP 2` (`2.01M + 1.08M BL`) | 3D | 57.87 | 76.76 | 39.84 | 9.40 | 11.83 | 0.02 | native 1,152-d vision-language |
| `SigLIP 2` (`2.01M + 1.08M BL`) | 2D | 54.27 | 75.40 | 38.27 | 8.75 | 10.76 | 0.08 | native 1,152-d vision-language |
| `Places365` & `Met` | — | — | — | — | — | — | — | not materialized on disk (`/data`, `/data2`) |

### Table S5.1c: 4-Way Mixed Batch Single-Call Routing (`200K fam MONET + 100K bl250k + 100K gz2 + 100K nih_cxr`, 3 Seeds)

| Dim | Slice | Outside $T_0$ $r_{95}$% | w@15 | w@400 | w@10k | B@15 | `gz2`–`nih_cxr` Island Sep ($r_{\text{unit}}$) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D | `old` | — | 96.89 | 80.99 | 42.87 | 13.01 | — |
| 3D | `familiar_monet` | 1.49% | 96.24 | 81.28 | 43.14 | 19.00 | — |
| 3D | `bl250k` | 0.03% | 97.33 | 77.51 | 28.60 | 17.32 | — |
| 3D | `gz2` | 99.94% | 95.77 | 70.18 | 35.77 | 8.15 | — |
| 3D | `nih_cxr` | 100.00% | 82.97 | 67.98 | 26.43 | 3.21 | 119.56 |
| 2D | `old` | — | 96.49 | 80.31 | 40.64 | 12.08 | — |
| 2D | `familiar_monet` | 1.37% | 96.08 | 80.79 | 40.85 | 17.48 | — |
| 2D | `bl250k` | 0.03% | 96.97 | 72.55 | 25.08 | 16.56 | — |
| 2D | `gz2` | 99.76% | 95.37 | 67.14 | 31.79 | 7.57 | — |
| 2D | `nih_cxr` | 100.00% | 80.06 | 66.34 | 25.36 | 2.79 | 191.54 |

### Table S5.2a: Native-Encoder Text Surgery — `OpenAlex 18.27M` Chronological & 3-Subfield Withheld (3D, 3 Seeds)

| Scenario | Arm | Wall (s) | $T_0$ Unmoved | Old w@400 | New w@15 | New w@400 | New B@15 | New Field@15 | New Subfield@15 | New Topic@15 |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chronological (`<2023` + 3 annual waves) | **`Recipe v2` Surgery** | 224.0 | 100.0% | 66.21 | 92.98 | 67.17 | 10.47 | 57.75 | 41.25 | 33.26 |
| Chronological (`<2023` + 3 annual waves) | Full 18.27M Rebuild | full | 0.0% | 66.39 | 94.20 | 67.52 | 13.09 | 58.23 | 41.95 | 33.70 |
| 3-Subfield Withheld (`665.7K`) | **`Recipe v2` Surgery** | 52.5 | 100.0% | 66.65 | 92.69 | 64.82 | 9.81 | 68.82 | 57.06 | 35.91 |
| 3-Subfield Withheld (`665.7K`) | Full 18.27M Rebuild | full | 0.0% | 67.04 | 94.50 | 70.59 | 12.61 | 65.27 | 52.23 | 33.82 |

### Table S5.2b: Native-Encoder Text Surgery — `MiniLM 42M` (`wiki-minilm` 41.96M + 5 Sequential Arrivals, 3D, 3 Seeds)

| Domain | Rows | w@15 | w@400 | w@10k | B@15 | wide_t0@400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wikipedia-en` (base $T_0$, 100.0% unmoved) | 41,963,755 | — | 55.19 | 15.51 | — | — |
| `code` | 50,000 | 87.41 | 48.00 | 10.03 | 17.66 | 10.56 |
| `bluesky` | 500,000 | 81.94 | 49.00 | 16.00 | 11.12 | 13.51 |
| `danish` | 23,084 | 88.91 | 67.89 | 30.49 | 7.54 | 5.36 |
| `latin` | 50,000 | 84.25 | 54.35 | 30.63 | 5.29 | 3.97 |
| `cebuano` | 3,537 | 94.34 | 79.30 | 8.59 | 22.44 | 8.11 |

- **Total wall time for all 5 sequential arrivals on 41.96M base:** `42.4 s` (`t0_bitwise_unmoved_all=True`).

### Table S5.3: 103.65M MONET End-to-End `python -m basemap.recipe` CLI Confirmation (3D & 2D, Base + 8 `world104` Collections -> 106.00M Rows)

| Dim | Base Rows -> Final Rows | `top --dreams` (s) | Base In w@400 / w@10k / B@15 | Base OOS `pq64-d50` w@400 / w@10k / B@15 | 100K Client `query` (s) | Base Max Occ -> Final Max Occ | 103.65M Bitwise Unmoved |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 3D | 103,649,675 -> 106,028,696 | 46.7 | 93.46 / 73.75 / 10.57 | 93.92 / 74.99 / 9.91 | 95.5 | 869 -> 20,689 | 100.0% (SHA-256 eq) |
| 2D | 103,649,675 -> 106,028,696 | 45.7 | 93.42 / 71.59 / 9.63 | 93.69 / 72.56 / 8.93 | 98.3 | 869 -> 20,689 | 100.0% (SHA-256 eq) |

| Step | Collection | Rows Added | 3D Centroids Added / Wall (s) / Max Occ | 2D Centroids Added / Wall (s) / Max Occ |
| ---: | --- | ---: | ---: | ---: |
| 1 | `bl` | 1,080,814 | +12,298 / 310.0s / 869 | +12,298 / 316.0s / 869 |
| 2 | `gz2` | 208,563 | +3,555 / 74.7s / 1,753 | +3,555 / 70.8s / 1,753 |
| 3 | `nct_crc` | 100,000 | +1,135 / 40.4s / 6,221 | +1,135 / 40.0s / 6,221 |
| 4 | `nih_cxr` | 100,908 | +152 / 41.6s / 20,689 | +152 / 41.5s / 20,689 |
| 5 | `prelinger` | 23,125 | +240 / 9.9s / 20,689 | +240 / 10.0s / 20,689 |
| 6 | `quickdraw` | 517,500 | +7,150 / 130.6s / 20,689 | +7,150 / 130.5s / 20,689 |
| 7 | `rxrx1` | 125,510 | +1,624 / 39.0s / 20,689 | +1,624 / 39.1s / 20,689 |
| 8 | `rxrx3` | 222,601 | +2,794 / 61.0s / 20,689 | +2,794 / 60.7s / 20,689 |
