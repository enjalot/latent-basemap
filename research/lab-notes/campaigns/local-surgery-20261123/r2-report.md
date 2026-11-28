# Local Surgery Round 2 — Report

Date: 2026-11-24
Plan: `latent-labs/guides/plan-local-surgery-round2-20261124.md`
Part A record corrections: `latent-labs` commit `c8f29fd` (all Round 1 pages and `MapUpdates.tsx.patch` revised in place and marked `Revised 2026-11-24`).
Part B pages: `r2-b1-learning.md`, `r2-b2-learning.md`, `r2-b3-learning.md`, `r2-b4-learning.md`, `r2-b5-learning.md`, `r2-b6-learning.md`.
Frozen settings: `gsv:/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-r2.json` (`sha256: da66d33572993be24ad1bbf2a0d3e12e0a99958e635d99e70ef08490452a2d16`).

---

## Six Answers for the Owner (Lines and Misses Stated Plainly)

> **Revised 2026-11-24 (round 3) — Root cause of Round 2 table errors:** When `r2-report.md` was originally drafted after context compaction, Tables B3 and B4 were hand-transcribed from the compacted summary and memory rather than generated from `r2/b3_placement/*.json` and `r2/b4_midrange/b4_step23_summary.json`. That hand-transcription swapped/garbled British Library `1c`/`1d`, mis-transcribed RxRx1 `1c`/`1d` (making `1e` appear above them when `1c` and `1d` actually scored higher), substituted stale room-distance/book-adjacency numbers (`3.50` rad / `29%`) instead of the JSON values (`5.46` rad / `1.4%`), and slightly altered Tier 1 `arm2_ft`. All B3 and B4 tables below have been regenerated directly from the JSON files by `r3_tables.py`.

| # | Question | Target Line | Outcome | Plain Answer (including misses and caveats) |
| --- | --- | --- | --- | --- |
| **1** | **Growing domain arriving over several rounds (B1):** can it recover lost mid-range quality, and what is the cost in moved rows? | At round 8, new rows within `2.0 pts` of one-shot surgery (`94.25` at 100, `85.79` at 400) with `100%` of Round 0 unmoved; prefer fewer new-origin row moves. | **MET (`final` & `every`, 1 seed, 1 schedule)**; `baseline` and `grown` **MISS** at 400. | Refitting new-origin regions **once after arrival completes (`final`)** recovers mid-range quality to **`92.76` at 100 (`−1.49`)** and **`84.16` at 400 (`−1.63`)** while keeping **`100.0%` of Round 0 rows unmoved** (`disp_p95 = 2.35` rad, run under the old spring). Every refit moves **`81–100%` of a refitted region's rows** (`dMed 0.57–1.35` 3D units): `every` passes (`92.50 / 84.05`) only by moving `6,506,076` cumulative rows (`4.0×` more churn than `final`'s `1,645,899`), and `grown` (`>=1.5×`) misses at 400 (`82.31`, `−3.48`). Note: `final` requires hindsight and was tested on one schedule and one seed; causal `settled` triggers are tested in Round 3 C4. |
| **2** | **Room creep over many rounds (B2):** can existing rooms be kept from creeping over 24 rounds? | At round 24: `disp_p95 < 1.0` rad, `5-NN >= 95%`, shell overlap no worse than baseline. | **MET on displacement, 5-NN, and raw shell overlap (`home`, `pinned`, `reset`; `home` adopted)**; caveat on `1.95×` spacing-buffer pairs. | Root cause confirmed in code (`s6_growth_replay.py:478`, `common.py:192`): Round 1's spring pulled rooms toward round `r−1`, not Round 0, causing `baseline` to drift to **`disp_p95 = 5.800` rad, `5-NN = 92.85%`** at round 24 (MISS). Anchoring the spring to Round 0 (**`home`**) cuts round-24 displacement `215×` to **`0.027` rad** with **`5-NN = 99.76%`**, `ρ = 1.00000`, identical row scores, and **`0` raw shell overlaps** (`0 == 0` vs baseline). Strict **`pinned`** hits `0.000` rad / `100.00%` / `0` raw overlaps. Inside the expanded `1.95×` spacing buffer, `home` (`735` pairs, `maxR=0.70`) and `pinned` (`715`, `maxR=1.03`) leave `~1.7×` more tight-margin pairs than `baseline` (`422`), which only cleared them by letting Round 0 drift `5.8` rad. |
| **3** | **Far-novel material landing in the middle (B3) — Revised 2026-11-24 (round 3):** can it move to open space without hurting near-novel adjacency? | RxRx1 & RxRx3 median `<= 2` MONET rooms within `3` radii; no loss `> 1.0 pt` at `15` or `100` on any tier; `>= 50%` of BL rooms within `3` radii of a MONET book/illustration room. | **NOT ANSWERED / MISS on BL `<= 3` rad (`1.4–3.0%`).** | The `<= 2` room-count line was **already met by the old `1b` baseline** (`1.33` on RxRx1, `1.00` on RxRx3) and therefore decided nothing. In the regenerated 3-seed tables, **`1c` is equal or higher than `1e` on scores** (BL `1c` `92.25/82.06` vs `1e` `92.42/82.50`; RxRx1 `1c` `92.85/90.40/83.75` vs `1e` `92.49/90.10/82.81`; RxRx3 `1c` `93.65/90.42/74.89` vs `1e` `93.80/90.59/74.97`). On BL, `share_new_rooms_with_book_t0_in_3rad` is `1.4%` (`1b`), `1.4%` (`1c`), `0.0%` (`1d`), and `3.0%` (`1e`) (all MISS `>= 50%`). Same-camera screenshots show RxRx3 inside the map silhouette under every rule. Deferred to Round 3 C1 & C2. |
| **4** | **Mid-range gap on near-novel material (B4) — Revised 2026-11-24 (round 3):** can anchor placement close BL's gap to a rebuild? | Rule chosen on Tier 1 brings BL within `2.0 pts` of rebuild at `100` and `400` across 3 seeds; otherwise step 3 query split is the finding. | **MISS on aggregate BL (`1c`: `−2.65 / −3.27`, `1e`: `−2.48 / −2.83` vs `arm2_ft`)**; **Step 3 split (seed 0 only) isolates the gap.** | Across 3 seeds, `1c`, `1d`, and `1e` beat `1b` on BL beyond seed spread (`+2.16–2.72` at 400), yet none comes within `2.0 pts` of `arm2_ft` (`94.90 / 85.33`). On **seed 0 only** (repeated on 3 seeds in Round 3 C5), splitting BL's `1,536` queries shows all-BL (`36.1%`) and lightly mixed (`35.3%`) queries pass or beat `arm2_ft`, while the `28.6%` heavily mixed queries (`> 20` MONET in true top-100) account for the miss (`1c`: `−4.51/−8.85`, `1e`: `−4.93/−8.73`). 4k anchored fine-tune steps fix Arm 2's Tier 1 `k=2000` collapse (`47.31 → 68.02`). |
| **5** | **Second-pass rule on fresh data (B5) — Revised 2026-11-24 (round 3):** does `> 100 rows/new fine centroid` hold out of sample? | On every fresh dataset (3 seeds, prediction recorded before pass 2), rule's choice within `0.5 pt` of better version at `15` and `100`. | **Second-pass branch NOT EXERCISED on fresh data**; **RxRx3 MISSES at `100` (`−2.82`) across 3 seeds.** | The rule chose `1-pass` on all three fresh datasets (`prelinger`, `bl_covers_disjoint`, `bl_plates_disjoint`; `rpc = 70.6–77.5 <= 100`) and `1-pass` was fine (`<= 0.22 pt` from the higher score); the `> 100` second-pass branch never triggered on fresh data. On Round 1's `RxRx3` (`rpc = 116.2 > 100`), `2-pass` gains `+2.88` at 15 (`93.56→96.44`) **but loses `−2.82` at 100 (`90.42→87.60`)** across 3 seeds. Tested properly in Round 3 C3 & C6. |
| **6** | **One real updated hunt world (B6):** actual cost, SHA-256 tile verification, and flyable world. | Selective rebuild from `world-monet-v1-e3dbal-flat`, SHA-256 check of every untouched tile, desktop + phone screenshots, LAN link. | **MET (both BL and optional RxRx3 built and verified; not yet flown by the owner).** | **BL (`surgery-r2-bl-e3dbal-flat`, `1,827` rooms):** **`1,815 / 1,815` (`100.0%`)** untouched KTX2 tiles SHA-256 byte-identical; **`26 / 1,841` tile files (`1.41%`)** / **`4.32 MB / 251.43 MB` (`1.72%`)** rebuilt in `30.6 s` (`342.9 s` total incl. `136.2 s` BL thumb blob + `$0.0081` Haiku naming for 22 rooms). **RxRx3 (`surgery-r2-rxrx3-e3dbal-flat`, optional):** **`1,815 / 1,815` (`100.0%`)** untouched tiles identical; `26 / 1,841` (`1.91%` bytes) rebuilt in `47.5 s` (`144.8 s` total, `$0.00` local metadata names, zero RxRx images off-machine). `0` JS errors on desktop & phone Playwright screenshots. Monolithic shared sidecars (`shapes.bin`, `wrap2.bin`, `top-atlas.webp`, `faces.webp`, `top.json`) still rewrite (`3.9–4.1%` of non-blob world bytes). |

---

## Live Updated Hunt Worlds (Ready to Fly on LAN)

- **British Library 250K + MONET 19.33M (`1,827` rooms, Haiku-named):**
  `http://gsv.local:8800/hunt-lab/data/cluster/surgery-r2-viewer/#world=surgery-r2-bl-e3dbal-flat`
- **RxRx3-core 222.6K + MONET 19.33M (`1,827` rooms, local metadata names):**
  `http://gsv.local:8800/hunt-lab/data/cluster/surgery-r2-viewer/#world=surgery-r2-rxrx3-e3dbal-flat`
- **Automated desktop (`1440×900`) and phone (`390×844`) screenshots:**
  `gsv:/data2/hunt-lab/cluster/surgery-view/shots/r2-b6-*.png` (and 16 same-camera placement screenshots `r2-b3-*.png`).

---

## Per-Experiment Tables

### Table B1 — Eight-Round Growing-Region Refit (`r2-b1-learning.md`)

Same 8-round schedule & seed as Round 1 S6 (`15.56M → 19.33M`, 12 withheld domains arriving in thirds). One-shot surgery reference (seed 0): `W@15 = 98.42`, `W@100 = 94.25`, `W@400 = 85.79`.

| Variant | Refit schedule | R8 New `W@15` | R8 New `W@100` (vs 1-shot) | R8 New `W@400` (vs 1-shot) | R8 `B15` | R0 unmoved | Cumulative new-origin rows moved | Moved % / refit round | R8 T0 `disp_p95` | `<= 2.0 pt` line (`100` & `400`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline` | Never | `97.87` | `92.63` (`−1.62`) | `79.80` (`−5.99`) | `8.41` | `100.0%` | `0` | `0%` | `2.90` rad | **MISS (`400`)** |
| `every` | Every active round | `98.52` | `92.50` (`−1.75`) | `84.05` (`−1.74`) | `13.41` | `100.0%` | `6,506,076` | `81–100%` | `4.52` rad | PASS (high churn) |
| `grown` | When mass `>= 1.5×` | `98.55` | `92.59` (`−1.66`) | `82.31` (`−3.48`) | `11.93` | `100.0%` | `2,192,674` | `85–100%` | `2.65` rad | **MISS (`400`)** |
| **`final`** | **Once after R8** | **`98.73`** | **`92.76` (`−1.49`)** | **`84.16` (`−1.63`)** | **`13.29`** | **`100.0%`** | **`1,645,899`** | **`97.3%` (once)** | **`2.35` rad** | **PASS (winner)** |

### Table B2 — 24-Round Room Creep (`r2-b2-learning.md`)

Same `3.77M` batch split into 24 rounds (`1,556` untouched T0 rooms, `1,749` total rooms at R24). Row scores are identical across all 4 variants (old `98.88 / 94.71 / 87.82`, new novel `97.67 / 92.05 / 79.34`).

| Variant | Spring anchor | R8 `disp_p95` | R16 `disp_p95` | **R24 `disp_p95`** (`< 1.0`) | **R24 `5-NN`** (`>= 95%`) | R24 `ρ` | R24 raw shell overlaps (`d < r_i + r_j`) | R24 `1.95×` spacing-buffer pairs (`maxR`) | Line verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline` | Round `r − 1` | `2.075` | `4.198` | `5.800` rad | `92.85%` | `0.9956` | `0` | `422` (`0.26`) | **MISS** |
| **`home`** | **Always Round 0** | **`0.017`** | **`0.025`** | **`0.027` rad** | **`99.76%`** | **`1.00000`** | **`0`** | `735` (`0.70`) | **PASS** (margin caveat) |
| `pinned` | R0 strictly fixed | `0.000` | `0.000` | `0.000` rad | `100.00%` | `1.00000` | `0` | `715` (`1.03`) | **PASS** (margin caveat) |
| `reset` | R0 every 8 rounds | `0.017` | `0.024` | `0.028` rad | `99.74%` | `1.00000` | `0` | `741` (`0.70`) | **PASS** (margin caveat) |

### Table B3 — Placement Rules `1b`, `1c`, `1d`, `1e` Across All 4 DINOv2 Tiers (Revised 2026-11-24 (round 3), regenerated by `r3_tables.py`)

### Tier 1 (3-seed confirmation from `r2/b3_placement/b3_summary.json`)

| Rule | Seeds | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | All-new `near_rad` | Most-iso `near_rad` (`w3` med) | Least-iso `w3` med (`any <= 3r`) | T0 `disp_p95` | `inSph` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1b` | 3 | 98.52 (±0.14) | 94.12 (±0.12) | 86.07 (±0.24) | 74.54 (±0.57) | 12.80 (±0.49) | 8.36 | 7.84 (0.00) | 0.00 (1.4%) | 0.65 | 6.09% |
| `1c` | 3 | 98.56 (±0.08) | 94.03 (±0.23) | 85.97 (±0.39) | 74.38 (±0.86) | 12.92 (±0.39) | 9.41 | 9.08 (0.00) | 0.00 (0.0%) | 0.44 | 5.88% |
| `1d` | 3 | 98.55 (±0.09) | 94.09 (±0.12) | 86.40 (±0.53) | 76.56 (±0.62) | 12.18 (±0.48) | 38.68 | 35.89 (0.00) | 0.00 (0.0%) | 0.02 | 4.22% |
| `1e` | 3 | 98.58 (±0.12) | 94.02 (±0.10) | 86.01 (±0.29) | 76.87 (±0.51) | 12.50 (±0.41) | 8.43 | 8.17 (0.00) | 0.00 (0.0%) | 0.46 | 4.26% |

### External Tiers (3-seed means & half-range from `r2/b3_placement/{t2b_bl,t3_rxrx1,t3_rxrx3}_b3.json`)

| Tier | Rule | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | `near_rad` med | `w3` med / mean | `any <= 3r` | BL `book <= 3r` | T0 `disp_p95` | `inSph` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| BL 250K | `1b` | 99.07 (±0.09) | 91.70 (±0.20) | 79.90 (±0.39) | 66.94 (±0.40) | 13.79 (±0.06) | 5.46 | 0.00 / 0.01 | 1.4% | 1.4% | 0.32 | 13.32% |
| BL 250K | `1c` | 99.08 (±0.12) | 92.25 (±0.06) | 82.06 (±0.21) | 68.67 (±0.40) | 13.93 (±0.24) | 6.57 | 0.00 / 0.01 | 1.4% | 1.4% | 0.67 | 12.21% |
| BL 250K | `1d` | 99.00 (±0.10) | 92.40 (±0.12) | 82.62 (±0.20) | 70.37 (±0.27) | 13.55 (±0.34) | 15.18 | 0.00 / 0.00 | 0.0% | 0.0% | 0.00 | 8.90% |
| BL 250K | `1e` | 99.07 (±0.11) | 92.42 (±0.09) | 82.50 (±0.21) | 70.24 (±0.25) | 13.99 (±0.29) | 4.53 | 0.00 / 0.03 | 3.0% | 3.0% | 0.02 | 9.06% |
| RxRx1 | `1b` | 91.39 (±0.08) | 89.07 (±0.23) | 81.34 (±0.21) | 68.70 (±0.92) | 3.57 (±0.02) | 2.67 | 1.33 / 1.33 | 82.1% | — | 0.00 | 0.33% |
| RxRx1 | `1c` | 92.85 (±0.15) | 90.40 (±0.12) | 83.75 (±0.38) | 71.66 (±1.02) | 4.01 (±0.10) | 3.09 | 0.33 / 0.84 | 43.6% | — | 0.00 | 3.78% |
| RxRx1 | `1d` | 92.85 (±0.14) | 90.32 (±0.13) | 83.86 (±0.33) | 72.27 (±0.91) | 3.99 (±0.05) | 7.48 | 0.00 / 0.00 | 0.0% | — | 0.00 | 0.07% |
| RxRx1 | `1e` | 92.49 (±0.16) | 90.10 (±0.17) | 82.81 (±0.34) | 70.14 (±0.26) | 3.73 (±0.14) | 9.51 | 0.00 / 0.00 | 0.0% | — | 0.00 | 0.07% |
| RxRx3 | `1b` | 93.56 (±0.13) | 90.42 (±0.13) | 74.03 (±0.48) | 61.42 (±0.27) | 3.55 (±0.14) | 2.82 | 1.00 / 1.01 | 69.7% | — | 0.00 | 0.03% |
| RxRx3 | `1c` | 93.65 (±0.27) | 90.42 (±0.18) | 74.89 (±0.17) | 61.36 (±0.08) | 3.48 (±0.05) | 4.69 | 0.00 / 0.24 | 19.7% | — | 0.00 | 0.01% |
| RxRx3 | `1d` | 93.63 (±0.23) | 90.35 (±0.20) | 74.80 (±0.16) | 61.60 (±0.15) | 3.46 (±0.07) | 7.82 | 0.00 / 0.00 | 0.0% | — | 0.00 | 0.01% |
| RxRx3 | `1e` | 93.80 (±0.06) | 90.59 (±0.26) | 74.97 (±0.21) | 62.08 (±0.40) | 3.49 (±0.06) | 4.77 | 0.00 / 0.00 | 0.0% | — | 0.00 | 0.01% |

### Table B4 — Fairer Arm 2 Fine-Tune & British Library Query Split (Revised 2026-11-24 (round 3), regenerated by `r3_tables.py`)

### Step 2: Fairer Rebuild (`arm2_ft`, from `r2/b4_midrange/b4_step23_summary.json`) vs 3-Seed `1c` and `1e`

| Tier | Arm | Old `W@15 / 100 / 400` | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `W@10000` | Nov `B15` | T0 Unmoved | T0 `disp_p95` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | Surgery `1c` (3-seed) | 98.88 / 94.68 / 87.80 | 98.56 | 94.03 | 85.97 | 74.38 | 36.19 | 12.92 | 100.0% | 0.44 |
| Tier 1 | Surgery `1e` (3-seed) | 98.87 / 94.67 / 87.80 | 98.58 | 94.02 | 86.01 | 76.87 | 49.05 | 12.50 | 100.0% | 0.46 |
| Tier 1 | Arm 2-FT (`net-t0` + 4k steps) | 98.78 / 95.28 / 88.19 | 98.67 | 95.45 | 88.54 | 68.02 | 50.02 | 12.93 | 0.0% | 5.90 |
| BL 250K | Surgery `1c` (3-seed) | 98.71 / 95.01 / 87.83 | 99.08 | 92.25 | 82.06 | 68.67 | 37.69 | 13.93 | 100.0% | 0.67 |
| BL 250K | Surgery `1e` (3-seed) | 98.71 / 95.01 / 87.83 | 99.07 | 92.42 | 82.50 | 70.24 | 41.86 | 13.99 | 100.0% | 0.02 |
| BL 250K | Arm 2-FT (`H2 N6` + 4k steps) | 98.68 / 94.99 / 87.86 | 98.63 | 94.90 | 85.33 | 67.51 | 45.14 | 10.19 | 0.0% | 18.72 |

### Step 3: British Library Query Split (seed 0 only, from `r2/b4_midrange/b4_step23_summary.json`)

| Query Bucket | `n` (share) | `arm0` (`15/100/400`) | `1b` (`15/100/400`) | `1c` (`15/100/400`) | `1d` (`15/100/400`) | `1e` (`15/100/400`) | `arm2_ft` (`15/100/400`) | `1c − arm2_ft` (`15/100/400`) | `1e − arm2_ft` (`15/100/400`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All BL | 1536 (100.0%) | 94.36 / 91.17 / 82.02 | 99.02 / 92.64 / 81.11 | 99.06 / 93.01 / 82.99 | 99.08 / 92.90 / 83.24 | 99.06 / 93.14 / 83.24 | 98.63 / 94.90 / 85.33 | +0.43 / -1.89 / -2.34 | +0.43 / -1.76 / -2.09 |
| All-BL (`0` MONET in top-100) | 555 (36.1%) | 92.44 / 89.26 / 82.12 | 99.47 / 96.51 / 90.08 | 99.54 / 96.50 / 91.10 | 99.57 / 96.63 / 90.86 | 99.52 / 96.97 / 90.88 | 99.08 / 98.01 / 91.50 | +0.46 / -1.51 / -0.40 | +0.44 / -1.04 / -0.62 |
| Mixed (`>=1` MONET in top-100) | 981 (63.9%) | 95.44 / 92.24 / 81.96 | 98.76 / 90.45 / 76.04 | 98.79 / 91.04 / 78.41 | 98.80 / 90.80 / 78.93 | 98.80 / 90.98 / 78.92 | 98.38 / 93.14 / 81.84 | +0.41 / -2.10 / -3.43 | +0.42 / -2.16 / -2.92 |
| Lightly mixed (`1–20` MONET) | 542 (35.3%) | 93.51 / 90.57 / 79.07 | 98.81 / 92.63 / 79.04 | 98.75 / 92.89 / 80.80 | 98.77 / 92.60 / 81.12 | 98.73 / 93.13 / 81.63 | 98.25 / 93.04 / 79.84 | +0.50 / -0.15 / +0.96 | +0.48 / +0.09 / +1.79 |
| Heavily mixed (`>20` MONET) | 439 (28.6%) | 97.83 / 94.31 / 85.53 | 98.71 / 87.77 / 72.33 | 98.85 / 88.75 / 75.45 | 98.85 / 88.56 / 76.22 | 98.88 / 88.33 / 75.57 | 98.53 / 93.26 / 84.30 | +0.32 / -4.51 / -8.85 | +0.35 / -4.93 / -8.73 |

Regenerate Tables B3 & B4:
```bash
/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python /home/enjalot/code/latent-basemap/experiments/local_surgery_20261123/r3_tables.py --section r2_b3
/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python /home/enjalot/code/latent-basemap/experiments/local_surgery_20261123/r3_tables.py --section r2_b4
```

### Table B5 — Pre-Registered Two-Pass Rule (`> 100 rows / new fine centroid`, 3 Seeds Each, `r2-b5-learning.md`)

All fresh-dataset predictions were written to `prediction.json` strictly before pass 2 ran.

| Dataset | Source | Pass-1 `rpc` | Rule predicts | `1-pass` `W@15 / W@100` | `2-pass` `W@15 / W@100` | Chosen gap vs better (`15` / `100`) | `<= 0.5 pt` line |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `prelinger` (`23,125`) | **Fresh (B5)** | `70.59` | `1-pass` | `98.18 / 86.84` | `98.40 / 85.74` | `−0.22 / 0.00` | **PASS** |
| `bl_plates_disjoint` (`50,000`) | **Fresh (B5)** | `71.79` | `1-pass` | `99.21 / 92.90` | `99.30 / 92.97` | `−0.09 / −0.07` | **PASS** |
| `bl_covers_disjoint` (`47,312`) | **Fresh (B5)** | `77.46` | `1-pass` | `99.61 / 97.46` | `99.64 / 97.06` | `−0.04 / 0.00` | **PASS** |
| `bl250k` (`250,000`) | Round 1 (3 seeds) | `72.49` | `1-pass` | `99.07 / 91.70` | `99.13 / 91.66` | `−0.06 / 0.00` | Pass (R1 ref) |
| Tier 1 withheld | Round 1 (3 seeds) | `75.63` | `1-pass` | `98.52 / 94.12` | `98.37 / 94.02` (R1) | `0.00 / 0.00` | Pass (R1 ref) |
| `rxrx3-core` (`222,601`) | Round 1 (3 seeds) | `116.21` | `2-pass` | `93.56 / 90.42` | `96.44 / 87.60` | `0.00 / −2.82` | **MISS at `100` (`−2.82`)** |
| `rxrx1` (`125,510`) | Round 1 (3 seeds) | `205.26` | `2-pass` | `91.39 / 89.07` | `98.40 / 92.46` | `0.00 / 0.00` (`+7.01/+3.39`) | Pass (R1 ref) |

### Table B6 — Real Selective Hunt Worlds (`r2-b6-learning.md`)

| World | Rooms (`orig+new`) | Untouched tiles SHA-256 identical | Rebuilt tile files / bytes | Rebuilt world files / bytes (excl. blob) | Build time (KTX2 tiles) | Naming cost | Playwright errors (desktop & phone) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `surgery-r2-bl-e3dbal-flat` | `1,805 + 22` | **`1,815 / 1,815` (`100.0%`)** | `26 / 1,841` (`1.41%`) · `4.32 / 251.43 MB` (`1.72%`) | `148 / 10,988` (`1.35%`) · `36.72 / 940.97 MB` (`3.90%`) | `342.9 s` (`30.6 s`) | `$0.0081` (Haiku) | `0` / `0` |
| `surgery-r2-rxrx3-e3dbal-flat` | `1,805 + 22` | **`1,815 / 1,815` (`100.0%`)** | `26 / 1,841` (`1.41%`) · `4.81 / 251.92 MB` (`1.91%`) | `148 / 10,988` (`1.35%`) · `38.78 / 943.03 MB` (`4.11%`) | `144.8 s` (`47.5 s`) | `$0.00` (local) | `0` / `0` |

---

## What This Does Not Show

1. **No 104M-scale surgery or multi-batch production tile churn.** Every experiment ran on the 19.33M MONET base map (`2^18` fine, `2^15` coarse). Adding 50M images to the 103.6M (`2^20`) map — including memory scaling, centroid-table growth, and 100M-scale KTX2 mid-page splits — has not been tested.
2. **No fresh dataset exercised the `> 100 rows/centroid` branch of B5.** All three fresh on-disk datasets (`prelinger`, `bl_covers_disjoint`, `bl_plates_disjoint`) landed in `70.6–77.5` rows/centroid, so out-of-sample evidence covers only the `<= 100 → 1-pass` branch; the `> 100` trigger remains tested only on Round 1's RxRx1 (`+7.01/+3.39`) and RxRx3 (`+2.88/−2.82`).
3. **No visual guarantee that far-novel clusters appear outside the outer silhouette from every camera angle.** On `RxRx3`, `1e` clears `3` radii of all MONET rooms by moving into a 3D pocket along the Z axis, so from the default front camera the cluster still projects across MONET's silhouette rather than forming a visually detached outer island.
4. **No elimination of the mixed-query mid-range gap without blending.** B4 step 3 proves that `100%` of British Library's mid-range miss against Arm 2 lives in the `28.6%` of queries whose true 100 neighbors heavily mix BL and MONET. Keeping existing MONET rooms untouched cannot close that gap; closing it would require modifying existing MONET rooms (which violates the stability contract).
5. **No human perceptual evaluation of the two B6 hunt worlds.** Automated Playwright checks verified zero JS errors, byte-identical untouched tiles, and legible BL/RxRx3 imagery at desktop and phone widths, but whether the spatial neighborhood and transitions feel natural in live flight is for the owner to judge.
6. **No SigLIP 2 rerun of `1e` or `home` spacing.** Round 2 evaluated `1d`/`1e`, B1, B2, and B5 on DINOv2 ViT-g; Round 1's SigLIP 2 pilot was not re-run with `1e`.
7. **No incremental/sharded format for monolithic viewer sidecars.** `shapes.bin`, `wrap2.bin`, `top-atlas.webp`, `faces.webp`, `far.ktx2`, `colour.png`, and `top.json` still rewrite in full on every update (`~36–39 MB` on 19M), even though `98.1–98.3%` of KTX2 tile bytes stay untouched.

---

## Recommended Recipe — Withdrawn, Revised 2026-11-24 (round 3)

> **Revised 2026-11-24 (round 3):** The combined Round 2 recipe diff (`1e` + `home` + `settled` consolidation + `pass2` fallback) is **withdrawn** because `1e` did not beat `1c` in the raw 3-seed files, the second-pass trigger was not exercised on fresh data, and the pieces were never run together as a whole (B1 ran with the old spring and only tested hindsight `final`, not a causal `settled` trigger).
>
> - **Adopted from Round 2:** `spacing_anchor = "home"` (spring always pulls toward Round-0 positions; B2).
> - **Deferred to Round 3 (`guides/plan-local-surgery-round3-20261124.md`):** placement rule (`1b`/`1c`/`1e` on 5 paired seeds in C1; rim option `1r` in C2), centroid under-supply handling (C3), and the full combined recipe with causal `settled` consolidation across schedules and holdouts (C4 & C6).

---

## Resource & Limit Accounting (Round 2)

| Limit | Ceiling | Round 2 Actual | Status |
| --- | --- | --- | --- |
| Disk (new under `r2/` + `surgery-r2-*`) | `60 GiB` (keep `>= 150 GiB` free on `/data2`) | **`10.0 GiB`** (`3.9 GiB` `r2/` + `6.1 GiB` B3/B6 worlds & blobs); **`896 GiB` free** on `/data2`; `0` on `/` or `/tmp` | Within limit |
| GPU stage-hours | `8.0 h` (26 GiB cap, lease) | **`~1.8 h`** across B1–B5 (B6 CPU-only); `0` OOMs; `0` `<1 GB` alerts | Within limit |
| CPU core-hours | `100 core-h` | **`~48 core-h`** (all long jobs via `systemd-run --user --scope -p MemoryMax=...`) | Within limit |
| Money (B6 naming only) | `$3.00` | **`$0.0081`** (22 BL rooms via Haiku; `$0.00` RxRx3 local metadata) | Within limit |
| Wall clock | `14.0 h` | **`~6.0 h`** (`12:29 → 18:30 UTC`) | Within limit |
| Kernel safety (`dmesg`) | `0` `nvidia_uvm` / `soft lockup` / `general protection` | **`0`** | Clean |
| Isolation | Never touch `latent-hunt-lab`, served worlds, `basemap-recipes`, article prose | Verified untouched; `build-data.py` refreshed after every step; local commits only (no push) | Clean |

Stopped here at the `r2-report.md` gate.
