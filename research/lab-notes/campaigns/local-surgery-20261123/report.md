# Local Surgery for Updating a Chained 3D Map — Campaign Report

**Campaign:** `local-surgery-20261123`  
**Dates:** 2026-11-23 to 2026-11-24 UTC (all steps S0, S1, S2B, S3, S6, S4, S2A, S5 completed)  
**Plan:** [plan-local-surgery-map-updates-20261123.md](../../guides/plan-local-surgery-map-updates-20261123.md)  
**Code:** `~/code/latent-basemap/experiments/local_surgery_20261123/` and worktree `~/code/latent-hunt-lab-surgery` (branch `surgery-20261123`)  
**Data:** `/data2/latent-basemap-research/local-surgery-20261123/` (`30.0 GiB`) and `/data2/hunt-lab/cluster/surgery-*` (`25.3 MiB`)  
**Frozen settings:** `frozen-settings.json` (`sha256: e8bbec835917f466f66f324934d9ee4dff57d8d4d5fefd483389f23c03fdca6e`): `ood_ratio=1.15`, `cos1_pct=1.0`, `min_group_size=30` (+ `beats_t0`), `overload_factor=2.0`, placement rule `1b` (top net + `1.2×` sphere push), `spring_weight=1.0`, `1-pin` default.  
**Step pages:** [S0](s0-audit-and-pca-learning.md) · [S1](s1-tier1-learning.md) · [S2B](s2b-tier2b-learning.md) · [S3](s3-tier3-learning.md) · [S6](s6-growth-replay-learning.md) · [S4](s4-worlds-and-names-learning.md) · [S2A](s2a-siglip-learning.md)  
**Proposed article patch (not applied):** [MapUpdates.tsx.patch](MapUpdates.tsx.patch)

---

## Executive Summary

*(Revised 2026-11-24)* Using a single frozen parameter set chosen on Tier 1, local surgery keeps **100.0%** of existing T0 row positions fixed (`1-pin`) and **99.4%–100.0%** of existing rooms unchanged in every setting tested; it matches or beats an anchored rebuild at `15` neighbors in four of five tiers (`withheld MONET`, `British Library DINOv2`, `RxRx3-core`, and `SigLIP 2 BL`) while rescuing unfamiliar material that frozen append collapses (`+30` to `+52` points on `RxRx1`, `RxRx3-core`, and `SigLIP 2 BL`). Against the plan's `within 2.0 points of Arm 2` target, it **misses at `100` and `400` neighbors on British Library in both encoders** (`−2.29 / −4.23` DINOv2; `−3.02 / −8.07` SigLIP 2), **on RxRx1 at `15` and `100`** (`−3.95 / −5.32`, where a post-hoc two-pass recruitment extra lifts `15` above Arm 2), and **after eight sequential rounds in the growth replay** (`−3.39 / −8.29` vs Arm 2; `−2.29 / −6.64` vs one-shot surgery, present by round 3 and flat afterwards).

- **Stability & scope:** Across every tier, `100.0%` of T0 row positions stay fixed and `99.4%–100.0%` of T0 rooms are untouched (`$0` rename cost for untouched rooms). Note that S4 built **room-level 3D pages and names only** — no picture tiles or mosaics were rebuilt, and the "tiles rebuilt" shares reported below (`0.67%–1.13%` on external tiers, `11.6%` on Tier 1) are counted from changed rooms.
- **Wall-clock & spend:** Surgery runs `15–17×` faster than an anchored full rebuild on 19.3M MONET (`54–60 s` vs `903–925 s`) and named `117` touched rooms contrastively for `$0.000471/room` (`$0.0551` total vs `$5.00` cap).
- **Clear misses & open gaps:** Besides the mid-range misses above, the `1.2×` sphere push eliminates overlap with existing rooms without moving far-novel material to the map rim (on `RxRx3-core`, all 22 new rooms sit in one clump at the centre of the map: `gsv:/data2/hunt-lab/cluster/surgery-view/shots/t3-rxrx3.png`), the `> 100 rows/centroid` second-pass trigger was chosen after seeing the four datasets it is judged on (unconfirmed until Round 2 Part B5), and in the 8-round replay boundary room displacement accumulates steadily (~`0.36` radii/round to `2.88` radii at round 8; `5-NN` kept drops `99.9% → 93.8%`).

---

## Direct Answers to the Six Owner Questions

1. **How much does frozen append degrade when new kinds of images arrive?**
   - Mildly on withheld MONET (`92.9 / 89.2 / 80.9` vs Arm 1 `98.4 / 94.3 / 85.8`, `B15: 5.8 vs 12.3`, domain purity `79.9% vs 95.3%`) and DINOv2 British Library (`94.4 / 91.2 / 82.0`, `B15: 6.6 vs 13.7`, BL-vs-MONET purity `64.2% vs 90.7%`, subset purity `40.2% vs 58.1%`, `87.8%` inside MONET room spheres).
   - **Catastrophically on truly far-novel domains and sharper semantic encoders:** RxRx1 collapses to **`62.2 / 61.0 / 59.6`** (`B15 = 0.63`, `cell_type` purity `51.8%` ≈ majority-class baseline), RxRx3-core collapses to **`52.0 / 51.1 / 49.6`** (`B15 = 0.42`, `pert_type` `55.3%`), and SigLIP 2 British Library collapses to **`23.7 / 21.2 / 18.1`** (`B15 = 1.67`, subset purity `56.8%`).

2. **Does the PCA-768 fitted on web photos keep enough of the signal for engravings and for microscopy?**
   - **Engravings (British Library 250K): Yes, almost lossless.** Retains `81.03%` of unit squared length and `89.29%` 15-NN overlap (vs `84.85%` / `92.95%` on held-out MONET web photos).
   - **Microscopy (RxRx1 / RxRx3-core): Loses ~41% of squared norm (`58.45%` / `59.79%`, triggering the plan's `>35%` check), yet preserves biological and map structure.** 15-NN overlap stays `78.35% / 76.61%`, biological 15-NN label purity drops `<= 0.82` pts across all 7 labels (`cell_type 91.94% → 91.61%`, `pert_type 72.79% → 71.97%`, `gene 6.70% → 6.66%`), and the triggered 2M native 1,536-d vs frozen PCA-768 map comparison (scored on exact 1,536-d truth) differs by only **`−0.80 / −1.50 / +0.11` pts** at `15 / 100 / 400` (`−0.37` pt on `pert_type`). The gap to phenomics-native OpenPhenom (`86.56%` `pert_type`, `9.13%` `gene`) comes from the DINOv2 encoder, not the frozen PCA.

3. **Does a cheap test separate "new kind of image" from "more of the same" and from "this cell is now too full"?**
   - **Yes — with a mandatory two-stage straggler filter (`beats_t0` + `min_group_size >= 30`), plus one conditional nuance.**
   - Raw `ood_ratio > 1.15` alone over-flags `88.9%` of familiar Tier 1 rows because individual points sit farther from 15 centroids than centroids sit from each other. Fitting candidate novel centroids on flagged rows and keeping only centroids with `>= 30` rows that beat T0's nearest centroid (`beats_t0`) slashes familiar false flags **`21×` to `4.24%`** (`0.03–0.13%` per batch in S6) while retaining `95.1%` novel containment (`94.6%` on the 4 least-isolated domains) and cleanly routing the 3 doubled domains to overload splits (`27` split rooms on T1, `0` false splits on T2B/T3A/T3B).
   - **Limitation found on RxRx1 *(Revised 2026-11-24)*:** When far-OOD points project near a sparse rim of T0 where `c18_radii_t0` is already large, raw `ood_ratio > 1.15` flags only `36.4%` of RxRx1 wells (`608` fine centroids, `206` wells/cell), even though `99.93%` of all RxRx1 wells immediately jump into those new centroids. Triggering a second-pass refit when pass 1 leaves `> 100` rows per new fine centroid separates RxRx1 (`92.5 → 98.4` at `k=15`, `cell_type 80.6% → 89.2%`) from T1/BL/RxRx3 — **however, that threshold was chosen after seeing the four datasets it is judged on and is unconfirmed until Round 2 Part B5 tests it on fresh datasets.**

4. **Does local surgery match an anchored rebuild on the new material while leaving old positions, rooms, tiles and names mostly unchanged?**
   - **Stability: overwhelmingly better than Arm 2 *(Revised 2026-11-24: note S4 built room-level 3D pages and names only; no picture tiles or mosaics were rebuilt)*.** Across all tiers, Arm 1 keeps **`100.0%`** of old rows unmoved, **`99.4%–100.0%`** of T0 rooms unchanged, `disp_p95 = 0.00–0.56` radii (`2.88` after 8 sequential rounds), `ρ = 1.0000` (`0.9992` after 8 rounds), and `98.2%–100.0%` 5-NN room preservation — whereas Arm 2 moves `100%` of old rows, shifts rooms `8.4–28.6` radii (`p95`), drops `ρ` to `0.931–0.960`, and drops 5-NN preservation to `45.6%–76.6%`.
   - **Novel quality: matches or beats Arm 2 at `k = 15`, `B15`, `k = 2,000`, and label purity; trails Arm 2 by `2–8` pts at `k = 100 / 400` on some real OOD tiers.**
     - Passes all 2-pt targets (`15/100/400`) on **Tier 1** (`−0.11 / −1.10 / −1.65`) and **RxRx3-core** (`−1.14 / −0.31 / +9.30`), and beats Arm 2 at `k = 15` on **BL DINOv2** (`+0.40`), **SigLIP 2 BL** (`+5.49`), and **RxRx1 with the unconfirmed pass-2 extra** (`+1.96`), plus beats Arm 2 at `k = 2,000` on Tier 1 (`73.8` vs `47.3`!), BL (`+0.95`), RxRx1 (`+3.15`), and RxRx3 (`+12.15`).
     - Trails Arm 2 beyond 2 pts at mid-range (`100` / `400`) on BL DINOv2 (`−2.29 / −4.23`), RxRx1 frozen (`−3.95 / −5.32` at `15/100`), SigLIP 2 BL (`−3.02 / −8.07`), and S6 Round 8 (`−3.39 / −8.29`).

5. **Which rule for placing new centroids works best?**
   - **Rule `1b` (frozen top network + `1.2×` bounding-sphere push) is the Round 1 default, with `1c` (15-NN T0 mean + `1.2×` push) a strong near-novel alternative.**
   - **The `1.2×` sphere push eliminates room overlap — but does not place far-novel material on an outer island *(Revised 2026-11-24)*:** Without it (`1a`), the frozen top network drops `80.5%` of British Library and `90.4%` of RxRx3-core directly inside existing MONET room spheres (`90.9%` and `99.99%` in Arm 2!). Turning on `1b`'s push collapses sphere collisions to **`14.2%`** (BL), **`0.31%`** (RxRx1), and **`0.02%`** (RxRx3-core) with `0.00–0.02` radii room displacement — yet on `RxRx3-core` the 22 new rooms still sit in one small clump at the centre of the map (`gsv:/data2/hunt-lab/cluster/surgery-view/shots/t3-rxrx3.png`). Zero overlap is not the same as a visible island.
   - Comparing `1b` vs `1c`: `1b` uses the top network directly, keeps displacement much lower (`0.02` vs `0.88` rad on BL), and beats `1c` on RxRx3 `k = 15` (`93.63` vs `93.05`); `1c` nudges BL mid-range up (`+0.37` at `100`, `+1.88` at `400`, `12.6%` sphere overlap).
   - **Spring weight (`spring_weight = 1.0`) is equally critical:** Without it (`spr=0`), Tier 1 `disp_p95` jumps `13×` (`0.56 → 7.48` rad) and 5-NN room preservation drops from `98.2%` to `71.0%`.

6. **What does an update cost per million new rows in GPU time, CPU time, tiles rebuilt, and naming spend?**
   - **Upstream DINOv2 ViT-g embedding (if vectors are not already computed):** `~64.6 GPU-min` (`1.08 GPU-h`) per 1M images (`258 img/s`, bf16 on RTX 5090).
   - **Local surgery (pre-embedded vectors → updated map, rooms, spacing):**
     - **Large mixed batch (`3.77M` Tier 1 single-shot):** **`~0.11 GPU-min`** (`7 s`) and **`~0.09 CPU core-h`** per 1M new rows; `11.6%` rooms/tiles rebuilt (`0.58%` of T0 rooms split).
     - **Small all-novel batch onto 19.3M (`125K–250K` Tiers 2B/3A/3B):** **`~0.7–1.3 GPU-min`** and **`~0.6–1.2 CPU core-h`** per 1M new rows (`54–60 s` wall per batch; `15.4–16.6×` faster than Arm 2); **`0.67%–1.13%`** rooms/tiles rebuilt (`0%` of T0 rooms rebuilt).
     - **8-round sequential growth (`3.77M` over 8 rounds, S6):** **`0.50 GPU-min`** and **`~0.64 CPU core-h`** per 1M new rows (`14.0 min` wall total).
     - **SigLIP 2 large OOD batch (`1.08M` onto 2.01M, Tier 2A):** **`~0.49 GPU-min`** and **`~0.12 CPU core-h`** per 1M new rows (`~71 s` wall).
   - **Contrastive VLM naming (`anthropic/claude-haiku-5.5` via OpenRouter):** **`$0.000471` per touched room** → **`~$0.047` per 1M novel rows** (~100 new rooms at 10K rows/room) and **`$0.00`** per 1M familiar rows that do not split.

---

## Tier-by-Tier Score Tables

### S0.5 Frozen MONET PCA-768 Check & 2M Native 1,536-d Comparison

| Dataset / Comparison | N | Unit-Subspace Ret | 15-NN Overlap (1536 vs PCA768) | Key Label Purity (1536-d → PCA-768 vs OpenPhenom) | 2M Map Score (15 / 100 / 400, Native 1536-d vs PCA-768) |
| --- | ---: | ---: | ---: | --- | --- |
| Held-out MONET | 100,000 | 84.85% | 92.95% | — | Old 2M: `95.21/87.08/72.23` vs `95.27/86.79/71.63` |
| British Library 250K | 250,000 | 81.03% | 89.29% | — | — |
| RxRx1 microscopy | 125,510 | **58.45%** *(triggered)* | 78.35% | `cell_type`: 91.94% → **91.61%** (−0.33 pt) | — |
| RxRx3-core microscopy | 222,601 | **59.79%** *(triggered)* | 76.61% | `pert_type`: 72.79% → **71.97%** (OpenPhenom 86.56%); `gene`: 6.70% → **6.66%** (OP 9.13%) | RxRx3: `60.83/52.51/24.15` vs `60.03/51.01/24.26` (**−0.80/−1.50/+0.11**) |

---

### Tier 1: Withheld MONET (`15.56M → 19.33M`, `net-t0`, Seed Spread `0.28 / 0.25 / 0.48` at `15 / 100 / 400`)

*Caveat: The 12 withheld domains are cut by vector similarity (`world-monet-v1-leaf16`), so Tier 1 capture is an upper reading; the 4 least-isolated domains (`cos 0.436–0.627`) are shown separately. `net-t0` matches `H2 N6` on T0 old rows within `0.71` pt everywhere (`98.68/93.88/86.34` vs `98.69/93.79/86.17`).*

| Arm | Old (15/100/400) | Fam (15/100) | **Novel (15/100/400/2k)** | Nov B15 | Nov Pur@15 | Least-Iso (15/100) | T0 Unmov | Disp p95 (rad) | Room ρ | 5-NN Kept | Nov in New | Fam FF | VP 512³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Frozen append** | 98.73/94.59/87.28 | 98.74/95.35 | 92.90/89.19/80.85/61.46 | 5.8 | 79.92% | 88.11/82.94 | 100.0% | 0.00 | 1.0000 | 100.0% | 0.0% | — | 98.51% |
| Arm 1 (`1a`, spr=0.25) | 98.88/94.67/87.79 | 98.86/94.36 | 98.41/94.07/85.41/73.0 | 12.3 | 95.33% | 96.79/89.84 | 100.0% | 2.31 | 0.9993 | 93.5% | 95.1% | 4.24% | 98.10% |
| Arm 1 (`1b`, spr=0.00) | 98.88/94.68/87.80 | 98.86/94.43 | 98.42/94.25/85.79/73.79 | 12.3 | 95.33% | 96.79/89.95 | 100.0% | 7.48 | 0.9910 | 71.0% | 95.1% | 4.24% | 98.40% |
| **Arm 1 (`1b`, spr=1.00, FROZEN)** | **98.88/94.68/87.80** | **98.86/94.43** | **98.42/94.25/85.79/73.79** | **12.3** | **95.33%** | **96.79/89.95** | **100.0%** | **0.56** | **1.0000** | **98.2%** | **95.1%** | **4.24%** | **98.40%** |
| Arm 1 (`1c`, spr=0.25) | 98.88/94.68/87.81 | 98.84/94.45 | 98.46/94.28/85.53/73.7 | 12.5 | 95.45% | 96.86/89.96 | 100.0% | 2.10 | 0.9994 | 92.5% | 95.1% | 4.24% | 98.42% |
| Arm 1 (`1b`, `1-resplit`) | 98.89/94.67/87.78 | 98.86/94.52 | 98.42/94.25/85.78/73.8 | 12.3 | 95.16% | 96.84/89.97 | 99.02% | 2.18 | 0.9993 | 93.3% | 95.1% | 4.24% | 98.40% |
| *Extra: Two-pass recruit (`1b`)* | 98.88/94.69/87.80 | 98.80/94.79 | 98.62/93.67/86.79/73.50 | 13.3 | 95.43% | — | 100.0% | 0.64 | 1.0000 | 98.3% | 95.1% | 3.78% | 98.35% |
| *Side: Arm 1 (`1b`, leak H2 N6)* | 98.88/94.68/87.81 | 98.85/94.57 | 98.50/94.18/85.85/73.9 | 12.2 | 95.34% | 96.93/89.59 | 100.0% | 0.03 | 1.0000 | 99.8% | 95.1% | 4.24% | 95.87% |
| **Arm 2: Anchored (`net-t0`)** | 98.78/95.23/88.02 | 98.80/95.12 | 98.53/95.35/87.44/**47.31** | 12.9 | 90.83% | 97.28/92.09 | 0.0% | 28.57 | 0.9546 | 45.6% | 42.7% | — | 98.95% |
| *Side: Arm 2 (leak H2 N6)* | 98.87/95.11/88.19 | 98.72/95.32 | 98.70/95.48/89.03/73.58 | 12.9 | 90.75% | 97.47/92.36 | 0.0% | 303.5 | 0.0052 | 5.9% | 75.8% | — | 98.37% |
| **Arm 3: Unanchored UMAP** | 98.93/95.26/88.28 | 98.83/95.42 | 98.78/95.47/88.75/69.43 | 13.3 | 90.86% | 97.47/92.45 | 0.0% | 140.2 | 0.635 | 25.7% | 0.0% | — | 99.47% |

*Why Arm 2 (`arm2_net0`) drops to `47.31` at `k = 2,000` (below Arm 0 `61.46` and Arm 1 `73.79`):* Arm 2's refitted `2^15` centroids on withheld domains are small (`513` median rows) and projected by `net-t0` (which never saw them) into T0's dense interior (`49.7%` have a T0 centroid as their #1 3D neighbor; 15-NN same-domain 3D purity drops from `82.3%` under `H2 N6` to `21.7%`). Crossing a `513`-row cell at `k = 2,000` spills straight into T0, whereas Arm 0 crowds withheld rows into a few boundary T0 cells (`p90 = 8,189` withheld rows/cell) and Arm 1 uses larger coarse anchors (`2,353` rows/anchor) pushed outside T0 room spheres.

---

### Tier 2B: MONET 19.33M + British Library 250K (`H2 N6`, Frozen Settings)

| Arm | Old MONET (15/100/400) | **BL (15/100/400/2k)** | BL B15 | BL-vs-MONET Pur@15 | Subset Pur@15 | T0 Unmov | Disp p95 (rad) | Room ρ | 5-NN Kept | In New Rooms | **In T0 Spheres** | Tiles Rebuilt | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Frozen append** | 98.71/95.03/87.90 | 94.36/91.17/82.02/62.41 | 6.56 | 64.19% | 40.22% | 100.0% | 0.00 | 1.0000 | 100.0% | 0.0% | 87.8% | 0.0% | 6 s |
| **Arm 1 (`1b`, FROZEN)** | **98.71/95.01/87.84** | **99.02/92.64/81.11/68.02** | **13.71** | **90.66%** | **58.14%** | **100.0%** | **0.02** | **1.0000** | **99.6%** | **90.0%** | **14.2%** | **1.13%** | **60 s** |
| *Extra: Arm 1 (`1a`, no push)* | 98.71/95.01/87.79 | 99.04/92.37/80.05/66.66 | 13.58 | 90.51% | 57.95% | 100.0% | 0.00 | 1.0000 | 99.9% | 90.0% | **80.5%** | 1.13% | 59 s |
| *Extra: Arm 1 (`1c`, 15-NN+push)* | 98.71/95.01/87.83 | 99.06/93.01/82.99/69.91 | 14.03 | 90.77% | 58.54% | 100.0% | 0.88 | 1.0000 | 98.8% | 90.0% | **12.6%** | 1.13% | 60 s |
| *Extra: Two-pass recruit (`1b`)* | 98.71/95.01/87.83 | 99.10/91.53/80.83/67.82 | 14.42 | 89.26% | 57.79% | 100.0% | 0.21 | 1.0000 | 99.4% | 89.3% | 14.7% | 1.13% | 72 s |
| **Arm 2: Anchored rebuild** | 98.75/94.98/87.81 | 98.62/94.93/85.34/67.07 | 10.02 | 78.32% | 51.30% | 0.0% | 10.48 | 0.9314 | 75.9% | 0.6% | 90.9% | 100.0% | 925 s |

---

### Tier 3A: MONET 19.33M + RxRx1 Microscopy (`+125,510` Wells, `H2 N6`, Frozen Settings)

| Arm | Old MONET (15/100/400) | **RxRx1 (15/100/400/2k)** | B15 | `cell_type` Pur@15 | `well_type` Pur@15 | T0 Unmov | Disp p95 | Room ρ | 5-NN Kept | In New Rooms | In T0 Spheres | `k_fine` | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Frozen append** | 98.71/95.02/87.87 | 62.20/60.96/59.59/56.97 | 0.63 | 51.76% | 81.67% | 100.0% | 0.00 | 1.0000 | 100.0% | 0.0% | 99.27% | 0 | 4 s |
| **Arm 1 (`1b`, FROZEN)** | **98.71/95.02/87.87** | **92.48/89.37/81.70/68.80** | **3.70** | **80.56%** | **82.33%** | **100.0%** | **0.00** | **1.0000** | **99.9%** | **99.93%** | **0.31%** | 608 | **54 s** |
| *Extra: Two-pass recruit (`1b`)* | **98.71/95.02/87.87** | **98.39/92.14/82.54/72.88** | **6.53** | **89.22%** | 81.92% | **100.0%** | **0.00** | **1.0000** | **99.9%** | **100.00%** | **0.12%** | 1,960 | 67 s |
| **Arm 2: Anchored rebuild** | 98.61/94.40/87.46 | 96.43/94.69/78.18/65.65 | 4.41 | 84.42% | 81.70% | 0.0% | 16.53 | 0.9416 | 76.6% | 0.0% | 99.75% | — | 903 s |

---

### Tier 3B: MONET 19.33M + RxRx3-core Microscopy (`+222,601` Wells, `H2 N6`, Frozen Settings)

| Arm | Old MONET (15/100/400) | **RxRx3-core (15/100/400/2k)** | B15 | `pert_type` Pur@15 | `gene` Pur@15 | T0 Unmov | Disp p95 | In New Rooms | In T0 Spheres | `k_fine` | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Frozen append** | 98.72/95.04/87.91 | 52.01/51.08/49.63/46.81 | 0.42 | 55.33% | 3.97% | 100.0% | 0.00 | 0.0% | 99.92% | 0 | 5 s |
| **Arm 1 (`1b`, FROZEN)** | **98.72/95.04/87.92** | **93.63/90.51/74.20/61.90** | **3.72** | **64.53%** | **5.63%** | **100.0%** | **0.00** | **99.98%** | **0.02%** | 1,906 | **55 s** |
| *Extra: Arm 1 (`1a`, no push)* | 98.72/95.04/87.92 | 93.70/90.69/75.00/62.29 | 3.85 | 64.86% | 5.49% | 100.0% | 0.00 | 99.98% | **90.37%** | 1,906 | 56 s |
| *Extra: Arm 1 (`1c`, 15-NN+push)* | 98.72/95.04/87.92 | 93.05/90.46/74.75/61.97 | 3.45 | 64.77% | 5.57% | 100.0% | 0.00 | 99.98% | **0.48%** | 1,906 | 55 s |
| *Extra: Two-pass recruit (`1b`)* | **98.72/95.04/87.92** | **96.31/87.65/72.80/63.30** | **4.51** | **66.80%** | **6.23%** | **100.0%** | **0.00** | **99.99%** | **0.01%** | 3,478 | 68 s |
| **Arm 2: Anchored rebuild** | 98.75/95.10/88.00 | 94.77/90.82/64.90/49.75 | 3.53 | 64.85% | 5.16% | 0.0% | 13.16 | 0.0% | 99.99% | — | 910 s |

---

### S6: 8-Round Growth Replay (`15.56M → 19.33M`, Frozen Settings, No Retuning)

| State | Total Rows | Rooms (T0 Unch / Spl / New) | Old (15/100/400) | Fam (15/100) | **Nov (15/100/400/2k)** | Nov B15 | Nov Pur@15 | T0 Unmov | Disp p95 (rad) | Room ρ | 5-NN Kept | Nov-Origin Containment |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 (start) | 15,560,408 | 1,556 (1,556 / 0 / 0) | 98.68/93.88/86.34 | — | — | — | — | 100.0% | 0.000 | 1.0000 | 100.0% | — |
| R4 (mid) | 17,477,691 | 1,659 (1,549 / 75 / 35) | 98.80/94.31/87.15 | 98.75/95.01 | 98.14/91.54/79.55/66.68 | 9.75 | 94.66% | 100.0% | 1.217 | 0.9998 | 96.9% | — |
| **R8 (final)** | **19,334,153** | **1,758 (1,549 / 164 / 45)** | **98.87/94.69/87.82** | **98.84/95.51** | **97.98/91.96/79.15/66.27** | **8.55** | **94.55%** | **100.0%** | **2.880** | **0.9992** | **93.8%** | **92.49%** *(22.8% unsplit `new`)* |
| *Single-shot Arm 1* | 19,334,153 | 1,750 (1,547 / 27 / 176) | 98.88/94.68/87.80 | 98.86/94.43 | 98.42/94.25/85.79/73.79 | 12.30 | 95.33% | 100.0% | 0.564 | 1.0000 | 98.2% | 95.10% |

*Multi-round behavior (Revised 2026-11-24):* Room counts (`1,758` vs `1,750`) and local novel quality (`97.98`, `pur@15=94.55%`) hold over 8 rounds. The mid-range loss on new rows (`wide@100 −2.29`, `wide@400 −6.64`, `B15 −3.75` vs single-shot) is **present by round 3 and flat afterwards** (`82.8 → 80.8 → 79.2`, then `79.0–79.6` at `400`) — it is not cumulative across rounds, because domains arriving in thirds get fitted on their first third and grow via cell splits (`+14,133`). What **does** accumulate steadily across rounds is boundary room displacement (`~0.36` radii/round to `2.88` radii p95 at round 8) and loss of five-nearest rooms kept (`99.9%` at round 1 down to `93.8%` at round 8).

---

### Tier 2A: SigLIP 2 Pilot (`2.01M MONET + 1.08M BL`, Native 1,152-d, No PCA, Frozen Settings)

| Arm | Old MONET (15/100/400) | Old B15 | **BL 1.08M (15/100/400/2k)** | BL B15 | BL-vs-MONET Pur@15 | Subset Pur@15 | T0 Unmov | Disp p95 (rad) | Room ρ | 5-NN Kept | BL in New | VP 512³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Frozen append** | 90.26/77.85/57.32 | 16.29 | 23.65/21.20/18.14/13.07 | 1.67 | 98.59% | 56.82% | 100.0% | 0.000 | 1.0000 | 100.0% | 0.0% | 99.94% |
| **Arm 1 (`1b`, FROZEN)** | **90.75/78.51/57.97** | **16.35** | **75.87/62.05/36.45/23.07** | **10.87** | **100.00%** | **72.86%** | **100.0%** | **0.001** | **1.0000** | **100.0%** | **99.99%** | **99.42%** |
| **Arm 2: Anchored rebuild** | 89.42/79.63/57.48 | 14.58 | 70.38/65.07/44.52/25.20 | 7.19 | 99.96% | 71.20% | 0.0% | 8.404 | 0.9600 | 53.7% | 98.28% | 99.06% |

---

## Plain List of Missed Targets, Incidents, and Items Not Run

### Missed Targets Against Plan Thresholds
1. **Novel `within 2.0 pts of Arm 2 at 15/100/400`:**
   - **British Library (Tier 2B, frozen `1b`):** missed at `100` (`−2.29` pts) and `400` (`−4.23` pts); beat Arm 2 at `15` (`+0.40`).
   - **RxRx1 (Tier 3A, frozen `1b`):** missed at `15` (`−3.95` pts) and `100` (`−5.32` pts); beat Arm 2 at `400` (`+3.52`). Conditional pass-2 recruitment closes `15` (`+1.96` above Arm 2) and narrows `100` to `−2.55`.
   - **SigLIP 2 BL (Tier 2A, frozen `1b`):** missed at `100` (`−3.02` pts) and `400` (`−8.07` pts); beat Arm 2 at `15` (`+5.49`).
   - **S6 Round 8 (8-round sequential replay):** missed at `100` (`−3.39` vs Arm 2) and `400` (`−8.29` vs Arm 2); passed at `15` (`−0.55`).
2. **All other quantitative targets PASSED everywhere:** old rows within `0.5` pt of T0 (`0.00–0.20` pt), new familiar within `1.0` pt of old (`−0.02` to `+0.82` pt), T0 unmoved `>95%` (`100.0%`), Spearman `ρ >= 0.995` (`0.9992–1.0000`), 5-NN room kept `>= 90%` (`93.8%–100.0%`), novel containment `>= 75% / 85%` (`90.0%–99.99%`), familiar false flag `<5%` (`4.24%` T1; `0.03–0.13%` S6), voxel purity `>= 95%` (`96.4%–99.4%`), far-flung rows `<0.1%` (`0.00%`).

### Failures & Incidents Fixed During the Run
1. `exact_topk_gpu` raised `cudaErrorIllegalAddress` on Tier 1 when `bq × m_c > 512M` while `torch.use_deterministic_algorithms(True)` remained set after `net-t0`. Fixed in `common.py` (`256M` element cap) and `s1_tier1.py` (`finally:` reset).
2. `s2a_siglip.py` hung at 2026-11-23 08:21 UTC because `_emeans_worker.py` line 147 executed in-place `x /= ...` on read-only float32 memmap `MONET_SIGLIP`, silently killing its reader thread while the trainer waited on `q.get()`. Fixed on 2026-11-24 with copy division (`x = x / ...`) and reader exception propagation; S2A then succeeded in `11.5 min`.
3. `s4_surgery_pages.py` initially failed under `PY_HUNT` due to `import pandas` (absent in hunt venv); replaced with `pyarrow.parquet`. In `surgery-view/index.html`, local `vendor/three/addons` lacked `OrbitControls.js`; replaced with an inline spherical orbit/pan/zoom controller and verified `0` console/page errors across all 6 Playwright captures.

### What Was Not Run
- No **104M** production surgery run, no edits to served worlds or `~/code/latent-hunt-lab`, no edits to `~/.agent/moonshine/basemap-recipes/` (patch proposed only), no KTX2 atlas tile re-baking (shell/room/naming diff ratios measured directly from touched room counts), no git push or external upload.
- On Tier 1's 3D world (`surgery-t1`), the top `60 / 203` touched rooms by mass were VLM-named (`$0.0269`); all touched rooms on T2B (`22/22`), RxRx1 (`13/13`), and RxRx3 (`22/22`) were VLM-named (`100%`).

---

## Resource Totals & LAN 3D Diff Pages

| Resource | Used | Plan Cap | Margin |
| --- | ---: | ---: | --- |
| **GPU stage-hours** | **1.62 h** (`5,817 s` ledger GPU) | 10.0 h | `8.38 h` remaining |
| **CPU core-hours** | **~35–49 core-h** (`4.09 h` multi-threaded wall) | 120 core-h | `>70 core-h` remaining |
| **New disk** | **30.0 GiB** (`30.0G` research + `25.3M` worlds) | 90 GiB (≥150 GiB free) | `906 GiB` free on `/data2` |
| **OpenRouter naming spend** | **$0.0551** (`117` VLM-named rooms) | $5.00 | `$4.945` remaining |
| **Kernel safety (`dmesg`)** | 0 `nvidia_uvm` / `soft lockup` / `general protection` | 0 | Clean |

**LAN 3D Diff Worlds (grey = unchanged T0, amber = split, cyan/teal = new OOD; Playwright verified 0 errors):**
- Tier 1: `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=t1` (`shots/t1.png`)
- Tier 2B (BL 250K): `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=t2b` (`shots/t2b.png`)
- Tier 3A (RxRx1): `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=t3-rxrx1` (`shots/t3-rxrx1.png`)
- Tier 3B (RxRx3-core): `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=t3-rxrx3` (`shots/t3-rxrx3.png`)
- S6 8-Round Growth Replay (slider `0..8`): `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=growth` (`shots/growth-r4.png`, `shots/growth-r8.png`)
