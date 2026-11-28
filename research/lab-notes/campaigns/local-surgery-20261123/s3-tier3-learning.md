# S3: Tier 3 — MONET 19.33M + Microscopy (RxRx1 & RxRx3-core), 1,536-d Comparison, and Two-Pass Recruitment

**Completed:** 2026-11-23 08:21 UTC.
**Settings:** Frozen Tier 1 settings (`frozen-settings.json`, `sha256: e8bbec83…`, unchanged): `ood_ratio=1.15`, `cos1_pct=1.0`, `min_group_size=30`, `placement_rule=1b`, `spring_weight=1.0`.
**T0:** Existing 19,334,153-row MONET world anchored by `H2 N6` (`1,933` rooms; never seen microscopy).
**T1:**
- **Tier 3A (`rxrx1`):** `125,510` 3-channel RGB fluorescence microscopy wells (`4` cell types: `HUVEC`, `HEPG2`, `RPE`, `U2OS`; `1,139` siRNAs; `3` well types).
- **Tier 3B (`rxrx3`):** `222,601` 6-channel Cell Painting wells converted to deterministic 256px RGB composites (`Recursion RGB_MAP`, 1st–99.5th percentile per-channel clipping; `HUVEC`, `735` CRISPR knockouts + `1,674` compounds).

## Plain summary of misses against the 2-point target (Tiers 2B and 3)

Against the plan's target (`new novel rows within 2.0 points of Arm 2 at 15, 100 and 400 neighbors`):
- **British Library (Tier 2B, frozen `1b`):** **misses at `100` (`92.64` vs `94.93`, `−2.29` pts) and `400` (`81.11` vs `85.34`, `−4.23` pts)**; beats Arm 2 at `15` (`+0.40` pts).
- **RxRx1 (Tier 3A, frozen `1b`):** **misses at `15` (`92.48` vs `96.43`, `−3.95` pts) and `100` (`89.37` vs `94.69`, `−5.32` pts)**; beats Arm 2 at `400` (`81.70` vs `78.18`, `+3.52` pts) and `2,000` (`+3.15` pts).
- **RxRx3-core (Tier 3B, frozen `1b`):** **passes at all three depths** (`−1.14` at `15`, `−0.31` at `100`, **`+9.30` above Arm 2** at `400`).

The cause of the RxRx1 miss is quantified below: only `36.4%` of RxRx1 wells crossed the frozen `ood_ratio > 1.15` threshold on pass 1 (because RxRx1 projects near a sparse corner of MONET where `c18_radii_t0` is already wide), so pass 1 created only `608` fine centroids (`~206` wells/centroid instead of `64`), even though `99.93%` of all `125,510` RxRx1 wells immediately jumped into those new centroids.

## 1. Tier 3A: MONET 19.33M + RxRx1 (`125,510` wells)

Scored on `1,536` old MONET + `1,536` RxRx1 queries against exact truth over all `19,459,663` rows.

| Arm | Old MONET (15/100/400) | **RxRx1 (15/100/400/2k/10k)** | B15 | `cell_type` Pur@15 | `sirna_id` Pur@15 | `well_type` Pur@15 | T0 unmoved | Room disp p95 (rad) | Room ρ | 5-NN kept | In new rooms | Inside T0 spheres | `k_fine` | VP 512³ | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Frozen append** | 98.71 / 95.02 / 87.87 | 62.20 / 60.96 / 59.59 / 56.97 / 49.01 | 0.63 | 51.76% | 0.16% | 81.67% | 100.0% | 0.00 | 1.0000 | 100.0% | 0.0% | 99.27% | 0 | 96.98% | 4 s |
| **Arm 1 (`1b`, FROZEN)** | **98.71 / 95.02 / 87.87** | **92.48 / 89.37 / 81.70 / 68.80 / 49.48** | **3.70** | **80.56%** | **0.36%** | **82.33%** | **100.0%** | **0.00** | **1.0000** | **99.9%** | **99.93%** | **0.31%** | 608 | 96.83% | **54 s** |
| *Extra: Arm 1 two-pass recruit (`1b`)* | **98.71 / 95.02 / 87.87** | **98.39 / 92.14 / 82.54 / 72.88 / 46.80** | **6.53** | **89.22%** | **0.41%** | 81.92% | **100.0%** | **0.00** | **1.0000** | **99.9%** | **100.00%** | **0.12%** | 1,960 | 96.93% | 67 s |
| **Arm 2: Anchored rebuild** | 98.61 / 94.40 / 87.46 | 96.43 / 94.69 / 78.18 / 65.65 / 53.13 | 4.41 | 84.42% | 0.39% | 81.70% | 0.0% | 16.53 | 0.9416 | 76.6% | 0.0% | 99.75% | — | 96.95% | 903 s |

- **Frozen append collapses completely** on microscopy (`62.20 / 60.96 / 59.59`, `B15 = 0.63`, `cell_type` purity `51.8%`, barely above the 47% HUVEC majority class).
- **Frozen `1b` surgery** recovers **`+30.3 / +28.4 / +22.1` pts** over Arm 0, lifts `cell_type` purity from `51.8% → 80.6%`, puts `99.93%` of RxRx1 into `13` new rooms (`0.31%` inside T0 room spheres vs `99.3%` in Arm 0 and `99.8%` in Arm 2), and shifts old MONET rooms by **`0.00` radii** (`100.0%` old rows unmoved, `0.00` pt loss on old MONET, `0.67%` tiles rebuilt, `16.6×` faster than Arm 2).
- **Two-pass recruitment extra (`arm1_extra_recruit_1b`):** After pass 1's `608` centroids capture `99.93%` of RxRx1, refitting the recruited pool at full `1/64` density (`1,960` fine centroids) lifts RxRx1 to **`98.39 / 92.14 / 82.54 / 72.88`**, **`B15 = 6.53`**, and **`cell_type` purity `89.22%`** — beating Arm 2 on `wide@15` (`+1.96`), `wide@400` (`+4.36`), `wide@2,000` (`+7.23`), `B15` (`+2.12`), and `cell_type` purity (`+4.80` pts; closing within `2.4` pts of the high-D PCA-768 ceiling of `91.61%`!). Only `wide@100` (`92.14` vs `94.69`, `−2.55`) stays slightly below Arm 2.

## 2. Tier 3B: MONET 19.33M + RxRx3-core (`222,601` wells)

Scored on `1,536` old MONET + `1,536` RxRx3-core queries against exact truth over all `19,556,754` rows.

| Arm | Old MONET (15/100/400) | **RxRx3-core (15/100/400/2k/10k)** | B15 | `pert_type` Pur@15 | `well_type` Pur@15 | `gene` Pur@15 | `treat` Pur@15 | T0 unmoved | Room disp p95 | In new rooms | Inside T0 spheres | `k_fine` | VP 512³ | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Frozen append** | 98.72 / 95.04 / 87.91 | 52.01 / 51.08 / 49.63 / 46.81 / 40.60 | 0.42 | 55.33% | 26.72% | 3.97% | 4.42% | 100.0% | 0.00 | 0.0% | 99.92% | 0 | 96.98% | 5 s |
| **Arm 1 (`1b`, FROZEN)** | **98.72 / 95.04 / 87.92** | **93.63 / 90.51 / 74.20 / 61.90 / 42.93** | **3.72** | **64.53%** | **33.07%** | **5.63%** | **5.84%** | **100.0%** | **0.00** | **99.98%** | **0.02%** | 1,906 | 96.43% | **55 s** |
| *Extra: Arm 1 (`1a`, no push)* | 98.72 / 95.04 / 87.92 | 93.70 / 90.69 / 75.00 / 62.29 / 43.37 | 3.85 | 64.86% | 33.31% | 5.49% | 5.89% | 100.0% | 0.00 | 99.98% | **90.37%** | 1,906 | 96.46% | 56 s |
| *Extra: Arm 1 (`1c`, 15-NN+push)* | 98.72 / 95.04 / 87.92 | 93.05 / 90.46 / 74.75 / 61.97 / 44.65 | 3.45 | 64.77% | 33.06% | 5.57% | 5.89% | 100.0% | 0.00 | 99.98% | **0.48%** | 1,906 | 96.92% | 55 s |
| *Extra: Arm 1 two-pass recruit (`1b`)* | **98.72 / 95.04 / 87.92** | **96.31 / 87.65 / 72.80 / 63.30 / 39.47** | **4.51** | **66.80%** | **33.57%** | **6.23%** | **5.95%** | **100.0%** | **0.00** | **99.99%** | **0.01%** | 3,478 | 96.38% | 68 s |
| **Arm 2: Anchored rebuild** | 98.75 / 95.10 / 88.00 | 94.77 / 90.82 / 64.90 / 49.75 / 42.36 | 3.53 | 64.85% | 32.48% | 5.16% | 5.51% | 0.0% | 13.16 | 0.0% | 99.99% | — | 97.03% | 910 s |

- **Frozen append collapses even harder** on RxRx3-core (`52.01 / 51.08 / 49.63`, `B15 = 0.42`).
- **Frozen `1b` surgery passes every 2-point target** (`−1.14` at 15, `−0.31` at 100, **`+9.30` above Arm 2** at 400, **`+12.15` above Arm 2** at 2,000), cuts sphere collision from `90.37%` (`1a`) and `99.99%` (Arm 2) down to **`0.02%`**, creates `22` new microscopy rooms (`99.98%` containment), and produces **`0.00` radii** displacement across all `1,933` existing MONET rooms (`ρ = 1.0000`, `5-NN kept = 100.0%`, `1.13%` changed-room share, `16.5×` faster than Arm 2).
- **Spatial placement caveat *(Revised 2026-11-24)*:** Although the 22 new RxRx3 rooms overlap no existing room (`0.02%` inside T0 spheres), they still sit in **one small clump at the centre of the map** (`gsv:/data2/hunt-lab/cluster/surgery-view/shots/t3-rxrx3.png`). Zero overlap is not the same as a visible island at the map rim.
- **Two-pass recruitment extra (`kf: 1,906 → 3,478`) *(Revised 2026-11-24)*:** Pushes `wide@15` to **`96.31`** (`+1.54` above Arm 2), `B15` to **`4.51`** (`+0.98` above Arm 2), and raises every biological label purity (`pert_type` `66.80%`, `well_type` `33.57%`, `gene` `6.23%`, `treatment` `5.95%` — all beating Arm 2 and recovering `93%` of the high-D PCA-768 `gene` ceiling of `6.66%`), with a trade-off at `k=100` (`87.65` vs `90.51`, `−2.86` pts) because finer cells span fewer than 100 wells each (`64` wells/cell vs `117`). Note that the proposed `> 100 rows per new fine centroid` trigger separating RxRx1 from T1/BL/RxRx3 was chosen after seeing these four datasets and is unconfirmed until Round 2 Part B5.

## 3. Triggered 2M MONET + RxRx3-core Comparison: Native 1,536-d vs Frozen PCA-768

Triggered by S0.5 (`pca_unit_subspace_ret_mean = 0.5845 / 0.5979 < 0.65`). Both maps fit `2^12` + `2^15` centroids on the exact same `2,000,000` MONET + `222,601` RxRx3-core rows (`cuML UMAP` top, chain `r = 0.45`, `micro_source10`) and are scored against the **same exact native 1,536-d ground truth** (`1,024` MONET + `1,024` RxRx3 queries):

| Space | Old MONET 2M (15/100/400) | **RxRx3-core (15/100/400/2k)** | RxRx3 B15 | `pert_type` Pur@15 | `well_type` Pur@15 | `gene` Pur@15 | `treat` Pur@15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Native 1,536-d** | 95.21 / 87.08 / 72.23 | 60.83 / 52.51 / 24.15 / 12.48 | 3.86 | 65.41% | 31.89% | 6.89% | 6.31% |
| **Frozen PCA-768** | 95.27 / 86.79 / 71.63 | 60.03 / 51.01 / 24.26 / 12.11 | 3.76 | 65.04% | 33.10% | 6.20% | 6.17% |
| `PCA-768 − 1,536-d` | +0.06 / −0.29 / −0.60 | **−0.80 / −1.50 / +0.11 / −0.37** | −0.10 | −0.37 pt | +1.21 pt | −0.69 pt | −0.14 pt |

**Verdict:** Despite losing ~40% of microscopy squared norm, projecting RxRx3-core through MONET's frozen web-photo PCA-768 costs only **`0.8–1.5` points** on map neighborhoods against exact 1,536-d truth and **`<= 0.69` pt** on biological label purity (while cutting vector storage and matmul cost in half). Retaining the frozen PCA-768 space is justified even for far-novel fluorescence microscopy.
