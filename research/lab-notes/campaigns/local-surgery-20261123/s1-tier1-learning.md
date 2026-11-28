# S1: Tier 1 — Withheld MONET (15.56M → 19.33M)

**Completed:** 2026-11-23 06:52 UTC.
**Code:** `~/code/latent-basemap/experiments/local_surgery_20261123/{s1_prep.py,s1_tier1.py,surgery_core.py}`.
**Outputs:** `/data2/latent-basemap-research/local-surgery-20261123/t1/` and `/data2/latent-basemap-research/local-surgery-20261123/frozen-settings.json` (`sha256: e8bbec835917f466f66f324934d9ee4dff57d8d4d5fefd483389f23c03fdca6e`).

## Split construction (seed 0)

From the 145 vector-similarity containers of `world-monet-v1-leaf16` (`m/hunt-monet/labels-l1.i32.npy`, cut without consulting the map):
- **12 withheld domains** (4 per isolation third, where isolation = max cosine to any other container mean):
  - Most isolated (cos `0.165–0.251`): containers `10, 59, 88, 106` (`622,505` rows)
  - Middle isolated (cos `0.265–0.333`): containers `37, 52, 58, 68` (`563,754` rows)
  - Least isolated (cos `0.436–0.627`): containers `56, 127, 141, 143` (`587,486` rows) — closest to a hard near-novel case
- **3 doubled domains** (1 per remaining third): containers `35, 38, 120` (`423,426` total: 50% in T0, 50% in T1 so arrival literally doubles their mass)
- **Counts:** `T0 = 15,560,408` rows; `T1 = 3,773,745` rows (`1,773,745` novel + `1,788,288` regular familiar + `211,712` doubled familiar). Total `19,334,153` rows = the exact full MONET 19.3M world.
- **Dev queries (4,096):** `1,536` old, `1,024` regular familiar, `256` doubled familiar, `1,280` novel (`428` most / `428` middle / `424` least isolated).
- **Caveat (as required by plan):** Withheld domains are separable in vector space by construction, so Tier 1 capture rates are an upper reading; the 4 least-isolated domains are reported separately below.

## T0-only top network (`net-t0`) vs existing `H2 N6`

`net-t0` (width `1024`, `100,000` updates, seed `42`) was trained exclusively on T0's `32,768` (`2^15`) centroids — never seeing any of the 12 withheld domains. Scored on T0's `1,536` old queries over T0's `15.56M` rows:

| Top network | wide@15 | wide@100 | wide@400 | wide@2,000 | wide@10,000 | B15 | R0.1% | far > 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`net-t0` (T0-only, 1024w, 100k)** | **98.68** | **93.88** | **86.34** | 68.14 | **52.07** | **14.92** | **43.91** | **0.00%** |
| Existing `H2 N6` (6M full MONET) | 98.69 | 93.79 | 86.17 | 68.85 | 50.48 | 14.44 | 42.44 | 0.07% |
| `net-t0 − H2 N6` | −0.01 | +0.09 | +0.17 | −0.71 | +1.59 | +0.48 | +1.47 | −0.07 |

`net-t0` is within `0.71` points of `H2 N6` everywhere (well within the 2-point check) and beats it at `100`, `400`, `10,000`, `B15`, and `R0.1%`.

## Novelty & straggler filter sweep (Step 1–2)

Before straggler filtering, the raw OOD ratio (`ood_confidence.py`) over-flags familiar rows because individual rows sit farther from 15 centroids than centroids sit from each other. Requiring each candidate new centroid to (a) have `>= 30` rows (`min_group_size`) and (b) beat T0's nearest centroid cosine (`beats_t0`) collapses familiar false flags by `20–30×` while retaining high novel capture:

| `ood_ratio` thr | Raw flagged | Raw novel / fam FF | Kept novel (`beats_t0` + `>=30`) | **Kept fam FF** | Novel in new rooms | Least-iso in new rooms | New / split rooms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1.15 (frozen)** | 3,544,056 | 99.5% / 88.9% | **91.7%** | **4.24%** | **95.1%** | **94.6%** | 176 / 9 |
| 1.30 | 2,968,287 | 95.5% / 63.7% | 87.8% | 2.39% | 92.1% | 92.4% | 168 / 9 |
| 1.50 | 1,805,383 | 71.7% / 26.7% | — | 0.65% | 73.3% | 73.1% | 131 / 28 |

## Master Arm Comparison (Tier 1)

All arms use `net-t0` except `arm3_umap_*` (fresh cuML UMAP) and the labelled `*_leak_h2n6` side readings.

| Arm | Old (15/100/400) | New Fam (15/100) | **New Novel (15/100/400)** | Nov B15 | Nov Pur@15 | **Least-iso (15/100)** | T0 unmoved | Room disp p95 (rad) | Room ρ | 5-NN kept | Nov in new | VP 512³ | Untouched rooms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Frozen append** | 98.73 / 94.59 / 87.28 | 98.74 / 95.35 | 92.90 / 89.19 / 80.85 | 5.8 | 79.92% | 88.11 / 82.94 | 100.0% | 0.00 | 1.0000 | 100.0% | 0.0% | 98.51% | 100.0% |
| **Arm 1 (`1a`, spr=0.25)** | 98.88 / 94.67 / 87.79 | 98.86 / 94.36 | 98.41 / 94.07 / 85.41 | 12.3 | 95.33% | 96.79 / 89.84 | 100.0% | 2.31 | 0.9993 | 93.5% | 95.1% | 98.10% | 99.4% |
| **Arm 1 (`1b`, spr=0.00)** | 98.88 / 94.68 / 87.80 | 98.86 / 94.43 | 98.42 / 94.25 / 85.79 | 12.3 | 95.33% | 96.79 / 89.95 | 100.0% | 7.48 | 0.9910 | 71.0% | 95.1% | 98.40% | 99.4% |
| **Arm 1 (`1b`, spr=0.25)** | 98.88 / 94.68 / 87.80 | 98.86 / 94.43 | 98.42 / 94.25 / 85.79 | 12.3 | 95.33% | 96.79 / 89.95 | 100.0% | 2.48 | 0.9991 | 91.5% | 95.1% | 98.40% | 99.4% |
| **Arm 1 (`1b`, spr=1.00, FROZEN)** | **98.88 / 94.68 / 87.80** | **98.86 / 94.43** | **98.42 / 94.25 / 85.79** | **12.3** | **95.33%** | **96.79 / 89.95** | **100.0%** | **0.56** | **1.0000** | **98.2%** | **95.1%** | **98.40%** | **99.4%** |
| Arm 1 (`1c`, spr=0.25) | 98.88 / 94.68 / 87.81 | 98.84 / 94.45 | 98.46 / 94.28 / 85.53 | 12.5 | 95.45% | 96.86 / 89.96 | 100.0% | 2.10 | 0.9994 | 92.5% | 95.1% | 98.42% | 99.4% |
| Arm 1 (`1b`, `1-resplit`) | 98.89 / 94.67 / 87.78 | 98.86 / 94.52 | 98.42 / 94.25 / 85.78 | 12.3 | 95.16% | 96.84 / 89.97 | 99.02% | 2.18 | 0.9993 | 93.3% | 95.1% | 98.40% | 99.5% |
| *Side: Arm 1 (`1b`, leak H2 N6)* | 98.88 / 94.68 / 87.81 | 98.85 / 94.57 | 98.50 / 94.18 / 85.85 | 12.2 | 95.34% | 96.93 / 89.59 | 100.0% | 0.03 | 1.0000 | 99.8% | 95.1% | 95.87% | 99.4% |
| **Arm 2: Anchored rebuild (`net-t0`)** | 98.78 / 95.23 / 88.02 | 98.80 / 95.12 | 98.53 / 95.35 / 87.44 | 12.9 | 90.83% | 97.28 / 92.09 | 0.0% | 28.57 | 0.9546 | 45.6% | 42.7% | 98.95% | 0% (rebuilt) |
| *Side: Arm 2 (leak H2 N6)* | 98.87 / 95.11 / 88.19 | 98.72 / 95.32 | 98.70 / 95.48 / 89.03 | 12.9 | 90.75% | 97.47 / 92.36 | 0.0% | 303.48 | 0.0052 | 5.9% | 75.8% | 98.37% | 0% (rebuilt) |
| **Arm 3: Unanchored UMAP (s0/s1/s2)** | 98.93 / 95.26 / 88.28 | 98.83 / 95.42 | 98.78 / 95.47 / 88.75 | 13.3 | 90.86% | 97.47 / 92.45 | 0.0% | 140.2 | 0.635 | 25.7% | 0.0% | 99.47% | 0% (rebuilt) |

## Seed spread (seeds 0, 1, 2)

- **Arm 1 (`1b`, `thr=1.15`, `spr=0.25`):** novel wide@15 = `98.42 / 98.44 / 98.70` (spread `0.28`), wide@100 = `94.25 / 94.11 / 94.00` (spread `0.25`), wide@400 = `85.79 / 86.27 / 86.16` (spread `0.48`), B15 = `12.3 / 12.8 / 13.3`.
- **Gain of Arm 1 over Arm 0:** `+5.52` at k=15 and `+5.06` at k=100 (`~20×` the seed spread!). Gate G1 **passes decisively**.
- **Arm 3 (`umap`, seeds 0, 1, 2):** novel wide@15 = `98.80 / 98.77 / 98.76` (spread `0.04`), wide@100 = `95.53 / 95.46 / 95.43` (spread `0.10`), room ρ = `0.594 / 0.581 / 0.731`.

## Key findings & frozen settings

1. **Local surgery matches anchored rebuild on novel rows within 1.65 pts** (`−0.11 / −1.10 / −1.65` at 15/100/400, clearing the `<= 2.0 pt` bar at all three depths) while beating Arm 2 on novel 15-NN domain purity (`95.33%` vs `90.83%`) and keeping **100.0% of old rows unmoved** and **99.4% of T0 rooms byte-identical**.
2. **Spring weight matters critically:** Without a spring (`spr=0.0`), inserting 176 new rooms pushes untouched rooms by `7.48` radii (p95) and drops 5-NN room preservation to `71.0%`. With `spr=1.0`, p95 displacement drops `13×` to **`0.56` radii**, Spearman ρ = **`1.0000`**, and 5-NN preservation = **`98.2%`**.
3. **Rule `1b` (top net + 1.2× sphere push)** beats `1a` (+0.38 pt at k=400, +0.30% voxel purity) and ties `1c` while using the top network directly.
4. **Frozen settings (`frozen-settings.json`, sha256 `e8bbec83…`):** `ood_ratio=1.15`, `cos1_pct=1.0`, `overload_factor=2.0`, `min_group_size=30`, `placement_rule=1b`, `spring_weight=1.0`, `1-pin` default. Applied unchanged to Tiers 2B, 3, and 2A.
5. **Two-pass recruitment extra (`arm1_extra_recruit_1b`) *(Revised 2026-11-24)*:** Recruiting all `1,762,191` T1 rows captured by pass-1 novel centroids (`kf: 23,260 → 27,534`) yields old `98.88 / 94.69`, familiar `98.80 / 94.79`, novel **`98.62 / 93.67 / 86.79 / 73.50`**, `B15 = 13.3` (`+1.0`), `pur@15 = 95.43%`, `fam_ff = 3.78%` (down from `4.24%`), `t0_unmoved = 100.0%`, `disp_p95 = 0.64` rad. Like BL (`−1.11` at 100) and RxRx3 (`−2.86` at 100), refitting finer cells sharpens `k = 15` (`+0.20`) and `B15` (`+1.0`) at a small cost to `k = 100` (`−0.58`). The proposed rule ("run a second pass only when the first leaves over 100 rows per new fine centroid", separating RxRx1 at `206` from T1/BL/RxRx3) **was chosen after seeing the four datasets it is judged on and is unconfirmed until Round 2 Part B5.**

## Why Arm 2 (`arm2_net0`) scores `47.3` at `k = 2,000` on withheld rows — below Arm 0 (`61.5`) and Arm 1 (`73.8`)

This inversion is real across all 12 withheld domains (`47.31` vs Arm 0 `61.46`, Arm 1 `73.79`, Arm 2 with `H2 N6` `73.58`, Arm 3 UMAP `69.43`) and comes from the interaction between **unseen-domain top-network interleaving** and **coarse-centroid mass**:

1. **In Arm 2 (`arm2_net0`), `2^15` centroids are small (`513` median rows) and interleaved into T0 by `net-t0`.** Refitting `2^15` (`32,768`) centroids on all 19.3M rows assigns `2,873` coarse centroids to the 12 withheld domains (median `513` rows each). At `k = 400`, a query stays inside its own `2^15` centroid's chained `2^18` subtree (`wide@400 = 87.4%`). At `k = 2,000`, it must step across `~4` neighboring `2^15` centroids in 3D. Because `net-t0` was trained strictly on T0 and never saw the 12 withheld domains, it folds those `2,873` OOD `2^15` centroids into T0's dense interior: **`49.7%`** of withheld `2^15` centroids have an unrelated T0 centroid as their #1 nearest 3D neighbor (vs `11.5%` under `H2 N6`), and their 15-NN 3D same-domain purity drops nearly `4×` from **`82.3%`** (`H2 N6`) to **`21.7%`** (`net-t0`). Crossing out of a `513`-row `2^15` cell therefore immediately spills into interleaved T0 neighborhoods (`87.4% → 47.3%` at `2,000`, `18.7%` at `10,000`).
2. **Why Arm 0 (`61.5`) beats Arm 2 at `k = 2,000`:** Having no centroids of their own, withheld rows pile onto the same boundary T0 cells (the top 100 T0 cells absorb `28.2%` of all withheld rows; median withheld row shares its T0 cell with `652` withheld rows, `p90 = 8,189`). That accidental crowding keeps `k = 2,000` inside one piled-up cell instead of dispersing across `2,873` interleaved `2^15` centroids.
3. **Why Arm 1 (`73.8`) beats both Arm 0 and Arm 2 at `k = 2,000`:** Local surgery gives the novel pool `727` coarse anchors averaging **`2,353` rows per anchor** (`4.6×` larger than Arm 2's `513`-row `2^15` centroids) and `1b` pushes those anchors outside T0's room spheres. Thus `k = 2,000` stays inside one un-interleaved novel coarse subtree (`73.8%`), only feeling `net-t0`'s lack of OOD global layout at `k = 10,000` (`32.8%`, vs `54.5%` under `H2 N6`).
4. **Implication:** An anchored full rebuild with a frozen top network is *not* automatically superior to local surgery in the medium-far range (`k = 2,000`) when genuinely unseen domains arrive, because finer refitted top centroids expose more OOD anchors to unpushed projection into T0's interior. Either the top network must be fine-tuned/refit on the new coarse centroids (`arm2_leak_h2n6` / `arm3`), or coarse anchors must be kept larger and pushed out of T0's spheres (as Arm 1 `1b` does).

