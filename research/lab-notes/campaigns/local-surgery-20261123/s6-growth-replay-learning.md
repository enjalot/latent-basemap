# S6 Learning Page: 8-Round Growth Replay on Tier 1

**Run date:** 2026-11-24 UTC  
**Script:** `~/code/latent-basemap/experiments/local_surgery_20261123/s6_growth_replay.py`  
**Outputs:** `/data2/latent-basemap-research/local-surgery-20261123/growth/{rounds.json,schedule.json,sample2m.npz,pos_final.f32.npy,row_room_final.i32.npy,arrival_round_all.u8.npy,rooms_final.npz}`  
**Frozen settings:** `frozen-settings.json` (`sha256: e8bbec835917f466f66f324934d9ee4dff57d8d4d5fefd483389f23c03fdca6e`), unchanged across all 8 rounds (`ood_ratio=1.15`, `cos1_pct=1.0`, `min_group_size=30`, `overload_factor=2.0`, placement `1b`, `spring_weight=1.0`, `1-pin`).  
**Cost:** `840.6 s` wall (`14.0 min`), `112.8 s` GPU (`1.88 GPU-min`, well inside the 1 GPU-hour / 10 CPU-hour S6 limit).

---

## 1. Arrival Schedule (Seed 0)

Tier 1's 3,773,745 arriving rows (1,788,288 regular familiar, 211,712 doubled familiar from 3 domains, 1,773,745 novel from 12 withheld domains) are sliced into 8 sequential rounds starting from Tier 1's T0 (`15,560,408` rows, `262,144` fine centroids, `1,556` rooms, `net-t0`):

- **Regular familiar rows:** spread evenly (`223,536` rows per round across rounds 1–8).
- **Doubled familiar domains (3 domains):** split evenly across rounds 2–5 (`52,928` rows/round).
- **12 withheld novel domains:** two domains start in each of rounds 1–6 and arrive in thirds over three consecutive rounds (`start`, `start+1`, `start+2`):
  - R1 start: domains `59` (133,842), `143` (219,472) → R1–R3
  - R2 start: domains `37` (163,350), `106` (73,676) → R2–R4
  - R3 start: domains `127` (52,601), `68` (124,439) → R3–R5
  - R4 start: domains `10` (294,128), `141` (173,831) → R4–R6
  - R5 start: domains `58` (137,322), `88` (120,859) → R5–R7
  - R6 start: domains `56` (141,582), `52` (138,643) → R6–R8
  - Rounds 7 and 8 introduce no brand-new domains; they only grow domains opened in rounds 5 and 6.

Each round starts strictly from the previous round's centroid table, 3D positions, and room partition, applying local surgery with the exact frozen settings and zero hyperparameter changes.

---

## 2. Per-Round Trajectory (Fixed Query Sets, Stability vs Round 0)

| Round | +Rows | Total Rows | Centroids (+Nov / +Spl) | Rooms (T0 Unch / +New / +Spl) | Old w15 / w100 / w400 | Fam w15 / w100 | Nov w15 / w100 / w400 / w2k | Nov B15 | Nov Pur@15 | Batch FF | T0 Unmoved | Disp Med / p95 (rad) | ρ (Old Rooms) | NN5 Kept | Voxel Pur | Wall / GPU (s) |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **R0** | 0 | 15,560,408 | 262,144 (0 / 0) | 1,556 (1,556 / 0 / 0) | 98.68 / 93.88 / 86.34 | — | — | — | — | — | 100.0% | 0.000 / 0.000 | 1.00000 | 100.0% | 98.48% | — |
| **R1** | 341,308 | 15,901,716 | 263,524 (+1,360 / +20) | 1,567 (1,556 / +11 / 0) | 98.68 / 93.97 / 86.49 | 98.82 / 95.64 | 98.59 / 94.11 / 82.84 / 71.93 | 8.28 | 90.20% | 0.06% | 100.0% | 0.0002 / 0.007 | 1.00000 | 99.90% | 98.47% | 85.8 / 10.7 |
| **R2** | 473,244 | 16,374,960 | 268,203 (+1,989 / +2,690) | 1,597 (1,550 / +12 / +10) | 98.73 / 94.07 / 86.70 | 98.73 / 95.37 | 98.75 / 92.16 / 80.80 / 66.20 | 10.98 | 91.31% | 0.13% | 100.0% | 0.0013 / 0.300 | 0.99997 | 99.38% | 98.45% | 103.9 / 13.3 |
| **R3** | 532,258 | 16,907,218 | 272,212 (+2,037 / +1,972) | 1,628 (1,550 / +11 / +14) | 98.76 / 94.19 / 86.91 | 98.77 / 95.05 | 98.14 / 91.74 / 79.24 / 64.76 | 10.45 | 93.51% | 0.10% | 100.0% | 0.0027 / 0.763 | 0.99994 | 98.23% | 98.45% | 106.9 / 15.2 |
| **R4** | 570,473 | 17,477,691 | 276,450 (+2,599 / +1,639) | 1,659 (1,549 / +18 / +9) | 98.80 / 94.31 / 87.15 | 98.75 / 95.01 | 98.14 / 91.54 / 79.55 / 66.68 | 9.75 | 94.66% | 0.08% | 100.0% | 0.0054 / 1.217 | 0.99983 | 96.89% | 98.37% | 112.4 / 16.6 |
| **R5** | 577,524 | 18,055,215 | 282,009 (+2,447 / +3,112) | 1,694 (1,549 / +14 / +8) | 98.80 / 94.44 / 87.38 | 98.89 / 95.46 | 98.12 / 91.83 / 79.52 / 66.59 | 9.51 | 94.82% | 0.08% | 100.0% | 0.0080 / 1.565 | 0.99972 | 96.11% | 98.35% | 121.2 / 17.2 |
| **R6** | 558,990 | 18,614,205 | 286,662 (+2,418 / +2,235) | 1,729 (1,549 / +13 / +15) | 98.85 / 94.54 / 87.58 | 98.82 / 95.37 | 97.93 / 91.57 / 79.03 / 65.80 | 9.06 | 94.50% | 0.07% | 100.0% | 0.0111 / 2.174 | 0.99954 | 94.90% | 98.34% | 121.6 / 17.1 |
| **R7** | 403,004 | 19,017,209 | 289,688 (+1,109 / +1,917) | 1,749 (1,549 / +4 / +10) | 98.87 / 94.62 / 87.71 | 98.87 / 95.48 | 98.01 / 91.86 / 79.14 / 66.26 | 8.85 | 94.72% | 0.04% | 100.0% | 0.0154 / 2.643 | 0.99932 | 94.25% | 98.35% | 114.7 / 12.6 |
| **R8** | 316,944 | 19,334,153 | 290,698 (+462 / +548) | 1,758 (1,549 / +2 / +6) | **98.87 / 94.69 / 87.82** | **98.84 / 95.51** | **97.98 / 91.96 / 79.15 / 66.27** | **8.55** | **94.55%** | **0.03%** | **100.0%** | **0.0179 / 2.880** | **0.99920** | **93.84%** | **98.35%** | 74.0 / 10.0 |

*Far-flung rows (`>30` units from neighbors) remain `0.00%` in every group in every round (`far_p95 = 2.12` old, `2.15` familiar, `4.48` novel at R8).*

---

## 3. End State (Round 8) vs Single-Shot Arm 1 and Arm 2

| Metric (19.33M Final Map) | S6 Round 8 (8-Round Replay) | Single-Shot Arm 1 (Frozen `1b`, `spr=1.0`) | Arm 2 (`arm2_net0`, Full Refit) | Δ (R8 vs Single-Shot) | Δ (R8 vs Arm 2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old `wide15 / 100 / 400` | **98.87 / 94.69 / 87.82** | 98.76 / 94.57 / 87.64 | 98.76 / 94.59 / 87.88 | +0.11 / +0.12 / +0.18 | +0.11 / +0.10 / −0.06 |
| Familiar `wide15 / 100 / 400` | **98.84 / 95.51 / 88.96** | 98.89 / 95.67 / 89.20 | 98.97 / 95.60 / 89.37 | −0.05 / −0.16 / −0.24 | −0.13 / −0.09 / −0.41 |
| Novel `wide15` | **97.98** | 98.42 | 98.53 | **−0.44** | **−0.55** |
| Novel `wide100` | **91.96** | 94.25 | 95.35 | **−2.29** | **−3.39** |
| Novel `wide400` | **79.15** | 85.79 | 87.44 | **−6.64** | **−8.29** |
| Novel `wide2000` | **66.27** | 73.79 | 47.31 | −7.52 | **+18.96** |
| Novel `B15` | **8.55** | 12.30 | 12.16 | **−3.75** | −3.61 |
| Novel `purity@15` | **94.55%** | 95.33% | 90.83% | −0.78 pt | +3.72 pt |
| Total rooms | **1,758** | 1,750 | 1,933 | +8 (+0.5%) | −175 |
| Untouched T0 rooms | **1,549 / 1,556 (99.55%)** | 1,547 / 1,556 (99.42%) | 0 | +2 | — |
| T0 rows unmoved | **100.0%** | 100.0% | 0.0% | 0.0 pt | +100.0 pt |
| Room disp median / p95 (radii) | **0.018 / 2.880** | 0.002 / 0.564 | 2.66 / 28.60 | +0.016 / +2.316 | −2.64 / −25.72 |
| Old-room distance Spearman `ρ` | **0.99920** | 1.00000 | 0.9988 | −0.0008 | +0.0004 |
| Old-room 5-NN kept | **93.84%** | 98.20% | 59.30% | −4.36 pt | +34.54 pt |
| Novel rows in novel-origin rooms | **92.49%** | 95.10% | — | −2.61 pt | — |

---

## 4. What Changes Across Rounds and Why *(Revised 2026-11-24)*

1. **Old rows, familiar rows, and local novel structure hold up across all 8 rounds.**
   - Old rows never move (`100.0%` pinned) and improve slightly as density rises (`98.68 → 98.87` at `k=15`).
   - Familiar arrivals stay within `0.03–0.13%` batch false-flag rate and match old rows (`98.84/95.51` vs `98.87/94.69`).
   - Local novel quality holds near single-shot: `wide15 = 97.98` (`−0.44` vs single-shot, `−0.55` vs Arm 2) and `purity@15 = 94.55%` (`+3.72 pt` above Arm 2).
   - Room count does **not** blow up: `1,758` final rooms vs `1,750` single-shot (`+8` rooms, `+0.5%`), with `1,549/1,556` (`99.55%`) of T0 rooms completely untouched (only 7 T0 rooms split into 24 children).

2. **Why `state=='new'` containment drops to `22.78%` while true novel-origin containment stays `92.49%`:**
   - In R1, the first third of a novel domain creates new rooms (`state='new'`, `89.23%` containment).
   - When the second and third thirds of that same domain arrive in subsequent rounds, those rows match the centroids created in R1 and overload them, triggering **room splits on those newly born rooms** (changing their label from `'new'` to `'split'`).
   - Tracing `room_parent` lineage back to birth round shows `185` novel-origin rooms in the final map (`45` still `state='new'`, `140` `state='split'`), holding **`92.49%`** of all novel rows (`1,549` untouched T0 + `24` T0-origin splits + `185` novel-origin = `1,758`).

3. **Two separate behaviors — one early and flat, one cumulative *(Revised 2026-11-24)*:**
   - **Mid-range loss on new rows is present by Round 3 and flat afterwards (not cumulative):** At `k = 400`, novel scores step down from `82.84` (R1) → `80.80` (R2) → `79.24` (R3), and then stay flat between `79.03` and `79.55` through Round 8 (`79.15`, `−6.64` vs single-shot; `wide@100` similarly drops to `91.74` by R3 and stays `91.54–91.96` through R8). Because each novel domain arrives in three waves, Wave 1 allocates a small coarse+fine sub-chain (`14,421` novel centroids total) and Waves 2 & 3 largely trigger local cell splits (`+14,133` split children) packed inside Wave 1's local radius without refitting the domain's coarse layout.
   - **What DOES accumulate steadily across rounds is room displacement and loss of 5-NN neighbors:** Boundary `disp_p95` grows by **~`0.36` radii per round** (`0.007 → 0.30 → 0.76 → 1.22 → 1.56 → 2.17 → 2.64 → 2.88` radii vs `0.56` single-shot), and untouched-room **5-NN kept declines monotonically from `99.90%` (R1) down to `93.84%` (R8)** (`ρ = 1.0000 → 0.9992`, median displacement `0.018` radii). Eight rounds stayed above the `90%` 5-NN line, but linear creep at `~0.36` radii/round would eventually cross it over many more rounds.

4. **Plain operational takeaway:** Sequential local surgery leaves all round-0 rows unmoved and keeps room count flat (`1,758` vs `1,750`), but incurs a fixed early mid-range penalty (`−6.6` pts at `k=400` by round 3 from splitting instead of refitting growing domains) and steady per-round room creep (`~0.36` radii/round; `5-NN` `99.9% → 93.8%`), both tested directly in Round 2 Parts B1 and B2.
