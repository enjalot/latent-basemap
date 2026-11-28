# Round 2 — B1 Learning Page: Refitting Growing New-Origin Regions in the 8-Round Replay

**Completed:** 2026-11-24 UTC  
**Script:** `~/code/latent-basemap/experiments/local_surgery_20261123/r2_b1_growing_region.py`  
**Outputs:** `/data2/latent-basemap-research/local-surgery-20261123/r2/b1_growth/{baseline,every,grown,final}.json`, `b1_summary.json`  
**Settings:** Round 1's frozen settings (`ood_ratio=1.15`, `cos1_pct=1.0`, `min_group_size=30`, `overload_factor=2.0`, placement `1b`, `spring_weight=1.0`, `1-pin`), identical 8-round Tier 1 schedule (seed 0).

---

## Summary & Line Verdict

**Line:** *At round 8, new novel rows within `2.0` points of one-shot surgery (`94.25` at `100`, `85.79` at `400` for seed 0; `94.12 / 86.07` 3-seed mean) with `100.0%` of round-0 rows unmoved; if two variants pass, prefer the one that moves fewer new-origin rows.*

- **`final` (refit new-origin regions once after round 8) PASSES the line** (`98.73 / 92.76 / 84.16` at `15 / 100 / 400`, `B15 = 13.29`, `−1.49 / −1.63` vs seed-0 one-shot and `−1.36 / −1.91` vs 3-seed one-shot mean; **`100.0%` of round-0 rows unmoved**). It recovers `+4.36` points at `400` and `+4.88` on `B15` over `baseline` while moving `1.65M` new-origin rows **once** (median move `1.38` map units, p95 `5.94`), `4.0×` fewer cumulative row moves than `every`, and keeping T0 room displacement lower than baseline (`2.35` vs `2.55` radii p95).
- **`every` (refit after every round receiving rows) PASSES against seed-0 one-shot (`92.50 / 84.05`, `−1.75 / −1.74`) and is borderline against the 3-seed mean (`−2.02` at `400`)**, at a high stability cost: `6.51M` cumulative new-origin row moves (`81–100%` of new-origin rows moved in every round `2..8`) and higher T0 room displacement (`4.52` radii p95 vs `2.55` baseline).
- **`grown` (`1.5×` growth trigger) MISSES the line at `400`** (`92.59 / 82.31`, `−3.48` vs seed-0 one-shot) because domains arriving in thirds cross `1.5×` on wave 2 (`1/3 → 2/3`) and often stay below `1.5×` on wave 3 (`2/3 → 3/3`), leaving their final wave un-refitted (`2.19M` cumulative moves).
- **`baseline` (never refit) MISSES the line at `400`** (`92.63 / 79.80`, `−5.99` vs seed-0 one-shot, `B15 = 8.41`), reproducing Round 1 S6.
- **Note on stability of new material:** Whenever a new-origin region is refitted, **`81%–100%` of its rows move** (median `0.57–1.38` map units, p95 `4.6–7.4`). Refitting recovers mid-range quality at the price of moving the growing region's own rows — making a single post-growth consolidation (`final`) strictly preferable to per-round refitting (`every`).

---

## 1. Round 8 End-State Comparison

| Variant | Old (15/100) | Fam (15/100) | **Nov (15/100/400/2k)** | Nov B15 | Nov Pur@15 | Δ vs 1-Shot s0 (100 / 400) | R0 Unmoved | Cum. New-Origin Moves | Rooms (New / T0-Split) | T0 Disp p95 (rad) | 5-NN Kept | Wall (s) | Line |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| *One-shot Arm 1 (`1b`, s0)* | 98.88/94.68 | 98.86/94.43 | 98.42 / 94.25 / 85.79 / 73.79 | 12.30 | 95.33% | 0.00 / 0.00 | 100.0% | 0 | 1,750 (176 / 27) | 0.56 | 98.2% | — | ref |
| **`baseline`** (never refit) | 98.88/94.69 | 98.86/95.56 | 97.87 / 92.63 / 79.80 / 66.10 | 8.41 | 94.32% | −1.62 / **−5.99** | **100.0%** | **0** | 1,768 (165 / 72) | 2.55 | 93.4% | 678 | **MISS** |
| **`every`** (every active round) | 98.89/94.68 | 98.90/95.53 | 98.52 / 92.50 / 84.05 / 69.04 | 13.41 | 92.74% | −1.75 / −1.74 | **100.0%** | 6,506,076 | 1,778 (162 / 91) | 4.52 | 90.3% | 1,379 | PASS (high churn) |
| **`grown`** (`>= 1.5×` rows) | 98.89/94.70 | 98.87/95.41 | 98.55 / 92.59 / 82.31 / 67.03 | 11.93 | 93.28% | −1.66 / **−3.48** | **100.0%** | 2,192,674 | 1,775 (163 / 85) | 4.20 | 91.0% | 1,035 | **MISS** |
| **`final`** (once after R8) | **98.88/94.70** | **98.87/95.58** | **98.73 / 92.76 / 84.16 / 68.90** | **13.29** | 93.12% | **−1.49 / −1.63** | **100.0%** | **1,645,899** | 1,774 (164 / 82) | **2.35** | 93.1% | 941 | **PASS (best)** |

---

## 2. Per-Round Novel Score & New-Origin Row Movement

| Round | `baseline` Nov (15/100/400) | `every` Nov (15/100/400) | `every` Moved (share, dMed) | `grown` Nov (15/100/400) | `grown` Moved (share, dMed) | `final` Nov (15/100/400) | `final` Moved |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R1 | 98.59/94.11/82.84 | 98.59/94.11/82.84 | 0 (0%) | 98.59/94.11/82.84 | 0 (0%) | 98.59/94.11/82.84 | 0 |
| R2 | 98.53/92.42/80.79 | 98.93/93.14/84.43 | 284K (99.8%, 1.35) | 98.90/93.11/84.44 | 284K (99.7%, 1.35) | 98.53/92.42/80.79 | 0 |
| R3 | 98.31/92.22/80.14 | 98.53/91.64/82.47 | 477K (92.3%, 1.29) | 98.93/92.31/83.50 | 472K (91.2%, 1.21) | 98.23/92.28/80.01 | 0 |
| R4 | 98.49/92.75/80.78 | 98.80/93.25/85.94 | 638K (80.7%, 0.97) | 99.08/92.78/83.11 | 86K (10.9%, 1.22) | 98.39/91.87/79.69 | 0 |
| R5 | 98.30/92.61/80.43 | 98.80/93.60/85.06 | 961K (89.9%, 0.91) | 98.85/92.87/83.01 | 490K (45.7%, 1.13) | 98.15/92.12/79.94 | 0 |
| R6 | 97.92/92.32/79.60 | 98.48/92.49/83.43 | 1,228K (89.3%, 0.67) | 98.64/92.71/82.07 | 7K (0.5%, 0.27) | 98.02/91.64/79.76 | 0 |
| R7 | 97.98/92.67/79.94 | 98.77/92.95/84.28 | 1,420K (92.3%, 0.75) | 98.73/92.96/82.72 | 632K (40.9%, 1.02) | 98.08/91.94/80.08 | 0 |
| **R8** | **97.87/92.63/79.80** | **98.52/92.50/84.05** | **1,498K (92.5%, 0.57)** | **98.55/92.59/82.31** | **222K (13.7%, 1.34)** | **98.73/92.76/84.16** | **1,646K (100%, 1.38)** |

*Notes:* (1) Every round kept `100.000%` of Round-0 rows strictly unmoved (`max |Δpos| == 0.0`). (2) Refitting new-origin regions without updating the room-spacing anchor increases T0 room creep in `every` (`4.52` rad) and `grown` (`4.20` rad) because refitted regions slightly shift their centers and trigger another spacing nudge — reinforcing why B2's home-anchored/pinned spacing is needed alongside any region refit.
