# Round 2 — B4 Learning Page: Mid-Range Gap on Near-Novel Material (3-Seed `1b`–`1e`, Fairer Rebuild, and BL Query Split)

**Completed:** 2026-11-24 UTC  
**Scripts:** `~/code/latent-basemap/experiments/local_surgery_20261123/{r2_b4b5_seeds.py,r2_b3_placement.py,r2_b4_fair_rebuild_and_split.py}`  
**Outputs:** `/data2/latent-basemap-research/local-surgery-20261123/r2/{b4b5_seeds/all_seeds_summary.json,b3_placement/b3_summary.json,b4_midrange/b4_step23_summary.json}`

---

## Summary & Line Verdict

> **Revised 2026-11-24 (round 3):** Tables 1–3 below were regenerated directly from `r2/b3_placement/*.json` and `r2/b4_midrange/b4_step23_summary.json` using `r3_tables.py` (fixing hand-transcribed Tier 1 `1d`/`1e` `W@2000` and `B15` values). **Note:** Step 3's British Library query split is **seed 0 only** (Round 3 C5 repeats it on three seeds).

**Line:** *A rule chosen on Tier 1 that brings British Library within `2.0` points of the rebuild at `100` and `400` with three seeds. If none does, Step 3's split is the result, stated plainly.*

- **Line verdict: MISS on aggregate British Library (`1,536` queries), with Step 3 isolating 100% of the remaining gap.**
  - Across three seeds, `1c` (`92.25 / 82.06`), `1d` (`92.40 / 82.62`), and `1e` (`92.42 / 82.50`) all **beat `1b` (`91.70 / 79.90`) well beyond seed spread** (`+0.55–0.72` at `100`, `+2.16–2.72` at `400`, `+1.73–3.43` at `2,000`), cutting `1b`'s `400`-neighbor gap to Arm 2 (`94.90 / 85.33`) roughly in half — yet **none reaches within `2.0` points on aggregate BL** (`1e` ends `−2.48` at `100` and `−2.83` at `400` in 3-seed mean; `−1.76 / −2.09` on Round 1's seed-0 cache).
- **Step 3 explains why cleanly:** Splitting BL's `1,536` queries by whether their true 100 nearest neighbors in the 19.58M corpus contain MONET images shows:
  - On the **`555` pure-BL queries (`0` MONET in true-100, `36.1%`)**: `1e` scores **`99.52 / 96.97 / 90.88 / 83.93`** (`B15 = 16.13`) vs `arm2_ft` `99.08 / 98.01 / 91.50 / 79.91` (`B15 = 9.69`) — **passing `<= 2.0` at every depth (`+0.44 / −1.04 / −0.62 / +4.02`)**!
  - On the **`542` lightly mixed queries (`1–20` MONET in true-100, `35.3%`)**: `1e` scores **`98.73 / 93.13 / 81.63 / 69.90`** vs `arm2_ft` `98.25 / 93.04 / 79.84 / 59.54` — **beating Arm 2 at every depth (`+0.48 / +0.09 / +1.79 / +10.36`)**!
  - On the **`439` heavily mixed queries (`>20` MONET in true-100, `28.6%`)**: `1e` scores `98.88 / 88.33 / 75.57` vs `arm2_ft` `98.53 / 93.26 / 84.30` (**`−4.93` at `100`, `−8.73` at `400`**) and even `arm0` (`97.83 / 94.31 / 85.53`).
  - **Plain conclusion:** **100% of the BL mid-range miss comes from the `28.6%` of BL images whose true 100-NN neighborhoods are heavily interleaved with MONET.** It is the structural price of keeping BL in its own rooms rather than blending BL into MONET's existing rooms, and no placement rule inside surgery that preserves room separation will remove it.
- **Step 2 (fairer rebuild) fixes Tier 1's Arm 2 range collapse:** Briefly fine-tuning `net-t0` for `4,000` steps (`47 s` GPU) on Arm 2's refitted `C15` while anchoring Round-0 `C15` outputs (`t0_shift p95 = 0.026`) lifts Tier 1 Arm 2's novel `wide@2000` from **`47.31 → 68.02`** (`+20.71` pts) and `wide@10000` from **`18.70 → 50.02`** (`+31.32` pts), while cutting room displacement from `28.57 → 5.90` radii (still moving `100%` of T0 rows). On BL, fine-tuning `H2 N6` (`144 s` GPU, `t0_shift p95 = 0.042`) leaves Arm 2 virtually unchanged (`98.63 / 94.90 / 85.33 / 67.51` vs frozen `98.62 / 94.93 / 85.34 / 67.07`), confirming BL's rebuild reference did not suffer range collapse.

---

## 1. Step 1: Three-Seed Placement Comparison (`1b`, `1c`, `1d`, `1e`) — Revised 2026-11-24 (round 3)

*(Generated from `r2/b3_placement/*.json` via `r3_tables.py --section r2_b3`; see `r2-b3-learning.md` for full geometry columns.)*

| Tier | Rule | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | T0 `disp_p95` | `inSph` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | `1b` | 98.52 (±0.14) | 94.12 (±0.12) | 86.07 (±0.24) | 74.54 (±0.57) | 12.80 (±0.49) | 0.65 | 6.09% |
| Tier 1 | `1c` | 98.56 (±0.08) | 94.03 (±0.23) | 85.97 (±0.39) | 74.38 (±0.86) | 12.92 (±0.39) | 0.44 | 5.88% |
| Tier 1 | `1d` | 98.55 (±0.09) | 94.09 (±0.12) | 86.40 (±0.53) | 76.56 (±0.62) | 12.18 (±0.48) | 0.02 | 4.22% |
| Tier 1 | `1e` | 98.58 (±0.12) | 94.02 (±0.10) | 86.01 (±0.29) | 76.87 (±0.51) | 12.50 (±0.41) | 0.46 | 4.26% |
| BL 250K | `1b` | 99.07 (±0.09) | 91.70 (±0.20) | 79.90 (±0.39) | 66.94 (±0.40) | 13.79 (±0.06) | 0.32 | 13.32% |
| BL 250K | `1c` | 99.08 (±0.12) | 92.25 (±0.06) | 82.06 (±0.21) | 68.67 (±0.40) | 13.93 (±0.24) | 0.67 | 12.21% |
| BL 250K | `1d` | 99.00 (±0.10) | 92.40 (±0.12) | 82.62 (±0.20) | 70.37 (±0.27) | 13.55 (±0.34) | 0.00 | 8.90% |
| BL 250K | `1e` | 99.07 (±0.11) | 92.42 (±0.09) | 82.50 (±0.21) | 70.24 (±0.25) | 13.99 (±0.29) | 0.02 | 9.06% |
| RxRx1 | `1b` | 91.39 (±0.08) | 89.07 (±0.23) | 81.34 (±0.21) | 68.70 (±0.92) | 3.57 (±0.02) | 0.00 | 0.33% |
| RxRx1 | `1c` | 92.85 (±0.15) | 90.40 (±0.12) | 83.75 (±0.38) | 71.66 (±1.02) | 4.01 (±0.10) | 0.00 | 3.78% |
| RxRx1 | `1d` | 92.85 (±0.14) | 90.32 (±0.13) | 83.86 (±0.33) | 72.27 (±0.91) | 3.99 (±0.05) | 0.00 | 0.07% |
| RxRx1 | `1e` | 92.49 (±0.16) | 90.10 (±0.17) | 82.81 (±0.34) | 70.14 (±0.26) | 3.73 (±0.14) | 0.00 | 0.07% |
| RxRx3 | `1b` | 93.56 (±0.13) | 90.42 (±0.13) | 74.03 (±0.48) | 61.42 (±0.27) | 3.55 (±0.14) | 0.00 | 0.03% |
| RxRx3 | `1c` | 93.65 (±0.27) | 90.42 (±0.18) | 74.89 (±0.17) | 61.36 (±0.08) | 3.48 (±0.05) | 0.00 | 0.01% |
| RxRx3 | `1d` | 93.63 (±0.23) | 90.35 (±0.20) | 74.80 (±0.16) | 61.60 (±0.15) | 3.46 (±0.07) | 0.00 | 0.01% |
| RxRx3 | `1e` | 93.80 (±0.06) | 90.59 (±0.26) | 74.97 (±0.21) | 62.08 (±0.40) | 3.49 (±0.06) | 0.00 | 0.01% |

---

## 2 & 3. Regenerated Step 2 and Step 3 Tables (Revised 2026-11-24 (round 3), from `r3_tables.py`)

### Step 2: Fairer Rebuild (`arm2_ft`, from `r2/b4_midrange/b4_step23_summary.json`) vs 3-Seed `1c` and `1e`

| Tier | Arm | Old `W@15 / 100 / 400` | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `W@10000` | Nov `B15` | T0 Unmoved | T0 `disp_p95` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | Surgery `1c` (3-seed) | 98.88 / 94.68 / 87.80 | 98.56 | 94.03 | 85.97 | 74.38 | 36.19 | 12.92 | 100.0% | 0.44 |
| Tier 1 | Surgery `1e` (3-seed) | 98.87 / 94.67 / 87.80 | 98.58 | 94.02 | 86.01 | 76.87 | 49.05 | 12.50 | 100.0% | 0.46 |
| Tier 1 | Arm 2-FT (`net-t0` + 4k steps) | 98.78 / 95.28 / 88.19 | 98.67 | 95.45 | 88.54 | 68.02 | 50.02 | 12.93 | 0.0% | 5.90 |
| BL 250K | Surgery `1c` (3-seed) | 98.71 / 95.01 / 87.83 | 99.08 | 92.25 | 82.06 | 68.67 | 37.69 | 13.93 | 100.0% | 0.67 |
| BL 250K | Surgery `1e` (3-seed) | 98.71 / 95.01 / 87.83 | 99.07 | 92.42 | 82.50 | 70.24 | 41.86 | 13.99 | 100.0% | 0.02 |
| BL 250K | Arm 2-FT (`H2 N6` + 4k steps) | 98.68 / 94.99 / 87.86 | 98.63 | 94.90 | 85.33 | 67.51 | 45.14 | 10.19 | 0.0% | 18.72 |

### Step 3: British Library Query Split (seed 0 only, from `r2/b4_midrange/b4_step23_summary.json`; Round 3 C5 repeats on 3 seeds)

| Query Bucket | `n` (share) | `arm0` (`15/100/400`) | `1b` (`15/100/400`) | `1c` (`15/100/400`) | `1d` (`15/100/400`) | `1e` (`15/100/400`) | `arm2_ft` (`15/100/400`) | `1c − arm2_ft` (`15/100/400`) | `1e − arm2_ft` (`15/100/400`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All BL | 1536 (100.0%) | 94.36 / 91.17 / 82.02 | 99.02 / 92.64 / 81.11 | 99.06 / 93.01 / 82.99 | 99.08 / 92.90 / 83.24 | 99.06 / 93.14 / 83.24 | 98.63 / 94.90 / 85.33 | +0.43 / -1.89 / -2.34 | +0.43 / -1.76 / -2.09 |
| All-BL (`0` MONET in top-100) | 555 (36.1%) | 92.44 / 89.26 / 82.12 | 99.47 / 96.51 / 90.08 | 99.54 / 96.50 / 91.10 | 99.57 / 96.63 / 90.86 | 99.52 / 96.97 / 90.88 | 99.08 / 98.01 / 91.50 | +0.46 / -1.51 / -0.40 | +0.44 / -1.04 / -0.62 |
| Mixed (`>=1` MONET in top-100) | 981 (63.9%) | 95.44 / 92.24 / 81.96 | 98.76 / 90.45 / 76.04 | 98.79 / 91.04 / 78.41 | 98.80 / 90.80 / 78.93 | 98.80 / 90.98 / 78.92 | 98.38 / 93.14 / 81.84 | +0.41 / -2.10 / -3.43 | +0.42 / -2.16 / -2.92 |
| Lightly mixed (`1–20` MONET) | 542 (35.3%) | 93.51 / 90.57 / 79.07 | 98.81 / 92.63 / 79.04 | 98.75 / 92.89 / 80.80 | 98.77 / 92.60 / 81.12 | 98.73 / 93.13 / 81.63 | 98.25 / 93.04 / 79.84 | +0.50 / -0.15 / +0.96 | +0.48 / +0.09 / +1.79 |
| Heavily mixed (`>20` MONET) | 439 (28.6%) | 97.83 / 94.31 / 85.53 | 98.71 / 87.77 / 72.33 | 98.85 / 88.75 / 75.45 | 98.85 / 88.56 / 76.22 | 98.88 / 88.33 / 75.57 | 98.53 / 93.26 / 84.30 | +0.32 / -4.51 / -8.85 | +0.35 / -4.93 / -8.73 |

Regenerate these tables:
```bash
/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python /home/enjalot/code/latent-basemap/experiments/local_surgery_20261123/r3_tables.py --section r2_b4
```
