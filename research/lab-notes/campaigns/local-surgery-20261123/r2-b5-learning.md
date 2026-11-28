# Local Surgery Round 2 — B5: Pre-Registered Test of the Two-Pass Rule

Date: 2026-11-24
Plan: `latent-labs/guides/plan-local-surgery-round2-20261124.md` (Part B5)
Code: `~/code/latent-basemap/experiments/local_surgery_20261123/r2_b4b5_seeds.py` (Step 1), `~/code/latent-basemap/experiments/local_surgery_20261123/r2_b5_fresh_datasets.py` (Step 2)
Artifacts: `gsv:/data2/latent-basemap-research/local-surgery-20261123/r2/b4b5_seeds/all_seeds_summary.json`, `gsv:/data2/latent-basemap-research/local-surgery-20261123/r2/b5_fresh/b5_fresh_summary.json`

## Summary (with misses and caveats)

Pre-registered rule (fixed in the plan before Step 2 ran, never adjusted): **run a second pass (refit the new centroids on every arriving row that prefers them) if and only if the first pass leaves more than `100` rows per new fine centroid (`rows_per_new_fine > 100.0`).**

- **Line on fresh datasets (`within 0.5 pt of the better version at 15 and 100 neighbors`, 3 seeds each) — Revised 2026-11-24 (round 3):** The rule chose `1-pass` on all three fresh datasets (`prelinger`, `bl_covers_disjoint`, `bl_plates_disjoint`) and `1-pass` was fine (`<= 0.22` pt from the higher score); **the second-pass branch (`> 100` rows/centroid) was not exercised on any fresh dataset**, so B5 did not test the trigger out of sample (deferred to Round 3 C3 & C6). Every dataset's prediction was written to `prediction.json` with a UTC timestamp strictly before pass 2 ran:
  - **`prelinger`** (`23,125` archival film frames, `/data/moments/frames`): pass-1 `rpc = 70.59` → predicted **`1-pass`** → `1-pass` scores `98.18 / 86.84` vs `2-pass` `98.40 / 85.74` (gap vs better version: **`−0.22` at 15, `0.00` at 100**; `1-pass` beats `2-pass` by `+1.10` at 100). **PASS.**
  - **`bl_covers_disjoint`** (`47,312` British Library covers, 100% disjoint from Round 1's `bl250k`): pass-1 `rpc = 77.46` → predicted **`1-pass`** → `1-pass` scores `99.61 / 97.46` vs `2-pass` `99.64 / 97.06` (gap vs better version: **`−0.04` at 15, `0.00` at 100**). **PASS.**
  - **`bl_plates_disjoint`** (`50,000` British Library plates, seed 0, 100% disjoint from Round 1's `bl250k`): pass-1 `rpc = 71.79` → predicted **`1-pass`** → `1-pass` scores `99.21 / 92.90` vs `2-pass` `99.30 / 92.97` (gap vs better version: **`−0.09` at 15, `−0.07` at 100**). **PASS.**
- **Two plain caveats / misses to keep front and center:**
  1. **Unexercised upper branch on fresh data.** All three usable on-disk fresh datasets landed in `rpc = 70.6–77.5` (below `100`), so Step 2 tests only the `<= 100 → 1-pass` side of the rule on fresh data. No fresh on-disk dataset crossed `> 100` to trigger the `2-pass` branch out of sample.
  2. **RxRx3 trade-off persists across all 3 seeds (Step 1).** On Round 1's RxRx3 (`rpc = 116.21 > 100`), the rule picks `2-pass`, which gains `+2.88` at 15 (`93.56 → 96.44`) **but loses `−2.82` at 100 (`90.42 → 87.60`)** — a real, seed-consistent miss at 100 neighbors (seed spread `±0.40`). Only RxRx1 (`rpc = 205.26`, 3 seeds) gains strongly on both metrics (`+7.01` at 15, `+3.39` at 100, `cell_type` purity `79.81% → 89.32%`).

Following the plan, no replacement threshold is proposed from these data.

## Step 1 — Three-Seed Check on Round 1 External Tiers

All runs use Round 1's frozen settings (`1b`, 3 centroid/placement seeds `s0, s1, s2`) on the 19.33M DINOv2 map. Numbers are 3-seed means `(min–max)`.

| Dataset (Round 1) | Pass-1 `rows / new fine` | Rule predicts | Pass | New `W@15` | New `W@100` | New `W@400` | New `W@2000` | `B15` | Label purity@15 | Better version (`15` / `100`) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Tier 1 withheld MONET | `75.63` (`75.5–75.8`) | `1-pass` | `1-pass` | `98.52` | `94.12` | `86.07` | `74.54` | `12.80` | `95.62%` | Tie in R1 (`1-pass` within `0.15`) |
| British Library 250K | `72.49` (`72.2–72.9`) | `1-pass` | `1-pass` | `99.07` (`99.00–99.19`) | `91.70` (`91.55–91.96`) | `79.90` | `66.94` | `13.79` | `90.57%` | Tie (`+0.06` / `−0.04`) |
| British Library 250K | — | — | `2-pass` | `99.13` (`99.08–99.22`) | `91.66` (`91.40–91.81`) | `80.81` | `67.05` | `14.60` | `90.20%` | — |
| **RxRx1 125.5K** | **`205.26`** (`204.3–206.9`) | **`2-pass`** | `1-pass` | `91.39` (`91.29–91.45`) | `89.07` (`88.84–89.29`) | `81.34` | `68.70` | `3.57` | `79.81%` (cell) | **`2-pass` / `2-pass`** (`+7.01` / `+3.39`) |
| **RxRx1 125.5K** | — | — | **`2-pass`** | **`98.40`** (`98.19–98.52`) | **`92.46`** (`92.30–92.78`) | `82.70` | `73.09` | `6.77` | **`89.32%`** (cell) | — |
| **RxRx3-core 222.6K** | **`116.21`** (`115.5–117.0`) | **`2-pass`** | `1-pass` | `93.56` (`93.43–93.70`) | **`90.42`** (`90.30–90.57`) | **`74.03`** | `61.42` | `3.55` | `100.00%` | **Split: `2-pass` (`+2.88`) / `1-pass` (`+2.82`)** |
| **RxRx3-core 222.6K** | — | — | `2-pass` | **`96.44`** (`96.26–96.68`) | `87.60` (`87.24–88.05`) | `72.93` | `63.05` | `4.79` | `100.00%` | **Rule misses `100` by `−2.82` pts** |

Seed spread is small (`±0.11–0.40` pts across all 3 seeds), so both the RxRx1 rescue (`+7.01/+3.39`) and the RxRx3 split (`+2.88/−2.82`) are real, not seed noise.

## Step 2 — Pre-Registered Test on Three Fresh Datasets (Zero Downloads)

Three fresh image sets already on `gsv` were embedded with the cached DINOv2 ViT-g encoder and projected with MONET's frozen 768-d PCA (`r2_b5_fresh_datasets.py`, `1,846.5 s` total wall):

1. **`prelinger`** (`23,125` archival film frames from `/data/moments/frames/`, `pca_unit_subspace_ret_mean = 0.834`, raw flag rate `99.39%`, `81.2%` recruited into new rooms). Completely unseen visual domain (20th-century educational/industrial film frames).
2. **`bl_covers_disjoint`** (`47,312` British Library book covers, 100% disjoint from Round 1's `bl250k`, `pca_unit_subspace_ret_mean = 0.671`, raw flag rate `97.55%`, `97.0%` recruited into new rooms). Single sub-collection.
3. **`bl_plates_disjoint`** (`50,000` British Library plates, seed-0 sample, 100% disjoint from Round 1's `bl250k`, `pca_unit_subspace_ret_mean = 0.841`, raw flag rate `97.61%`, `75.1%` recruited into new rooms). Single sub-collection.

For every dataset, `prediction.json` was written to disk **before** running any pass-2 fit:

| Fresh dataset (`n`) | `prediction.json` UTC (before pass 2) | Pass-1 `rpc` (3 seeds) | Rule predicts | Pass-1 `W@15 / W@100 / W@400` | Pass-2 `W@15 / W@100 / W@400` | Arm 0 `W@15 / W@100` | Chosen gap vs better (`15` / `100`) | `<= 0.5 pt` line |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `prelinger` (`23,125`) | `17:26:44Z` | `70.59` (`69.6–72.1`) | **`1-pass`** | **`98.18 / 86.84 / 66.39`** | `98.40 / 85.74 / 63.49` | `96.55 / 89.57` | `−0.22 / 0.00` | **PASS** |
| `bl_covers_disjoint` (`47,312`) | `17:34:10Z` | `77.46` (`76.4–78.4`) | **`1-pass`** | **`99.61 / 97.46 / 93.96`** | `99.64 / 97.06 / 93.63` | `96.38 / 94.27` | `−0.04 / 0.00` | **PASS** |
| `bl_plates_disjoint` (`50,000`) | `17:41:41Z` | `71.79` (`70.1–73.7`) | **`1-pass`** | **`99.21 / 92.90 / 82.59`** | `99.30 / 92.97 / 82.62` | `97.53 / 93.76` | `−0.09 / −0.07` | **PASS** |

Old-row stability held at `100.0%` unmoved (`disp_p95 = 0.000`, `old W@15 = 98.70–98.72`, `room_disp_p95 <= 0.003` rad, `room_nn5_kept >= 99.84%`) across all 18 runs (`3 datasets × 2 passes × 3 seeds`).

### Summary Across All Seven Datasets (`rows_per_new_fine` vs Better Version)

| Dataset | Source | Pass-1 `rows / new fine` | Rule (`> 100`) | Better at `W@15` | Better at `W@100` | Delta (`2p − 1p`, `15` / `100`) |
| --- | --- | ---: | --- | --- | --- | ---: |
| `prelinger` | Fresh (B5) | `70.59` | `1-pass` | `2-pass` (`+0.22`) | **`1-pass` (`+1.10`)** | `+0.22 / −1.10` |
| `bl_plates_disjoint` | Fresh (B5) | `71.79` | `1-pass` | Tie (`+0.09`) | Tie (`+0.07`) | `+0.09 / +0.07` |
| `bl250k` (mixed) | Round 1 | `72.49` | `1-pass` | Tie (`+0.06`) | Tie (`−0.04`) | `+0.06 / −0.04` |
| Tier 1 withheld | Round 1 | `75.63` | `1-pass` | Tie (`−0.15`) | Tie (`−0.10`) | `−0.15 / −0.10` |
| `bl_covers_disjoint` | Fresh (B5) | `77.46` | `1-pass` | Tie (`+0.04`) | **`1-pass` (`+0.40`)** | `+0.04 / −0.40` |
| `rxrx3-core` | Round 1 | `116.21` | `2-pass` | **`2-pass` (`+2.88`)** | **`1-pass` (`+2.82`)** | `+2.88 / −2.82` |
| `rxrx1` | Round 1 | `205.26` | `2-pass` | **`2-pass` (`+7.01`)** | **`2-pass` (`+3.39`)** | `+7.01 / +3.39` |

## Takeaway

1. When pass-1 leaves `<= 100` rows per new fine centroid (all five datasets in `70.6–77.5`, including all three fresh datasets), `1-pass` is consistently as good as or better than `2-pass` — and notably better at `W@100` on `prelinger` (`+1.10`) and `bl_covers_disjoint` (`+0.40`), where `2-pass` slightly over-splits the coarse anchor budget.
2. When pass-1 heavily overloads new fine centroids (`RxRx1`, `205.3` rows/centroid — caused by low raw flag rate `27%` followed by `99.9%` post-append recruitment), `2-pass` is essential (`+7.01/+3.39`).
3. Between those regimes (`RxRx3`, `116.2` rows/centroid), `2-pass` trades `+2.88` at 15 for `−2.82` at 100, and because no fresh on-disk dataset crossed `100` rows/centroid, the `> 100` threshold's upper branch remains unconfirmed out of sample. Keep `1-pass` as the default recipe and treat `2-pass` as an explicit heavy-recruitment fallback when pass-1 leaves severe centroid overload (`> 100` rows/centroid), noting the RxRx3 `W@100` trade-off.
