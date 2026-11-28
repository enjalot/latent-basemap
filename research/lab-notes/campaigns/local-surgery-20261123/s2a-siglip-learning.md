# S2A Learning Page: Tier 2A — SigLIP 2 Pilot (2.01M MONET + 1.08M British Library, 1,152-d, No PCA)

**Completed:** 2026-11-24 01:59 UTC  
**Script:** `~/code/latent-basemap/experiments/local_surgery_20261123/s2a_siglip.py`  
**Outputs:** `/data2/latent-basemap-research/local-surgery-20261123/t2a/tier_summary.json`  
**Settings:** Frozen Tier 1 settings (`frozen-settings.json`, `sha256: e8bbec83…`, unchanged): `ood_ratio=1.15`, `cos1_pct=1.0`, `min_group_size=30`, `placement_rule=1b`, `spring_weight=1.0`.  
**Encoder & Space:** `google/siglip2-so400m-patch16-256`, native 1,152-d L2-normalized (no PCA). Compatibility verified in S0.  
**T0:** `2,008,321` MONET SigLIP 2 vectors (`2^12 = 4,096` coarse centroids, `2^15 = 32,768` fine centroids, `402` rooms at target `5,000` rows/room, small top network `t2a-net0` trained on T0's `4,096` centroids for `50,000` updates in `5.47 GPU-min`).  
**T1:** `1,080,814` British Library SigLIP 2 vectors (`+53.8%` corpus growth, all outside domain).  
**Cost:** `689 s` total script wall (`7.18 GPU-min` including T0 build + `t2a-net0` + exact truth + Arms 0/1/2); Arm 1 surgery itself took **`~71 s` wall (`~32 s` GPU)** vs Arm 2 **`~146 s` wall (`~45 s` GPU)**.

---

## 1. Master Arm Comparison (Tier 2A — SigLIP 2)

Scored on `1,536` old MONET + `1,536` British Library queries against exact 1,152-d cosine truth over all `3,089,135` rows.

| Arm | Old MONET (15 / 100 / 400) | Old B15 | **BL 1.08M (15 / 100 / 400 / 2k / 10k)** | **BL B15** | BL-vs-MONET Pur@15 | **BL Subset Pur@15** | T0 Unmoved | Room Disp p95 (rad) | Room ρ | 5-NN Kept | BL in New Rooms | VP 512³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 alone (2.01M) | 87.58 / 73.76 / 51.43 | 16.36 | — | — | — | — | — | — | — | — | — | — |
| **Arm 0: Frozen append** | 90.26 / 77.85 / 57.32 | 16.29 | 23.65 / 21.20 / 18.14 / 13.07 / 7.26 | 1.67 | 98.59% | 56.82% | 100.0% | 0.000 | 1.0000 | 100.0% | 0.0% | 99.94% |
| **Arm 1 (`1b`, FROZEN)** | **90.75 / 78.51 / 57.97** | **16.35** | **75.87 / 62.05 / 36.45 / 23.07 / 9.02** | **10.87** | **100.00%** | **72.86%** | **100.0%** | **0.001** | **1.0000** | **100.0%** | **99.99%** | **99.42%** |
| **Arm 2: Anchored rebuild** | 89.42 / 79.63 / 57.48 | 14.58 | 70.38 / 65.07 / 44.52 / 25.20 / 8.47 | 7.19 | 99.96% | 71.20% | 0.0% | 8.404 | 0.9600 | 53.7% | 98.28% | 99.06% |

*Far-flung rows (`>30` units) are `0.00%` in every arm and group (`far_p95 = 0.405` for BL in Arm 1, `2.255` for old MONET).*

---

## 2. Plain Summary of Misses Against the 2-Point Target

Against the plan's target (`new novel rows within 2.0 points of Arm 2 at 15, 100 and 400 neighbors`):
- **Tier 2A (SigLIP 2, frozen `1b`):** **beats Arm 2 by `+5.49` pts at `15`** (`75.87` vs `70.38`), **misses at `100` (`62.05` vs `65.07`, `−3.02` pts) and `400` (`36.45` vs `44.52`, `−8.07` pts)**.

---

## 3. Key Findings (Second Encoder Confirmation)

1. **Frozen append collapses much harder in SigLIP 2 than in DINOv2.**
   - In SigLIP 2, British Library separates so sharply from MONET web photos that **`100.0%`** of all `1,080,814` BL vectors cross the frozen `ood_ratio > 1.15` / `cos1 < p01` novelty gate (vs `85.3%` in DINOv2).
   - With no centroids of their own, 1.08M BL rows collapse onto boundary MONET cells under Arm 0, crashing to **`23.65 / 21.20 / 18.14`** (`B15 = 1.67`, `subset purity = 56.82%`).
2. **Frozen Tier 1 settings transfer directly to a completely different encoder (`SigLIP 2`, 1,152-d, no PCA) with zero retuning.**
   - Arm 1 lifts BL by **`+52.22 / +40.85 / +18.31` pts** over Arm 0 (`23.65 → 75.87` at `k=15`, `B15: 1.67 → 10.87`, `subset purity: 56.8% → 72.9%`), captures **`99.99%`** of BL into its own new rooms, and leaves **`100.0%`** of old MONET rows unmoved (`disp_p95 = 0.001` radii, `ρ = 1.0000`, `5-NN kept = 100.0%`).
3. **Why Arm 1 beats Arm 2 at `k = 15`, `B15`, `subset purity`, and Old MONET — while trailing at `k = 100, 400`:**
   - Because BL adds `+53.8%` to the 2M corpus, Arm 2's fixed `2^15 = 32,768` fine-centroid budget must be split between MONET and BL, diluting fine resolution for **both** old MONET (`wide@15` drops `−1.33` vs Arm 1, `B15` drops `−1.77`) and BL (`70.38` vs Arm 1's `75.87`, `B15` `7.19` vs `10.87`). Arm 1 appends `16,888` candidate (`14,368` kept) fine centroids for BL while keeping all `32,768` MONET centroids intact.
   - Conversely, at `k = 100` (`−3.02`) and `k = 400` (`−8.07`), Arm 1 chains BL under `449` coarse anchors projected through `t2a-net0` (which never saw BL), whereas Arm 2 refits all `4,096` coarse centroids jointly across MONET + BL.
4. **Incident Note:** The first S2A run on 2026-11-23 hung at 08:21 UTC because `_emeans_worker.py` performed an in-place `x /= ...` on the read-only float32 memmap `MONET_SIGLIP`, silently killing its reader thread while the main thread blocked on `q.get()`. Fixed on 2026-11-24 by using copy division (`x = x / ...`) and propagating reader exceptions cleanly; the rerun completed end-to-end in `11.5 min` with zero errors.
