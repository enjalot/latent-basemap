# S2B: Tier 2B — MONET 19.33M + British Library 250K

**Completed:** 2026-11-23 07:20 UTC.
**Settings:** Frozen Tier 1 settings (`frozen-settings.json`, `sha256: e8bbec83…`, unchanged): `ood_ratio=1.15`, `cos1_pct=1.0`, `min_group_size=30`, `placement_rule=1b`, `spring_weight=1.0`.
**T0:** Existing 19,334,153-row MONET world (`m/hunt-monet` `2^15` and `2^18` centroids + `top15-18`) anchored by the existing `H2 N6` top network (never seen British Library images), `1,933` flat rooms (`target_room_size = 10,000`).
**T1:** `250,000` stratified 19th-century British Library book images (`96,440` embellishments, `89,107` plates, `50,217` medium, `14,236` covers), embedded with `facebook/dinov2-giant` + frozen MONET PCA-768 (`pca_unit_subspace_ret_mean = 0.8103`).

## Master Arm Comparison (Tier 2B)

Scored on `1,536` old MONET queries + `1,536` British Library queries against exact truth over all `19,584,153` rows.

| Arm | Old MONET (15/100/400) | **BL (15/100/400/2k)** | BL B15 | BL-vs-MONET Pur@15 | BL Subset Pur@15 | T0 unmoved | Room disp p95 (rad) | Room ρ | 5-NN kept | BL in new rooms | **BL inside T0 room spheres** | VP 512³ | Tiles rebuilt | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 alone (19.3M) | 98.71 / 95.02 / 87.87 | — | — | — | — | — | — | — | — | — | — | 96.98% | — | — |
| **Arm 0: Frozen append** | 98.71 / 95.03 / 87.90 | 94.36 / 91.17 / 82.02 / 62.41 | 6.56 | 64.19% | 40.22% | 100.0% | 0.00 | 1.0000 | 100.0% | 0.0% | 87.8% | 96.92% | 0.0% | 6 s |
| **Arm 1 (`1b`, FROZEN)** | **98.71 / 95.01 / 87.84** | **99.02 / 92.64 / 81.11 / 68.02** | **13.71** | **90.66%** | **58.14%** | **100.0%** | **0.02** | **1.0000** | **99.6%** | **90.0%** | **14.2%** | 96.84% | **1.13%** | **60 s** |
| *Arm 1 extra (`1a`, no push)* | 98.71 / 95.01 / 87.79 | 99.04 / 92.37 / 80.05 / 66.66 | 13.58 | 90.51% | 57.95% | 100.0% | 0.00 | 1.0000 | 99.9% | 90.0% | **80.5%** | 96.53% | 1.13% | 59 s |
| *Arm 1 extra (`1c`, 15-NN+push)* | 98.71 / 95.01 / 87.83 | 99.06 / 93.01 / 82.99 / 69.91 | 14.00 | 90.77% | 58.54% | 100.0% | 0.88 | 1.0000 | 98.8% | 90.0% | **12.6%** | 96.91% | 1.13% | 60 s |
| **Arm 2: Anchored rebuild** | 98.75 / 94.98 / 87.81 | 98.62 / 94.93 / 85.34 / 67.07 | 10.03 | 78.32% | 51.30% | 0.0% | 10.48 | 0.9314 | 75.9% | 0.6% | 90.9% | 96.92% | 100.0% | 925 s |

## Key findings (Tier 2B)

**Misses against the 2-point target:** On British Library queries, frozen local surgery (`arm1_frozen_1b`) misses the `within 2.0 points of Arm 2` target at `k = 100` (`92.64` vs `94.93`, `−2.29` pts) and `k = 400` (`81.11` vs `85.34`, `−4.23` pts), while beating Arm 2 at `k = 15` (`+0.40` pts), `k = 2,000` (`+0.95` pts), `B15` (`+3.68` pts), and BL-vs-MONET / subset 15-NN purity (`+12.3` / `+6.8` pts). Under `1c` (15-NN T0 mean + sphere push), the `k = 100` miss closes to `−1.92` pts (passing) and `k = 400` narrows to `−2.35` pts.

1. **Does the `1b` push keep British Library rooms from landing inside MONET's book rooms? YES, decisively.**
   - Without the bounding-sphere push (`1a`), the frozen H2 N6 top network projects `82` of `97` BL coarse anchors directly onto MONET's existing illustration/book rooms, leaving **`80.5%`** of BL images inside existing MONET room spheres.
   - Turning on `1b`'s `1.2×` sphere push reduces sphere overlap **`5.7×`** to **`14.2%`** (and `1c` reduces it to **`12.6%`**), while simultaneously improving BL `wide@400` (`+1.06` pts), `wide@2,000` (`+1.36` pts), and `512³` voxel purity (`96.84%` vs `96.53%`).
2. **Local surgery beats Arm 2 (full anchored rebuild) on near-range detail and domain purity:**
   - BL `wide@15` (`99.02` vs `98.62`, `+0.40`), `B15` (`13.71` vs `10.03`, `+3.68`), BL-vs-MONET purity@15 (`90.66%` vs `78.32%`, `+12.34 pts`), and BL subset purity@15 (`58.14%` vs `51.30%`, `+6.84 pts`).
   - Arm 2 holds a lead at `k=100` (`94.93` vs `92.64`) and `k=400` (`85.34` vs `81.11`, narrowed to `82.99` under `1c`) because refitted centroids blend BL seamlessly across MONET's illustration frontier—at the cost of moving 100% of old rows (`10.48` radii p95 room shift, `ρ = 0.9314`, `15.4×` wall time).
3. **Near-zero collateral damage to the 19.33M MONET world:**
   - `100.0%` of T0 rows unmoved; `100.0%` (`1,933/1,933`) of T0 rooms untouched; `room_disp_p95 = 0.018` radii; `ρ = 1.0000`; `99.6%` 5-NN room preservation; old MONET `wide@15/100/400` within `0.03` pts of T0 alone.
- **Two-pass recruitment extra (`arm1_extra_recruit_1b`) *(Revised 2026-11-24)*:** Recruiting all `224,900` BL rows captured by pass-1 novel centroids (`kf: 3,111 → 3,514`) gives `99.10 / 91.53 / 80.83 / 67.82`, `B15 = 14.4` (`+0.7`), BL-vs-MONET purity `89.26%`, subset purity `57.79%`, `in_new = 89.3%`, `in_sph = 14.7%`, `disp_p95 = 0.21` rad. It sharpens `k = 15` (`+0.08`) and `B15` (`+0.69`), while softening `k = 100` (`−1.11`) and `k = 400` (`−0.28`). Because pass 1 already flagged `85.3%` of BL, unconditional pass-2 recruitment does not improve on the frozen single-pass recipe for BL. Note that the proposed `> 100 rows per new fine centroid` trigger separating RxRx1 from T1/BL/RxRx3 was chosen after seeing these four datasets and is unconfirmed until Round 2 Part B5.

