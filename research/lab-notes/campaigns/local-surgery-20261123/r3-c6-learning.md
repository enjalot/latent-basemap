# Local Surgery Round 3 — C6: Unseen Holdouts (Alone) and Seven-Domain Arrivals in Sequence

Date: 2026-11-25
Plan: `latent-labs/guides/plan-local-surgery-round3-20261124.md` (Part C6)
Code: `~/code/latent-basemap/experiments/local_surgery_20261123/r3_c6_prepare_holdouts.py`, `~/code/latent-basemap/experiments/local_surgery_20261123/r3_c6_holdouts_and_sequence.py`
Frozen recipe: `gsv:/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-r3.json` (`sha256: 1c1ec7a854a647348ec11b7951beaaa2fbe406f8b629d9a68931064106cabd2a`, frozen after C1–C4 before touching any holdout)
Artifacts: `gsv:/data2/latent-basemap-research/local-surgery-20261123/r3/holdouts/holdouts_prep_summary.json`, `gsv:/data2/latent-basemap-research/local-surgery-20261123/r3/c6_holdouts/{c6_summary,sequence_forward,sequence_reverse}.json`, `r3/c6_holdouts/forward_end_state/`
Wall time: `3,600.8 s` (`60.0 min` for all 3 holdouts alone + both 7-domain sequences; plus `~35 min` prior download/WebP/DINOv2 embedding of `322,155` holdout images; `34.87 GB` raw archives verified and deleted, `3.1 GiB` WebPs retained).

## Decision & Summary (with misses & failure mechanism stated plainly)

- **Three public holdout datasets (touched ONCE after freezing `frozen-settings-r3.json`):**
  1. `nct_crc` — `NCT-CRC-HE-100K` (`100,000` colorectal H&E histopathology patches, 9 tissue classes, `10.37 GB` raw, **CC BY 4.0**). DINOv2 separates tissue classes strongly (`95.9%` 15-NN purity in 1536-d, `95.5%` in frozen PCA-768 vs `11.4%` chance) despite low frozen PCA unit retention (`0.5466`).
  2. `gz2` — `Galaxy Zoo 2` (`166,850` SDSS telescope galaxy images, 7 morphology classes, `2.27 GB` raw, **CC BY-NC-SA 4.0** — non-commercial, kept strictly on this machine/LAN). DINOv2 15-NN morphology purity is `59.7%` / `59.9%` vs `32.9%` chance (`0.7880` PCA retention).
  3. `nih_cxr` — `NIH ChestX-ray14` (`55,305` frontal chest X-rays from first 45/73 train shards, 15 pathology classes + View Position, `22.24 GB` raw, **Public Domain**). DINOv2 separates View Position strongly (`95.6%` / `95.2%`) but separates pathology labels only modestly (`39.1%` / `39.3%` vs `32.2%` chance; `0.7438` PCA retention).
- **Part 1 — Each holdout alone onto 19.33M MONET (`<= 2.0 pt` of `arm2_ft` at 15; existing rows `<= 0.5 pt`; `100%` existing rows unmoved):**
  - **Baseline check:** Frozen append (`arm0`) fails badly on all three unseen holdouts (`68.84`, `52.50`, `52.49` at `W@15`), so the line can fail easily.
  - **`gz2` — MET all lines:** `r3_recipe` (`1c`, `rpc1 = 77.3`, `C3` did not fire) scored **`96.60 / 90.22 / 73.82 / 62.45`** (`+0.97` above `arm2_ft` `95.63` at 15, `+8.68` at 400, `+16.44` at 2,000, `+1.7%` on morphology purity; `old = 98.71 / 95.01`, `100.0%` T0 unmoved, `disp_p95 = 0.00`). **Mid-range miss noted plainly:** `r3_recipe` trailed `arm2_ft` by `−3.49` pts at `W@100` (`90.22` vs `93.71`); `99.9%` (`1,534/1,536`) of GZ2 queries are pure `all_new_true100`, so this `W@100` gap is internal to GZ2 rather than mixed-query stretch.
  - **`nih_cxr` — MET all lines:** Raw flag rate was only `4.07%` (`k_nf_pass1 = 27`, `pass1_rpc = 1,547.8`), so **`C3` `top_up` fired** (`+105` children -> `132` centroids, `99.97%` of X-rays recruited) and reached **`89.04 / 88.18 / 85.73 / 76.82`**, beating `arm2_ft` (`83.64 / 83.29 / 81.91`) by **`+5.40 / +4.89 / +3.82` pts** (`100.0%` T0 unmoved, `disp_p95 = 0.00`).
  - **`nct_crc` — LARGE MISS ALONE (`−27.39` pts vs `arm2_ft` at 15):** Raw flag rate was only `5.69%` (`k_nf_pass1 = 70`, `k_nc = 4`, `pass1_rpc = 432.5`). Even after `C3` `top_up` fired (`+214` children -> `284` centroids), **`35.0%` of `nct_crc` patches stayed trapped on MONET centroids** (`new_centroid_share = 0.650`) and `r3_recipe` scored **`68.58 / 72.64 / 72.16`** (`P@15 = 51.0%`) vs `arm2_ft` **`95.97 / 95.55 / 93.45`** (`P@15 = 81.2%`) — failing the 2-pt line by `27.39` pts! (`100.0%` T0 unmoved and `old` unchanged at `98.71 / 95.01` were met; `99.8%` of queries were pure `all_new_true100`, so this is a **novelty-detection / pass-1 under-flagging failure**, not mixed-query stretch.)
- **Part 2 — Seven-dataset sequence (`bl250k`, `rxrx1`, `nct_crc`, `rxrx3`, `prelinger`, `gz2`, `nih_cxr`) in Forward AND Reverse order:**
  - **Sequence non-interference line (`<= 1.0 pt` loss for any earlier arrival at 15 or 100) — MET in BOTH orders with wide margin:**
    - **Forward:** worst drop of any earlier arrival across all subsequent arrivals was **`−0.04` pt at 15** and **`−0.08` pt at 100**; MONET ended at `98.78 / 95.15 / 88.12`, `100.0%` MONET rows unmoved, `disp_p95 = 0.335` radii.
    - **Reverse:** worst drop was **`−0.06` pt at 15** and **`−0.13` pt at 100**; MONET ended at `98.78 / 95.15 / 88.12`, `100.0%` MONET rows unmoved, `disp_p95 = 0.768` radii.
  - **Order dependence & root cause of the `nct_crc` / `rxrx1` surprise (major finding):**
    - Relative pairwise 3D distances among the 7 arriving regions agreed strongly between Forward and Reverse (**Spearman `ρ = 0.9416`** across `21` pairs), and mean nearest-5 MONET room Jaccard was **`0.649`** (`1.000` on `gz2` and `nih_cxr`, `0.667` on `bl250k`/`nct_crc`/`rxrx3`, `0.429` on `rxrx1`, `0.111` on small `prelinger`).
    - **Critical vulnerability exposed by order comparison:** `nct_crc` jumped from **`68.58` alone** to **`99.19 / 97.22 / 92.77` in Forward** (step 3) and **`99.06 / 97.29 / 92.19` in Reverse** (step 5)! Conversely, `rxrx1` dropped from **`97.77` in Reverse** (step 6) to **`85.66` in Forward** (step 2, right after `bl250k`)!
    - **Exact mechanism:** The novelty test `ood_ratio = d(x, c_0) / r(c_0)` divides by the local centroid radius $r(c_0)$ of the nearest existing centroid. Alone on MONET, `nct_crc` landed near sparse MONET outlier centroids with large $r(c_0)$ (`raw_flag_rate = 5.69%`), starving pass 1 (`k_nf = 70`). Once a dense microscopy domain (`rxrx1` or `rxrx3`, with tiny $r(c_0)$) was already on the map, `nct_crc`'s nearest centroids had tiny radii, flipping `raw_flag_rate` from `5.69%` to **`99.25%` / `98.93%`** (`k_nf = 1,276`, `W@15 = 99.19`). The mirror happened to `rxrx1`: arriving right after `bl250k` dropped `rxrx1`'s raw flag rate to `6.34%` (`rpc1 = 861`, `W@15 = 85.66`), whereas arriving after `rxrx3`/`nct_crc` pushed it to `99.82%` (`W@15 = 97.77`). Fixing this order-sensitive novelty flagging (e.g., density-independent flagging or an adaptive pass-1 floor) is the single clearest open problem left after Round 3.

---

## Tables (generated by `r3_tables.py --section c6`)

### Holdout Dataset Provenance, PCA Retention, and DINOv2 Label Purity (from `r3/holdouts/holdouts_prep_summary.json`)

| Holdout | Images | Classes | Licence | Raw Download (GB) | PCA Unit Ret / 15-NN Ov | 15-NN Label Purity (`1536d / PCA768 / chance`) |
| --- | ---: | ---: | --- | ---: | :---: | :---: |
| `nct_crc` | 100,000 | 9 | CC BY 4.0 | 10.37 | 0.5466 / 0.8553 | 95.9% / 95.5% / 11.4% |
| `gz2` | 166,850 | 7 | CC BY-NC-SA 4.0 | 2.27 | 0.7880 / 0.8134 | 59.7% / 59.9% / 32.9% |
| `nih_cxr` | 55,305 | 15 | NIH Clinical Center Public Domain | 22.24 | 0.7438 / 0.8039 | 39.1% / 39.3% / 32.2% |

### Part 1: Each Holdout Alone Onto 19.33M MONET (`arm0`, Frozen R3 Recipe 3-seed mean, `arm2_ft`)

| Holdout | Arm | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Label `P@15` | Old `W@15 / 100` | T0 Unmoved / `disp_p95` | `radial_rank` / `open_sky` | Pass-1 `rpc` (`C3`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `nct_crc` | `arm0` | 68.84 | 68.12 | 66.34 | 60.91 | 46.8% | 98.71 / 95.01 | 100.0% / 0.00 | — | — |
| `nct_crc` | **`r3_recipe`** | 68.58 | 72.64 | 72.16 | 68.85 | 51.0% | 98.71 / 95.01 | 100.0% / 0.00 | 30.6 / 0.733 | 432.5 (`yes`) |
| `nct_crc` | `arm2_ft` | 95.97 | 95.55 | 93.45 | 85.90 | 81.2% | 98.74 / 94.86 | 0.0% / 17.82 | 31.9 / 0.795 | — |
| `gz2` | `arm0` | 52.50 | 49.89 | 45.79 | 38.96 | 41.9% | 98.71 / 95.01 | 100.0% / 0.00 | — | — |
| `gz2` | **`r3_recipe`** | 96.60 | 90.22 | 73.82 | 62.45 | 53.0% | 98.71 / 95.01 | 100.0% / 0.00 | 39.6 / 0.738 | 77.3 (`no`) |
| `gz2` | `arm2_ft` | 95.63 | 93.71 | 65.14 | 46.01 | 51.3% | 98.75 / 94.72 | 0.0% / 19.67 | 30.9 / 0.758 | — |
| `nih_cxr` | `arm0` | 52.49 | 52.28 | 50.83 | 46.96 | 33.3% | 98.71 / 94.99 | 100.0% / 0.00 | — | — |
| `nih_cxr` | **`r3_recipe`** | 89.04 | 88.18 | 85.73 | 76.82 | 35.1% | 98.71 / 94.99 | 100.0% / 0.00 | 40.9 / 0.777 | 1547.8 (`yes`) |
| `nih_cxr` | `arm2_ft` | 83.64 | 83.29 | 81.91 | 76.86 | 34.7% | 98.81 / 94.93 | 0.0% / 20.41 | 52.5 / 0.789 | — |

### Part 2: Seven-Dataset Sequence Stability — Forward vs Reverse Order (`r3/c6_holdouts/c6_summary.json`)

| Order | Dataset | Step | On-Arrival `W@15 / 100 / 400` | End `W@15 / 100 / 400` | Worst Drop `W@15 / W@100` | End `disp_p95` | Fwd↔Rev MONET `NN5` Jaccard |
| :---: | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Forward | `bl250k` | 1 | 98.78 / 94.50 / 81.45 | 98.81 / 94.67 / 81.83 | +0.00 / +0.00 | 0.335 | 0.667 |
| Forward | `rxrx1` | 2 | 85.66 / 87.87 / 83.46 | 86.13 / 88.29 / 83.76 | +0.00 / +0.00 | 0.335 | 0.429 |
| Forward | `nct_crc` | 3 | 99.19 / 97.22 / 92.77 | 99.16 / 97.17 / 92.62 | -0.04 / -0.08 | 0.335 | 0.667 |
| Forward | `rxrx3` | 4 | 95.38 / 88.43 / 71.94 | 95.36 / 88.46 / 71.99 | -0.03 / +0.00 | 0.335 | 0.667 |
| Forward | `prelinger` | 5 | 97.98 / 88.68 / 70.14 | 97.97 / 88.68 / 70.22 | -0.01 / +0.00 | 0.335 | 0.111 |
| Forward | `gz2` | 6 | 96.30 / 90.00 / 73.97 | 96.30 / 90.02 / 74.03 | +0.00 / +0.00 | 0.335 | 1.000 |
| Forward | `nih_cxr` | 7 | 90.00 / 88.34 / 85.75 | 90.00 / 88.34 / 85.75 | +0.00 / +0.00 | 0.335 | 1.000 |
| Reverse | `nih_cxr` | 1 | 87.47 / 86.14 / 83.82 | 88.52 / 87.19 / 84.90 | +0.00 / +0.00 | 0.768 | 1.000 |
| Reverse | `gz2` | 2 | 96.42 / 90.00 / 74.19 | 96.58 / 90.32 / 74.91 | +0.00 / +0.00 | 0.768 | 1.000 |
| Reverse | `prelinger` | 3 | 98.03 / 89.08 / 69.70 | 98.05 / 89.12 / 69.81 | +0.00 / +0.00 | 0.768 | 0.111 |
| Reverse | `rxrx3` | 4 | 93.16 / 89.04 / 76.47 | 93.48 / 89.30 / 76.85 | +0.00 / +0.00 | 0.768 | 0.667 |
| Reverse | `nct_crc` | 5 | 99.06 / 97.29 / 92.19 | 99.03 / 97.19 / 91.91 | -0.06 / -0.13 | 0.768 | 0.667 |
| Reverse | `rxrx1` | 6 | 97.77 / 93.00 / 83.48 | 97.79 / 93.09 / 83.70 | +0.00 / +0.00 | 0.768 | 0.429 |
| Reverse | `bl250k` | 7 | 98.95 / 94.04 / 82.36 | 98.95 / 94.04 / 82.36 | +0.00 / +0.00 | 0.768 | 0.667 |

---

Regenerate these tables:
```bash
/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python /home/enjalot/code/latent-basemap/experiments/local_surgery_20261123/r3_tables.py --section c6
```
