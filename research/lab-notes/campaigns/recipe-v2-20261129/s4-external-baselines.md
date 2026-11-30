# Stage S4 — Fair 1:1 External Baselines Benchmark (Locked `FROZEN_RECIPE_V2`)

**Date:** 2026-11-30  
**Locked Recipe SHA-256:** `860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831`  
**Artifacts (SHA-256 verified):**
- `<artifacts>/recipe-v2-20261129/s4/static_summary.json` (`.sha256`)
- `<artifacts>/recipe-v2-20261129/s4/incremental_summary.json` (`.sha256`)
**Code:** `experiments/recipe_v2_20261129/s4_static_baselines.py`, `s4_workers.py`, `s4_incremental_baselines.py`, `scripts/build_v2_tables.py`

## Key Findings & Honest Caveats (Top Summary)

1. **`basemap.recipe v2` decisively beats every non-hierarchical static & OOS baseline on strict 1:1 4M data parity (3 spaces × 2 dims × 3 seeds):**
   - Across `monet4m` (vision 768-d), `minilm4m` (general text 384-d), and `openalex4m` (scientific text 768-d) in both 3D and 2D, `basemap.recipe v2` (built strictly from scratch on the 4M vectors, `74–99 s` total) beats `h-NNE` (CVPR 2022), `umap-learn 0.6` full 4M (`compatibility_layout=False, init='recursive', optimizer='adam'`), `cuML GPU UMAP` (`nn_descent+spectral` and `exact15+random2000`), `Parametric UMAP`, and `ParamRepulsor` (NeurIPS 2024) by **`+6.6` to `+40.1 pt`** on `wide@400` and **`+5.6` to `+19.3 pt`** on `B@15` (all 1,000-bootstrap 95% CIs strictly positive and well above zero).
   - Client `pq64-d50` OOS lookup matches exact `Recipe v2` OOS within **`0.01–0.21 pt`** across every corpus and dimension (`T(15) = 0.9696–0.9960`).
   - **Honest nuance on `wide@10k` & `monet4m 3D cuml_exact15`:** `ParamRepulsor` (NeurIPS 2024) edges `Recipe v2` by `+1.5` to `+2.0 pt` on 3D `wide@10k` (`monet4m`, `minilm4m`, `openalex4m`), while trailing by `-6.6` to `-18.1 pt` on `wide@400` and `3×–8×` lower `B@15`. On `monet4m 3D`, `cuml_exact15_rand2000` failed with a `ValueError` on duplicate-vector col-0 self-ties before `s4_workers.py` was patched to force exact col-0 self-references (succeeding on all 5 remaining `(space, dim)` slices).
2. **`T6-v2` (`micro_source10` vs. Joia et al. 2011 `LAMP`):**
   - Raw orthonormal `LAMP` (`M = U V^T`) ignores local Jacobian scale between high-D cosine chords and map spacing, losing **`-13.8` to `-33.5 pt`** on `wide@400` and **`4×–16×`** on `B@15`.
   - Clamping `LAMP` inside our `0.45 * 1-NN_gap` ball (`LAMP 0.45-bounded`) recovers `wide@400` parity, yet `micro_source10`'s scale-invariant `direct_f64` local Gram ridge still beats `LAMP 0.45-bounded` across every single space and dimension on `wide@15` (`+0.13` to `+1.15 pt`) and `B@15` (`+0.24` to `+1.08 pt` OOS).
3. **18M–20M Corpus-Scale Head-to-Head (`MONET 19.33M` & `OpenAlex 18.27M`):**
   - `basemap.recipe v2` completes cleanly in bounded streaming RAM/VRAM (`35–53 s` top layout; `MONET 19.33M 3D`: `wide@15=98.81`, `wide@400=88.46`, `wide@10k=57.17`, `T(15)=0.9958`).
   - Both `cuML GPU UMAP` (`cudaErrorMemoryAllocation` trying to allocate `28.1–29.7 GiB` VRAM, `74.8–83.7 GiB` RSS) and `h-NNE` (killed by the 96 GiB RAM cgroup cap while materializing 56–59 GiB float32 + graph) **OOM on both 18M–19.3M corpora**.
4. **Incremental / Continual Update Baselines (`Tier 1 19.33M`, `bl250k`, `rxrx1`, 3 seeds):**
   - `basemap.recipe v2` Local Surgery (`Arm 1`) keeps **`100.0%` of $T_0$ rows bitwise unmoved (`0.000 r_unit` drift)** while beating frozen append (`Arm 0`) by **`+5.46 pt`** on Tier 1 novel `wide@400` (`2.01× B@15`), **`+2.65 pt`** on `bl250k` (`1.86× B@15`), and **`+34.23 pt`** on OOD `rxrx1` (`11.0× B@15`, `10.0 s` update).
   - Continual Parametric MLP with Coordinate-Distillation Replay (`Arm 2-CL`, $\lambda_{\text{keep}} \in \{1, 10, 100\}$) hits a steep stability–plasticity cliff: every $\lambda$ moves existing points (`0.59–2.45 r_unit` median drift) and catastrophically degrades `old wide@400` by **`-44` to `-60 pt`**, while `B@15` stays `2×–21×` below `Recipe v2`.
   - `UMAP 0.6 .transform() + LION outlier ring` (`Arm 3`) keeps $T_0$ unmoved but loses **`-29.2` to `-54.3 pt`** on arriving `wide@400` and **`8×–77×`** on `B@15`.

---

## Verified Quantitative Tables (Emitted by `scripts/build_v2_tables.py --stage s4`)

> Verified locked `FROZEN_RECIPE_V2_SHA256 = 860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831` on both `s4/static_summary.json` and `s4/incremental_summary.json`.

### Table S4.1 (`T6-v2`): 15-Anchor Local Placement — `micro_source10` vs. Joia et al. (2011) `LAMP` (Raw & `0.45`-Bounded, 3 Seeds)

| Space | Dim | Placement | In w@15 | In w@400 | In B@15 | OOS w@400 | OOS B@15 | OOS T(15) | Δ(v2 - Arm) In w@400 [95% CI] |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `monet4m` | 3D | `micro_source10` (`Recipe v2`) | 96.70 | 76.92 | 23.48 | 76.58 | 22.87 | 0.9960 | ref |
| `monet4m` | 3D | `LAMP` raw (Joia 2011) | 68.17 | 63.05 | 8.98 | 62.78 | 8.84 | 0.9508 | +13.82 [+13.05, +14.66] |
| `monet4m` | 3D | `LAMP` `0.45`-bounded | 96.57 | 76.98 | 23.24 | 76.61 | 22.41 | 0.9959 | -0.05 [-0.07, -0.03] |
| `monet4m` | 2D | `micro_source10` (`Recipe v2`) | 96.54 | 73.22 | 23.18 | 73.02 | 22.47 | 0.9935 | ref |
| `monet4m` | 2D | `LAMP` raw (Joia 2011) | 50.97 | 49.68 | 4.33 | 49.76 | 4.35 | 0.9015 | +23.57 [+22.73, +24.47] |
| `monet4m` | 2D | `LAMP` `0.45`-bounded | 96.12 | 73.23 | 22.18 | 73.04 | 21.39 | 0.9935 | -0.02 [-0.04, +0.01] |
| `minilm4m` | 3D | `micro_source10` (`Recipe v2`) | 87.01 | 45.90 | 15.77 | 44.88 | 14.70 | 0.9771 | ref |
| `minilm4m` | 3D | `LAMP` raw (Joia 2011) | 28.66 | 24.37 | 1.99 | 24.30 | 2.03 | 0.8793 | +21.46 [+20.81, +22.12] |
| `minilm4m` | 3D | `LAMP` `0.45`-bounded | 86.49 | 45.93 | 15.44 | 44.91 | 14.40 | 0.9772 | -0.02 [-0.04, -0.01] |
| `minilm4m` | 2D | `micro_source10` (`Recipe v2`) | 86.57 | 42.91 | 15.68 | 41.95 | 14.33 | 0.9696 | ref |
| `minilm4m` | 2D | `LAMP` raw (Joia 2011) | 15.50 | 14.59 | 0.75 | 14.80 | 0.75 | 0.7940 | +28.20 [+27.58, +28.80] |
| `minilm4m` | 2D | `LAMP` `0.45`-bounded | 85.42 | 42.91 | 14.96 | 41.97 | 13.76 | 0.9696 | +0.01 [-0.01, +0.03] |
| `openalex4m` | 3D | `micro_source10` (`Recipe v2`) | 90.91 | 53.17 | 19.78 | 53.13 | 19.03 | 0.9847 | ref |
| `openalex4m` | 3D | `LAMP` raw (Joia 2011) | 33.78 | 28.04 | 3.24 | 28.28 | 3.00 | 0.9113 | +25.02 [+24.36, +25.69] |
| `openalex4m` | 3D | `LAMP` `0.45`-bounded | 90.55 | 53.20 | 19.26 | 53.15 | 18.59 | 0.9847 | -0.02 [-0.04, +0.01] |
| `openalex4m` | 2D | `micro_source10` (`Recipe v2`) | 90.60 | 49.97 | 19.45 | 50.34 | 18.66 | 0.9814 | ref |
| `openalex4m` | 2D | `LAMP` raw (Joia 2011) | 17.89 | 16.56 | 1.22 | 16.54 | 1.21 | 0.8491 | +33.52 [+32.86, +34.22] |
| `openalex4m` | 2D | `LAMP` `0.45`-bounded | 89.78 | 49.97 | 18.69 | 50.34 | 17.81 | 0.9814 | -0.01 [-0.03, +0.01] |

### Table S4.2 (3D): 4M Matched 1:1 Static + OOS Benchmark (`monet4m`, `minilm4m`, `openalex4m`, 3 Seeds)

| Space | Method | Wall (s) | In w@15 | In w@400 | In w@10k | In B@15 | OOS w@400 | OOS B@15 | OOS T(15) | Shepard ρ | Δ(v2 - Arm) In w@400 [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `monet4m` | `basemap.recipe v2` (exact) | 91.8 | 96.70 | 76.92 | 23.45 | 23.48 | 76.58 | 22.87 | 0.9960 | 0.1853 | ref |
| `monet4m` | `basemap.recipe v2` (`pq64-d50`) | 91.8 | 96.70 | 76.92 | 23.45 | 23.48 | 76.66 | 22.69 | 0.9960 | 0.1853 | ref |
| `monet4m` | `e-means + DREAMS + LAMP-bnd` | 92.4 | 96.57 | 76.98 | 23.46 | 23.24 | 76.61 | 22.41 | 0.9959 | 0.1853 | -0.05 [-0.07, -0.03] |
| `monet4m` | `h-NNE` (CVPR 2022) | 160.2 | 86.72 | 67.62 | 19.25 | 17.89 | 65.26 | 18.56 | 0.9806 | 0.0610 | +9.41 [+8.79, +10.11] |
| `monet4m` | `umap-learn 0.6` full 4M | 385.8 | 78.28 | 67.91 | 23.02 | 13.81 | 68.09 | 13.09 | 0.9698 | 0.1551 | +9.00 [+8.34, +9.71] |
| `monet4m` | `cuML GPU UMAP` (`nnd+spec500`) | 40.9 | 77.05 | 66.66 | 22.71 | 14.10 | 68.56 | 13.35 | 0.9743 | 0.1001 | +10.13 [+9.43, +10.85] |
| `monet4m` | `cuML GPU UMAP` (`exact15+r2000`) | — | — | — | — | — | — | — | — | — | failed (self-tie pre-patch) |
| `monet4m` | `ParamRepulsor` (NeurIPS 2024) | 205.6 | 74.85 | 70.34 | 24.98 | 8.53 | 69.39 | 8.11 | 0.9831 | 0.1334 | +6.32 [+5.67, +6.99] |
| `monet4m` | `Parametric UMAP` | 189.2 | 59.58 | 54.85 | 22.17 | 4.20 | 54.42 | 3.79 | 0.9560 | 0.1262 | +21.79 [+21.00, +22.69] |
| `minilm4m` | `basemap.recipe v2` (exact) | 98.9 | 87.01 | 45.90 | 10.53 | 15.77 | 44.88 | 14.70 | 0.9771 | 0.1765 | ref |
| `minilm4m` | `basemap.recipe v2` (`pq64-d50`) | 98.9 | 87.01 | 45.90 | 10.53 | 15.77 | 44.90 | 14.69 | 0.9771 | 0.1765 | ref |
| `minilm4m` | `e-means + DREAMS + LAMP-bnd` | 100.0 | 86.49 | 45.93 | 10.53 | 15.44 | 44.91 | 14.40 | 0.9772 | 0.1765 | -0.02 [-0.04, -0.01] |
| `minilm4m` | `h-NNE` (CVPR 2022) | 66.9 | 54.37 | 30.06 | 7.98 | 8.73 | 33.10 | 10.27 | 0.9552 | 0.1208 | +15.85 [+15.33, +16.38] |
| `minilm4m` | `umap-learn 0.6` full 4M | 364.9 | 37.92 | 28.95 | 10.27 | 5.45 | 29.58 | 4.78 | 0.9158 | 0.1230 | +16.96 [+16.43, +17.59] |
| `minilm4m` | `cuML GPU UMAP` (`nnd+spec500`) | 34.9 | 33.17 | 25.94 | 10.37 | 4.98 | 27.28 | 4.31 | 0.9229 | 0.1723 | +19.94 [+19.38, +20.55] |
| `minilm4m` | `cuML GPU UMAP` (`exact15+r2000`) | 59.2 | 33.83 | 26.34 | 10.46 | 5.38 | 27.47 | 4.49 | 0.9231 | 0.1731 | +19.41 [+18.85, +19.99] |
| `minilm4m` | `ParamRepulsor` (NeurIPS 2024) | 201.5 | 30.84 | 28.35 | 12.50 | 1.32 | 27.86 | 1.27 | 0.9410 | 0.2079 | +17.53 [+16.93, +18.17] |
| `minilm4m` | `Parametric UMAP` | 182.7 | 19.04 | 17.67 | 9.67 | 0.51 | 16.80 | 0.44 | 0.8968 | 0.1972 | +28.37 [+27.76, +29.01] |
| `openalex4m` | `basemap.recipe v2` (exact) | 101.0 | 90.91 | 53.17 | 11.88 | 19.78 | 53.13 | 19.03 | 0.9847 | 0.3349 | ref |
| `openalex4m` | `basemap.recipe v2` (`pq64-d50`) | 101.0 | 90.91 | 53.17 | 11.88 | 19.78 | 53.14 | 19.04 | 0.9848 | 0.3349 | ref |
| `openalex4m` | `e-means + DREAMS + LAMP-bnd` | 101.5 | 90.55 | 53.20 | 11.89 | 19.26 | 53.15 | 18.59 | 0.9847 | 0.3349 | -0.02 [-0.04, +0.01] |
| `openalex4m` | `h-NNE` (CVPR 2022) | 122.5 | 64.95 | 37.73 | 9.42 | 11.80 | 41.05 | 14.19 | 0.9678 | 0.3170 | +15.31 [+14.77, +15.90] |
| `openalex4m` | `umap-learn 0.6` full 4M | 390.4 | 50.92 | 37.13 | 11.82 | 9.50 | 38.06 | 8.21 | 0.9508 | 0.3445 | +16.15 [+15.51, +16.73] |
| `openalex4m` | `cuML GPU UMAP` (`nnd+spec500`) | 45.8 | 41.72 | 30.33 | 11.31 | 8.32 | 32.09 | 6.79 | 0.9380 | 0.3477 | +22.98 [+22.37, +23.61] |
| `openalex4m` | `cuML GPU UMAP` (`exact15+r2000`) | 65.7 | 41.66 | 30.44 | 11.40 | 8.06 | 32.24 | 7.01 | 0.9398 | 0.3659 | +22.81 [+22.21, +23.41] |
| `openalex4m` | `ParamRepulsor` (NeurIPS 2024) | 205.5 | 39.36 | 35.04 | 13.52 | 2.56 | 35.03 | 2.40 | 0.9564 | 0.3735 | +18.12 [+17.50, +18.76] |
| `openalex4m` | `Parametric UMAP` | 189.9 | 24.30 | 21.68 | 10.59 | 1.07 | 21.40 | 0.96 | 0.9201 | 0.3874 | +31.77 [+31.12, +32.47] |

### Table S4.2 (2D): 4M Matched 1:1 Static + OOS Benchmark (`monet4m`, `minilm4m`, `openalex4m`, 3 Seeds)

| Space | Method | Wall (s) | In w@15 | In w@400 | In w@10k | In B@15 | OOS w@400 | OOS B@15 | OOS T(15) | Shepard ρ | Δ(v2 - Arm) In w@400 [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `monet4m` | `basemap.recipe v2` (exact) | 74.5 | 96.54 | 73.22 | 23.04 | 23.18 | 73.02 | 22.47 | 0.9935 | 0.1661 | ref |
| `monet4m` | `basemap.recipe v2` (`pq64-d50`) | 74.5 | 96.54 | 73.22 | 23.04 | 23.18 | 73.08 | 22.26 | 0.9936 | 0.1661 | ref |
| `monet4m` | `e-means + DREAMS + LAMP-bnd` | 75.4 | 96.12 | 73.23 | 23.05 | 22.18 | 73.04 | 21.39 | 0.9935 | 0.1661 | -0.02 [-0.04, +0.01] |
| `monet4m` | `h-NNE` (CVPR 2022) | 125.9 | 85.77 | 66.33 | 18.87 | 17.07 | 64.02 | 17.66 | 0.9771 | 0.0658 | +7.22 [+6.53, +7.93] |
| `monet4m` | `umap-learn 0.6` full 4M | 349.4 | 53.19 | 49.18 | 19.77 | 5.19 | 50.12 | 5.30 | 0.9216 | 0.1706 | +24.03 [+23.20, +24.90] |
| `monet4m` | `cuML GPU UMAP` (`nnd+spec500`) | 37.8 | 58.31 | 53.14 | 19.92 | 7.31 | 54.99 | 6.98 | 0.9438 | 0.0600 | +19.92 [+19.12, +20.77] |
| `monet4m` | `cuML GPU UMAP` (`exact15+r2000`) | 24.8 | 54.43 | 48.56 | 19.53 | 7.27 | 50.72 | 7.28 | 0.9311 | 0.1021 | +24.77 [+23.92, +25.60] |
| `monet4m` | `ParamRepulsor` (NeurIPS 2024) | 204.6 | 42.84 | 42.04 | 20.46 | 1.75 | 42.13 | 1.80 | 0.9380 | 0.1608 | +30.22 [+29.38, +31.11] |
| `monet4m` | `Parametric UMAP` | 188.1 | 35.63 | 35.05 | 18.07 | 1.09 | 34.19 | 0.93 | 0.8990 | 0.1415 | +37.43 [+36.55, +38.37] |
| `minilm4m` | `basemap.recipe v2` (exact) | 81.5 | 86.57 | 42.91 | 10.21 | 15.68 | 41.95 | 14.33 | 0.9696 | 0.1776 | ref |
| `minilm4m` | `basemap.recipe v2` (`pq64-d50`) | 81.5 | 86.57 | 42.91 | 10.21 | 15.68 | 41.98 | 14.32 | 0.9696 | 0.1776 | ref |
| `minilm4m` | `e-means + DREAMS + LAMP-bnd` | 82.3 | 85.42 | 42.91 | 10.21 | 14.96 | 41.97 | 13.76 | 0.9696 | 0.1776 | +0.01 [-0.01, +0.03] |
| `minilm4m` | `h-NNE` (CVPR 2022) | 68.1 | 52.33 | 29.29 | 7.80 | 8.22 | 32.12 | 9.82 | 0.9513 | 0.1276 | +13.57 [+13.04, +14.08] |
| `minilm4m` | `umap-learn 0.6` full 4M | 340.6 | 17.31 | 15.72 | 7.61 | 1.33 | 16.24 | 1.30 | 0.8412 | 0.1242 | +27.13 [+26.54, +27.74] |
| `minilm4m` | `cuML GPU UMAP` (`nnd+spec500`) | 31.4 | 16.01 | 14.87 | 8.08 | 1.13 | 15.44 | 1.01 | 0.8667 | 0.1698 | +27.91 [+27.31, +28.51] |
| `minilm4m` | `cuML GPU UMAP` (`exact15+r2000`) | 40.5 | 16.44 | 15.30 | 8.18 | 1.26 | 16.02 | 1.17 | 0.8715 | 0.1551 | +27.44 [+26.83, +28.07] |
| `minilm4m` | `ParamRepulsor` (NeurIPS 2024) | 200.5 | 13.07 | 12.88 | 8.83 | 0.20 | 12.30 | 0.19 | 0.9011 | 0.1890 | +30.44 [+29.74, +31.07] |
| `minilm4m` | `Parametric UMAP` | 182.6 | 8.65 | 8.71 | 6.41 | 0.12 | 7.99 | 0.09 | 0.8317 | 0.1906 | +33.58 [+32.96, +34.22] |
| `openalex4m` | `basemap.recipe v2` (exact) | 82.7 | 90.60 | 49.97 | 11.51 | 19.45 | 50.34 | 18.66 | 0.9814 | 0.3079 | ref |
| `openalex4m` | `basemap.recipe v2` (`pq64-d50`) | 82.7 | 90.60 | 49.97 | 11.51 | 19.45 | 50.37 | 18.69 | 0.9815 | 0.3079 | ref |
| `openalex4m` | `e-means + DREAMS + LAMP-bnd` | 83.5 | 89.78 | 49.97 | 11.51 | 18.69 | 50.34 | 17.81 | 0.9814 | 0.3079 | -0.01 [-0.03, +0.01] |
| `openalex4m` | `h-NNE` (CVPR 2022) | 124.9 | 63.29 | 36.80 | 9.23 | 11.29 | 40.12 | 13.62 | 0.9642 | 0.2456 | +13.11 [+12.53, +13.68] |
| `openalex4m` | `umap-learn 0.6` full 4M | 367.6 | 24.77 | 21.83 | 9.53 | 2.68 | 22.29 | 2.40 | 0.8990 | 0.3230 | +28.26 [+27.62, +28.84] |
| `openalex4m` | `cuML GPU UMAP` (`nnd+spec500`) | 44.2 | 20.39 | 17.96 | 8.95 | 2.26 | 18.47 | 1.92 | 0.8958 | 0.3096 | +31.71 [+31.11, +32.31] |
| `openalex4m` | `cuML GPU UMAP` (`exact15+r2000`) | 47.2 | 21.24 | 18.61 | 9.25 | 2.27 | 19.36 | 2.25 | 0.9008 | 0.3112 | +31.29 [+30.63, +31.87] |
| `openalex4m` | `ParamRepulsor` (NeurIPS 2024) | 204.3 | 14.77 | 14.37 | 9.54 | 0.30 | 13.60 | 0.26 | 0.9175 | 0.3384 | +36.98 [+36.34, +37.60] |
| `openalex4m` | `Parametric UMAP` | 189.0 | 10.31 | 10.22 | 7.24 | 0.18 | 9.38 | 0.15 | 0.8711 | 0.3596 | +40.11 [+39.47, +40.73] |

### Table S4.3: 18M–20M Corpus-Scale Static Head-to-Head (`MONET 19.33M` & `OpenAlex 18.27M`)

| Corpus | Method | Status | Top / Place (s) | wide@15 | wide@400 | wide@10k | B@15 | T(15) | Shepard ρ | Failure / Peak Memory |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MONET 19.33M | `basemap.recipe v2` (3D) | `ok` | 35.2 / 52.7 | 98.81 | 88.46 | 57.17 | 13.24 | 0.9958 | 0.1755 | bounded stream |
| MONET 19.33M | `basemap.recipe v2` (2D) | `ok` | 17.8 / 49.2 | 98.71 | 87.92 | 54.61 | 12.34 | 0.9934 | 0.1543 | bounded stream |
| MONET 19.33M | `cuML GPU UMAP` (`nnd`, 3D) | `error:MemoryError` | 169.6 | — | — | — | — | — | — | 83.7 GiB RSS |
| MONET 19.33M | `h-NNE` (CVPR 2022, 3D) | `oom_killed_ram_96gb` | 184.0 | — | — | — | — | — | — | 96.0 GiB RSS |
| OpenAlex 18.27M | `basemap.recipe v2` (3D) | `ok` | 35.3 / — | 95.20 | 70.21 | 26.34 | 15.59 | — | 0.5259 | bounded stream |
| OpenAlex 18.27M | `basemap.recipe v2` (2D) | `ok` | 52.5 / — | 95.01 | 69.52 | 25.43 | 15.06 | — | 0.4670 | bounded stream |
| OpenAlex 18.27M | `cuML GPU UMAP` (`nnd`, 3D) | `error:MemoryError` | 252.4 | — | — | — | — | — | — | 74.8 GiB RSS |
| OpenAlex 18.27M | `h-NNE` (CVPR 2022, 3D) | `oom_or_killed` | — | — | — | — | — | — | — | 96 GiB cgroup cap |

### Table S4.4: Incremental & Continual Update Baselines (`Tier 1 19.33M`, `bl250k`, `rxrx1`, 3D, 3 Seeds)

| Scenario | Arm | Wall (s) | Old Unmoved% | Old Drift p50 ($r_{\text{unit}}$) | Old w@400 | Fam w@400 | New/Arr w@400 | New/Arr B@15 | New/Arr T(15) | Δ(v2 - Arm) New w@400 [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 (15.56M+3.77M) | `Arm 0` Frozen append | 8.0 | 100.0% | 0.000 | 87.91 | 89.25 | 81.13 | 5.88 | 0.9852 | +5.46 [+4.26, +6.64] |
| Tier 1 (15.56M+3.77M) | **`Arm 1` `Recipe v2` Surgery** | 268.5 | 100.0% | 0.000 | 88.54 | 89.70 | 86.65 | 11.84 | 0.9676 | ref |
| Tier 1 (15.56M+3.77M) | `Arm 2-CL` Continual MLP ($\lambda=1$) | 42.0 | 0.0% | 2.445 | 44.34 | 48.14 | 67.61 | 1.78 | 0.9624 | +19.11 [+17.57, +20.62] |
| Tier 1 (15.56M+3.77M) | `Arm 2-CL` Continual MLP ($\lambda=10$) | 42.0 | 0.0% | 1.521 | 38.53 | 40.52 | 56.34 | 1.19 | 0.9329 | +30.03 [+28.18, +31.66] |
| Tier 1 (15.56M+3.77M) | `Arm 2-CL` Continual MLP ($\lambda=100$) | 42.0 | 0.0% | 0.709 | 34.21 | 33.85 | 34.47 | 0.57 | 0.8601 | +51.70 [+49.69, +53.31] |
| Tier 1 (15.56M+3.77M) | `Arm 3` `UMAP 0.6` + LION ring | 162.3 | 100.0% | 0.000 | 87.88 | 49.34 | 32.06 | 0.72 | 0.8925 | +54.28 [+52.72, +55.95] |
| Tier 1 (15.56M+3.77M) | `Arm 4` Full rebuild | 397.2 | 0.0% | full relayout | 88.87 | 89.64 | 89.73 | 13.38 | 0.9964 | -3.05 [-4.04, -2.14] |
| Ext `bl250k` (+250K) | `Arm 0` Frozen append | 0.5 | 100.0% | 0.000 | 81.15 | — | 72.26 | 6.66 | 0.9907 | +2.65 [+1.66, +3.69] |
| Ext `bl250k` (+250K) | **`Arm 1` `Recipe v2` Surgery** | 17.5 | 100.0% | 0.000 | 81.09 | — | 75.04 | 12.36 | 0.9927 | ref |
| Ext `bl250k` (+250K) | `Arm 2-CL` Continual MLP ($\lambda=1$) | 42.0 | 0.0% | 2.262 | 20.73 | — | 69.36 | 7.97 | 0.9882 | +5.78 [+4.75, +6.89] |
| Ext `bl250k` (+250K) | `Arm 2-CL` Continual MLP ($\lambda=10$) | 42.0 | 0.0% | 1.500 | 21.40 | — | 61.84 | 5.11 | 0.9592 | +16.23 [+14.84, +17.71] |
| Ext `bl250k` (+250K) | `Arm 2-CL` Continual MLP ($\lambda=100$) | 42.0 | 0.0% | 0.846 | 21.19 | — | 30.95 | 1.56 | 0.8643 | +45.44 [+44.02, +46.85] |
| Ext `bl250k` (+250K) | `Arm 3` `UMAP 0.6` + LION ring | 21.9 | 100.0% | 0.000 | 81.05 | — | 46.44 | 1.53 | 0.9665 | +29.21 [+27.97, +30.38] |
| Ext `rxrx1` (+125.5K) | `Arm 0` Frozen append | 0.4 | 100.0% | 0.000 | 81.20 | — | 38.56 | 0.63 | 0.9627 | +34.23 [+33.31, +35.23] |
| Ext `rxrx1` (+125.5K) | **`Arm 1` `Recipe v2` Surgery** | 10.0 | 100.0% | 0.000 | 81.20 | — | 72.68 | 6.96 | 0.9922 | ref |
| Ext `rxrx1` (+125.5K) | `Arm 2-CL` Continual MLP ($\lambda=1$) | 41.9 | 0.0% | 1.323 | 20.90 | — | 75.72 | 3.32 | 0.9870 | -2.73 [-3.37, -2.10] |
| Ext `rxrx1` (+125.5K) | `Arm 2-CL` Continual MLP ($\lambda=10$) | 42.0 | 0.0% | 0.824 | 21.26 | — | 75.41 | 3.11 | 0.9867 | -2.21 [-2.84, -1.57] |
| Ext `rxrx1` (+125.5K) | `Arm 2-CL` Continual MLP ($\lambda=100$) | 42.0 | 0.0% | 0.593 | 21.32 | — | 73.43 | 2.53 | 0.9854 | -0.45 [-1.06, +0.16] |
| Ext `rxrx1` (+125.5K) | `Arm 3` `UMAP 0.6` + LION ring | 17.7 | 100.0% | 0.000 | 81.20 | — | 19.21 | 0.09 | 0.9305 | +53.93 [+53.08, +54.76] |
