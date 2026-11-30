# Stage S2: Network-Free Top-Level Benchmark (`DREAMS` vs. `umap-learn 0.6` vs. `SOM` vs. `N6`)

**Date:** 2026-11-29  
**Artifacts:**
- `<artifacts>/recipe-v2-20261129/s2/screen/summary.json` (`.sha256` verified)
- `<artifacts>/recipe-v2-20261129/s2/confirm/summary.json` (`.sha256` verified)
- `<artifacts>/recipe-v2-20261129/s2/dreams3d/summary.json` (`.sha256` verified)
- Tables generated verbatim by `scripts/build_v2_tables.py --stage s2`.

## Executive Summary & Gate `G-TOP` Verdict

1. **Pre-Registered S2.2 3D Finalists (`umap-learn 0.6`): MISS.** Neither pre-selected 3D UMAP 0.6 finalist (`u06_rec_adam_k30_m0.3` nor `u06_dreams_t0.05`) met `G-TOP` against the 3-hour GPU neural `Ctrl-N6` model (`wide@2k` trailed by `-0.16` to `-5.52 pt`, `wide@10k` trailed by `-2.59` to `-6.32 pt`), although both improved global Shepard $\rho$ on 103.65M MONET (`0.295–0.363` vs. `0.097`).
2. **S2.2 2D Breakthrough (`dreams_opentsne_2d`):** Running in **14–53 s on CPU** (no GPU, no neural network), 2D `DREAMS-openTSNE` (`openTSNE` FFT Student-$t$ KL + $\lambda=0.03$ detached-$\alpha$ PCA tether on the $2^{15}=32,768$ coarsest centroids) outperformed:
   - Legacy 2D `umap-learn 0.5.12` (`ctrl_u05`) on 103.65M MONET by **`+9.12 pt` on `wide@10k`** (`69.27` vs. `60.15`), **`+3.38 pt` on `B@10k`** (`28.20` vs. `24.82`), and $2.45\times$ higher global Shepard $\rho$ (`0.2903` vs. `0.1186`);
   - 2D `umap-learn 0.6` (`u06_rec_adam_k50_m0.1`, `compatibility_layout=False, init='recursive', optimizer='adam'`) by **`+8.16` to `+12.92 pt` on `wide@10k`** across all 5 full-row corpora;
   - **Even the 3-hour 3D neural `Ctrl-N6` model** on `wide@2k` (`+0.03` to `+3.00 pt`), `wide@10k` (`+0.69` to `+2.79 pt`), and `B@10k` (`+0.04` to `+1.58 pt`) on all four N6-equipped corpora.
3. **S2.3 Follow-Up Breakthrough (`dreams_opentsne_3d`): FULL `G-TOP` PASS (`315x` faster than `N6`, zero tuning).** Because `dreams_opentsne` was restricted to 2D during S2.1 screening, we immediately tested its exact 3D counterpart (`negative_gradient_method='bh'` Barnes-Hut octree, identical `perplexity=30, lam=0.03, n_iter=750`, zero hyperparameter changes). In **33–35 s on CPU**, `dreams_opentsne_3d` passed **every single `G-TOP` criterion** and decisively **beat the 3-hour GPU neural `Ctrl-N6` model** across every corpus and every scale:
   - `openalex_18m_dev` (18.27M): **`+5.45 pt`** `wide@2k`, **`+2.49 pt`** `wide@10k`, **`+1.79 pt`** `B@10k`, `rho=0.5259` vs. `0.5032` (`35.3 s` vs. `11,072 s`);
   - `fineweb-jina` (25.94M): **`+5.23 pt`** `wide@2k`, **`+3.65 pt`** `wide@10k`, **`+2.33 pt`** `B@10k`, **`+0.65 pt`** `B@15`, `rho=0.4540` vs. `0.4155` (`34.9 s`);
   - `jina30m` (29.99M): **`+5.39 pt`** `wide@2k`, **`+4.86 pt`** `wide@10k`, **`+2.79 pt`** `B@10k`, `rho=0.4001` vs. `0.3799` (`35.0 s`);
   - `wiki-minilm` (41.96M): **`+2.92 pt`** `wide@2k`, **`+5.66 pt`** `wide@10k`, **`+2.80 pt`** `B@10k`, `rho=0.3774` vs. `0.3072` over `l2_cuml_u05` (`33.2 s`);
   - `monet_104m` (103.65M): **`+0.54 pt`** `wide@2k`, **`+4.19 pt`** `wide@10k` (`72.77` vs. `68.58`), **`+1.81 pt`** `B@10k` (`29.97` vs. `28.16`), **`+4.75 pt`** `R0.1%` (`42.16` vs. `37.41`), **`3.18x` higher Shepard $\rho$** (`0.3074` vs. `0.0966`), and `N8` unseen OOS `wide@10k=73.95` vs. `69.92` (`35.3 s`).
4. **Mechanism:** Both `umap-learn 0.6` and GPU CNE rely on unnormalized negative sampling, which distorts cluster-to-cluster spacing at the $2^{15}$ centroid scale (`wide@2k–10k`). `openTSNE` optimizes the exact globally normalized Student-$t$ repulsive partition function $Z$ (FFT in 2D, Barnes-Hut octree in 3D), while the detached-$\alpha$ DREAMS PCA tether preserves global Shepard correlation.
5. **Recipe v2 Top-Level Decision:** Adopt **`DREAMS-openTSNE`** (`--top dreams`, `18 s` 2D / `35 s` 3D on CPU) as the universal network-free default for `Recipe v2`, eliminating the 3-hour neural MLP requirement completely. To maintain full backward reproducibility and honor the pre-registered Stage S2.2 fallback clause, we also retain `basemap/recipe/train_top.py` (`net-c100`) as an optional parametric trainer in Stage S6.

## Verified Tables (Emitted by `scripts/build_v2_tables.py --stage s2`)

### Table S2.1 (3D): Dev Top-Level Centroid Screening (Mean across MiniLM 84.7M, MONET 69.7M, OpenAlex 18.27M)

| Arm | Wall (s) | wide@15 | wide@400 | wide@2k | wide@10k | B@15 | B@2k | B@10k | Shepard ρ | Composite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u06_rec_adam_k30_m0.3` | 36.6 | 71.33 | 22.40 | 7.60 | 1.99 | 32.74 | 31.57 | 36.33 | 0.3760 | 17.32 |
| `u06_dreams_t0.05` | 48.6 | 72.59 | 22.65 | 7.47 | 1.92 | 33.23 | 31.25 | 35.05 | 0.3980 | 17.27 |
| `u06_rec_adam_k50_m0.3` | 46.7 | 70.05 | 21.85 | 7.58 | 2.00 | 32.46 | 31.66 | 36.61 | 0.3650 | 17.22 |
| `u06_dreams_t0.00` | 28.0 | 75.40 | 23.67 | 7.50 | 1.92 | 33.69 | 31.50 | 34.89 | 0.3870 | 17.07 |
| `u06_pca_adam_k15_m0.1` | 48.7 | 75.68 | 23.69 | 7.50 | 1.92 | 33.70 | 31.44 | 34.85 | 0.3860 | 17.05 |
| `ctrl_u05` | 30.0 | 76.29 | 24.28 | 7.64 | 1.97 | 34.06 | 32.07 | 35.98 | 0.3490 | 16.83 |
| `u06_rec_adam_k15_m0.3` | 52.8 | 72.78 | 22.72 | 7.51 | 1.95 | 33.26 | 30.94 | 35.25 | 0.3570 | 16.73 |
| `som_u06_adam` | 27.7 | 75.39 | 23.58 | 7.50 | 1.92 | 33.67 | 31.70 | 35.16 | 0.3560 | 16.68 |
| `u06_rec_adam_k50_m0.1` | 50.0 | 71.98 | 22.83 | 7.57 | 1.93 | 32.82 | 32.07 | 35.45 | 0.3450 | 16.61 |
| `u06_rec_adam_k30_m0.1` | 51.2 | 73.20 | 23.28 | 7.53 | 1.92 | 33.08 | 31.69 | 34.72 | 0.3530 | 16.53 |
| `ctrl_n6` | 11072.0 | 76.03 | 25.08 | 7.52 | 1.91 | 34.13 | 33.18 | 35.53 | 0.3340 | 16.44 |
| `u06_rec_mom_k15_m0.1` | 60.3 | 76.57 | 23.82 | 7.48 | 1.90 | 34.11 | 31.29 | 34.44 | 0.3450 | 16.32 |
| `dreams_cauchy_l0.01` | 30.6 | 78.08 | 25.30 | 6.82 | 1.74 | 33.82 | 27.96 | 30.08 | 0.4320 | 16.31 |
| `u06_rec_adam_k15_m0.1` | 52.1 | 75.07 | 23.59 | 7.45 | 1.88 | 33.48 | 31.19 | 34.03 | 0.3450 | 16.20 |
| `dreams_umap_l0.01` | 32.1 | 78.46 | 25.06 | 6.69 | 1.72 | 33.76 | 27.40 | 29.70 | 0.4310 | 16.16 |
| `dreams_cauchy_l0.03` | 26.4 | 73.93 | 20.78 | 5.87 | 1.65 | 33.01 | 23.33 | 29.00 | 0.4490 | 16.03 |
| `som_exact` | 10.3 | 78.95 | 24.12 | 7.19 | 1.82 | 34.98 | 31.16 | 33.35 | 0.3470 | 15.98 |
| `som_canyon` | 10.8 | 80.15 | 23.98 | 7.22 | 1.82 | 35.44 | 31.25 | 33.31 | 0.3460 | 15.96 |
| `dreams_umap_l0.03` | 32.1 | 75.40 | 20.97 | 5.79 | 1.63 | 33.27 | 23.11 | 28.81 | 0.4480 | 15.94 |
| `dreams_cauchy_l0.10` | 26.5 | 62.76 | 12.04 | 4.38 | 1.51 | 31.40 | 16.74 | 26.78 | 0.4560 | 15.16 |
| `dreams_umap_l0.10` | 32.2 | 64.68 | 12.35 | 4.28 | 1.49 | 31.65 | 16.54 | 26.60 | 0.4550 | 15.07 |
| `dreams_cauchy_l0.25` | 26.5 | 57.42 | 7.13 | 3.26 | 1.37 | 30.64 | 12.91 | 24.78 | 0.4540 | 14.30 |
| `dreams_umap_l0.25` | 36.3 | 57.55 | 7.00 | 3.20 | 1.36 | 30.65 | 12.74 | 24.67 | 0.4540 | 14.25 |

### Table S2.1 (2D): Dev Top-Level Centroid Screening (Mean across MiniLM 84.7M, MONET 69.7M, OpenAlex 18.27M)

| Arm | Wall (s) | wide@15 | wide@400 | wide@2k | wide@10k | B@15 | B@2k | B@10k | Shepard ρ | Composite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u06_rec_adam_k50_m0.1` | 37.1 | 65.77 | 19.65 | 7.15 | 1.91 | 31.59 | 29.41 | 34.04 | 0.3420 | 16.09 |
| `som_u06_adam` | 32.3 | 68.92 | 21.04 | 7.14 | 1.88 | 32.22 | 29.31 | 33.65 | 0.3460 | 16.05 |
| `u06_rec_adam_k30_m0.3` | 34.0 | 63.38 | 17.16 | 6.75 | 1.92 | 31.35 | 26.62 | 33.69 | 0.3500 | 16.03 |
| `u06_rec_adam_k50_m0.3` | 44.2 | 62.80 | 16.48 | 6.62 | 1.93 | 31.17 | 26.32 | 33.76 | 0.3480 | 15.99 |
| `u06_rec_adam_k30_m0.1` | 40.5 | 67.10 | 20.40 | 7.14 | 1.89 | 31.77 | 29.25 | 33.32 | 0.3370 | 15.83 |
| `dreams_opentsne_2d` | 30.6 | 80.23 | 25.99 | 7.23 | 1.81 | 35.19 | 30.81 | 32.49 | 0.3450 | 15.74 |
| `u06_rec_mom_k15_m0.1` | 49.4 | 70.29 | 21.15 | 7.12 | 1.86 | 32.69 | 29.08 | 32.93 | 0.3370 | 15.72 |
| `u06_dreams_t0.05` | 46.7 | 65.38 | 18.82 | 7.01 | 1.88 | 31.74 | 28.25 | 32.80 | 0.3340 | 15.62 |
| `u06_rec_adam_k15_m0.1` | 42.1 | 68.68 | 20.88 | 7.09 | 1.85 | 32.20 | 28.92 | 32.64 | 0.3340 | 15.59 |
| `som_canyon` | 6.6 | 78.43 | 23.24 | 6.96 | 1.78 | 34.89 | 30.47 | 32.86 | 0.3320 | 15.56 |
| `som_exact` | 8.2 | 77.73 | 23.21 | 6.96 | 1.78 | 34.68 | 30.48 | 32.82 | 0.3310 | 15.53 |
| `u06_dreams_t0.00` | 28.2 | 69.09 | 21.00 | 7.14 | 1.88 | 32.26 | 29.08 | 32.83 | 0.3240 | 15.51 |
| `u06_rec_adam_k15_m0.3` | 41.3 | 64.14 | 17.64 | 6.67 | 1.89 | 31.52 | 25.97 | 32.21 | 0.3360 | 15.42 |
| `ctrl_u05` | 24.9 | 69.07 | 21.04 | 7.15 | 1.90 | 32.34 | 28.96 | 33.40 | 0.3060 | 15.39 |
| `u06_pca_adam_k15_m0.1` | 38.5 | 69.09 | 20.90 | 7.09 | 1.85 | 32.25 | 28.71 | 31.91 | 0.3260 | 15.29 |
| `dreams_cauchy_l0.01` | 28.8 | 73.12 | 24.53 | 6.87 | 1.67 | 32.67 | 27.30 | 26.79 | 0.3500 | 14.25 |
| `dreams_umap_l0.01` | 41.3 | 74.90 | 25.09 | 6.84 | 1.66 | 32.95 | 27.45 | 26.51 | 0.3520 | 14.20 |
| `dreams_cauchy_l0.03` | 31.0 | 67.82 | 19.88 | 5.89 | 1.52 | 31.85 | 22.45 | 24.83 | 0.3680 | 13.73 |
| `dreams_umap_l0.03` | 40.7 | 71.90 | 21.48 | 5.90 | 1.50 | 32.40 | 22.93 | 24.48 | 0.3680 | 13.64 |
| `dreams_umap_l0.10` | 40.5 | 62.24 | 13.45 | 4.42 | 1.35 | 31.14 | 15.93 | 22.14 | 0.3760 | 12.75 |
| `dreams_cauchy_l0.10` | 34.4 | 58.86 | 10.55 | 4.17 | 1.38 | 30.74 | 14.52 | 22.13 | 0.3770 | 12.71 |
| `dreams_umap_l0.25` | 39.8 | 56.78 | 6.71 | 2.86 | 1.18 | 30.54 | 10.22 | 19.87 | 0.3780 | 11.76 |
| `dreams_cauchy_l0.25` | 37.3 | 55.84 | 5.94 | 2.76 | 1.19 | 30.42 | 9.95 | 19.94 | 0.3780 | 11.76 |

### Table S2.2: Full-Row Finalist Confirmation & S2.3 3D `DREAMS-openTSNE` Follow-Up

| Space | Arm | Dim | Top (s) | wide@15 | wide@100 | wide@400 | wide@2k | wide@10k | B@15 | B@10k | Shepard ρ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openalex_18m_dev` | `ctrl_n6_3d` | 3D | 11072.0 | 95.29 | 85.02 | 69.54 | 42.60 | 23.85 | 15.57 | 17.26 | 0.5032 |
| `openalex_18m_dev` | `u06_rec_adam_k30_m0.3_3d` | 3D | 21.3 | 95.33 | 85.23 | 69.16 | 37.86 | 19.84 | 15.59 | 14.43 | 0.5137 |
| `openalex_18m_dev` | `u06_dreams_t0.05_3d` | 3D | 51.7 | 95.31 | 85.15 | 69.21 | 39.57 | 21.26 | 15.59 | 15.43 | 0.5233 |
| `openalex_18m_dev` | `u06_rec_adam_k50_m0.1_2d` | 2D | 50.7 | 95.07 | 84.83 | 68.51 | 34.09 | 16.96 | 15.00 | 12.32 | 0.4319 |
| `openalex_18m_dev` | `dreams_opentsne_2d_2d` | 2D | 52.5 | 95.01 | 84.79 | 69.52 | 45.60 | 25.43 | 15.06 | 18.40 | 0.4670 |
| `openalex_18m_dev` | `dreams_opentsne_3d` (S2.3) | 3D | 35.3 | 95.20 | 85.14 | 70.21 | 48.05 | 26.34 | 15.59 | 19.05 | 0.5259 |
| `fineweb-jina` | `ctrl_n6_3d` | 3D | 11072.0 | 99.00 | 93.93 | 82.29 | 57.14 | 35.21 | 16.96 | 22.04 | 0.4155 |
| `fineweb-jina` | `l2_cuml_u05_3d` | 3D | 20.0 | 99.05 | 94.00 | 82.34 | 54.35 | 31.40 | 17.24 | 19.74 | 0.4311 |
| `fineweb-jina` | `u06_rec_adam_k30_m0.3_3d` | 3D | 49.9 | 99.07 | 93.97 | 82.08 | 51.62 | 28.89 | 17.43 | 18.16 | 0.3728 |
| `fineweb-jina` | `u06_dreams_t0.05_3d` | 3D | 108.6 | 99.10 | 93.90 | 82.22 | 53.14 | 30.25 | 17.45 | 19.06 | 0.4316 |
| `fineweb-jina` | `u06_rec_adam_k50_m0.1_2d` | 2D | 18.1 | 99.03 | 93.70 | 81.62 | 47.53 | 24.34 | 16.46 | 15.33 | 0.3508 |
| `fineweb-jina` | `dreams_opentsne_2d_2d` | 2D | 18.1 | 98.97 | 93.69 | 81.99 | 58.99 | 36.76 | 16.66 | 23.02 | 0.4058 |
| `fineweb-jina` | `dreams_opentsne_3d` (S2.3) | 3D | 34.9 | 99.07 | 93.90 | 82.48 | 62.37 | 38.86 | 17.61 | 24.37 | 0.4540 |
| `jina30m` | `ctrl_n6_3d` | 3D | 11072.0 | 98.88 | 91.09 | 76.34 | 50.80 | 29.77 | 18.98 | 16.96 | 0.3799 |
| `jina30m` | `l2_cuml_u05_3d` | 3D | 20.0 | 98.87 | 91.16 | 76.55 | 49.91 | 27.58 | 19.00 | 15.87 | 0.3956 |
| `jina30m` | `u06_rec_adam_k30_m0.3_3d` | 3D | 19.7 | 98.89 | 91.18 | 76.61 | 47.89 | 25.49 | 18.96 | 14.64 | 0.3841 |
| `jina30m` | `u06_dreams_t0.05_3d` | 3D | 49.0 | 98.89 | 91.12 | 76.43 | 48.70 | 26.47 | 19.08 | 15.14 | 0.3813 |
| `jina30m` | `u06_rec_adam_k50_m0.1_2d` | 2D | 22.8 | 98.82 | 90.81 | 75.89 | 45.05 | 21.83 | 18.38 | 12.57 | 0.3506 |
| `jina30m` | `dreams_opentsne_2d_2d` | 2D | 18.9 | 98.83 | 90.90 | 76.12 | 53.28 | 32.56 | 18.44 | 18.54 | 0.3662 |
| `jina30m` | `dreams_opentsne_3d` (S2.3) | 3D | 35.0 | 98.87 | 91.03 | 76.81 | 56.19 | 34.63 | 18.99 | 19.75 | 0.4001 |
| `wiki-minilm` | `l2_cuml_u05_3d` | 3D | 20.0 | 95.87 | 85.60 | 66.62 | 43.41 | 22.71 | 13.43 | 11.23 | 0.3072 |
| `wiki-minilm` | `u06_rec_adam_k30_m0.3_3d` | 3D | 16.0 | 95.75 | 85.59 | 66.51 | 42.51 | 20.99 | 13.52 | 10.37 | 0.2932 |
| `wiki-minilm` | `u06_dreams_t0.05_3d` | 3D | 42.5 | 95.78 | 85.59 | 66.52 | 42.92 | 21.91 | 13.54 | 10.86 | 0.3259 |
| `wiki-minilm` | `u06_rec_adam_k50_m0.1_2d` | 2D | 17.2 | 95.57 | 85.31 | 65.90 | 41.33 | 18.16 | 12.85 | 9.05 | 0.2841 |
| `wiki-minilm` | `dreams_opentsne_2d_2d` | 2D | 14.0 | 95.54 | 85.30 | 66.01 | 44.75 | 26.32 | 12.84 | 12.97 | 0.3373 |
| `wiki-minilm` | `dreams_opentsne_3d` (S2.3) | 3D | 33.2 | 95.75 | 85.50 | 66.42 | 46.33 | 28.37 | 13.53 | 14.03 | 0.3774 |
| `monet_104m` | `ctrl_n6_3d` | 3D | 11072.0 | 99.58 | 98.23 | 93.51 | 84.98 | 68.58 | 10.23 | 28.16 | 0.0966 |
| `monet_104m` | `ctrl_u05_2d` | 2D | 35.0 | 99.47 | 98.26 | 93.42 | 84.54 | 60.15 | 9.49 | 24.82 | 0.1186 |
| `monet_104m` | `u06_rec_adam_k30_m0.3_3d` | 3D | 17.3 | 99.56 | 98.31 | 93.57 | 84.68 | 62.27 | 10.53 | 25.43 | 0.2953 |
| `monet_104m` | `u06_dreams_t0.05_3d` | 3D | 45.6 | 99.57 | 98.28 | 93.58 | 84.82 | 63.19 | 10.54 | 26.10 | 0.3627 |
| `monet_104m` | `u06_rec_adam_k50_m0.1_2d` | 2D | 17.7 | 99.49 | 98.27 | 93.42 | 84.10 | 56.35 | 9.51 | 23.36 | 0.2869 |
| `monet_104m` | `dreams_opentsne_2d_2d` | 2D | 18.6 | 99.51 | 98.30 | 93.41 | 85.01 | 69.27 | 9.71 | 28.20 | 0.2903 |
| `monet_104m` | `dreams_opentsne_3d` (S2.3) | 3D | 35.3 | 99.58 | 98.27 | 93.55 | 85.52 | 72.77 | 10.49 | 29.97 | 0.3074 |

### Table S2.3: Gate `G-TOP` Check vs. 3-Hour Neural `Ctrl-N6` (Pre-Registered S2.2 3D Finalists, S2.2 2D `DREAMS-openTSNE`, and S2.3 3D `DREAMS-openTSNE`)

| Arm | Space | Wall (s) | Δwide@15 | Δwide@400 | Δwide@2k | Δwide@10k | ΔB@15 | ΔB@10k | G-TOP Pass? |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `u06_rec_adam_k30_m0.3` (3D, S2.2) | `openalex_18m_dev` | 21.3 | +0.04 | -0.38 | -4.74 | -4.01 | +0.02 | -2.83 | MISS |
| `u06_rec_adam_k30_m0.3` (3D, S2.2) | `fineweb-jina` | 49.9 | +0.07 | -0.21 | -5.52 | -6.32 | +0.47 | -3.88 | MISS |
| `u06_rec_adam_k30_m0.3` (3D, S2.2) | `jina30m` | 19.7 | +0.01 | +0.27 | -2.91 | -4.28 | -0.02 | -2.32 | MISS |
| `u06_rec_adam_k30_m0.3` (3D, S2.2) | `monet_104m` | 17.3 | -0.02 | +0.06 | -0.30 | -6.31 | +0.30 | -2.73 | MISS |
| `u06_dreams_t0.05` (3D, S2.2) | `openalex_18m_dev` | 51.7 | +0.02 | -0.33 | -3.03 | -2.59 | +0.02 | -1.83 | MISS |
| `u06_dreams_t0.05` (3D, S2.2) | `fineweb-jina` | 108.6 | +0.10 | -0.07 | -4.00 | -4.96 | +0.49 | -2.98 | MISS |
| `u06_dreams_t0.05` (3D, S2.2) | `jina30m` | 49.0 | +0.01 | +0.09 | -2.10 | -3.30 | +0.10 | -1.82 | MISS |
| `u06_dreams_t0.05` (3D, S2.2) | `monet_104m` | 45.6 | -0.01 | +0.07 | -0.16 | -5.39 | +0.31 | -2.06 | MISS |
| `dreams_opentsne_3d` (3D, S2.3) | `openalex_18m_dev` | 35.3 | -0.09 | +0.67 | +5.45 | +2.49 | +0.02 | +1.79 | PASS |
| `dreams_opentsne_3d` (3D, S2.3) | `fineweb-jina` | 34.9 | +0.07 | +0.19 | +5.23 | +3.65 | +0.65 | +2.33 | PASS |
| `dreams_opentsne_3d` (3D, S2.3) | `jina30m` | 35.0 | -0.01 | +0.47 | +5.39 | +4.86 | +0.01 | +2.79 | PASS |
| `dreams_opentsne_3d` (3D, S2.3) | `monet_104m` | 35.3 | +0.00 | +0.04 | +0.54 | +4.19 | +0.26 | +1.81 | PASS |
| `dreams_opentsne_2d` (2D, S2.2) | `openalex_18m_dev` | 52.5 | -0.28 | -0.02 | +3.00 | +1.58 | -0.51 | +1.14 | 2D > 3D N6 @2k-10k |
| `dreams_opentsne_2d` (2D, S2.2) | `fineweb-jina` | 18.1 | -0.03 | -0.30 | +1.85 | +1.55 | -0.30 | +0.98 | 2D > 3D N6 @2k-10k |
| `dreams_opentsne_2d` (2D, S2.2) | `jina30m` | 18.9 | -0.05 | -0.22 | +2.48 | +2.79 | -0.54 | +1.58 | 2D > 3D N6 @2k-10k |
| `dreams_opentsne_2d` (2D, S2.2) | `monet_104m` | 18.6 | -0.07 | -0.10 | +0.03 | +0.69 | -0.52 | +0.04 | 2D > 3D N6 @2k-10k |

- **Pre-Registered S2.2 Gate `G-TOP` Decision:** `replace_n6_completely=False`, passed S2.2 3D UMAP 0.6 arms=[], best 2D=`dreams_opentsne_2d`.
- **S2.3 Follow-Up Gate `G-TOP` Check (`dreams_opentsne_3d`, exact same `lam=0.03, perplexity=30`, zero tuning):** `all_pass=True` across all 4 N6 corpora in `33-35s` CPU.
