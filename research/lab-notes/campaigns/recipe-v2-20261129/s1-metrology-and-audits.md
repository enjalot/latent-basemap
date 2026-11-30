# Stage S1: Metrology Overhaul & Zero-Rebuild Flagship Audits

**Campaign:** `recipe-v2-20261129`  
**Machine:** the workstation (RTX 5090 32 GB)  
**Outputs:** `<artifacts>/recipe-v2-20261129/s1/{monet104_oos,dino1536_truth}/summary.json` (SHA-256 verified by `scripts/build_v2_tables.py`)  
**Code:** `<repo>` (`basemap/recipe/{score.py,diagnostics.py,__main__.py}`, `tests/test_recipe_v2_metrology.py`, `experiments/recipe_v2_20261129/s1_audits.py`)

## Key Findings & Misses

1. **Zero inductive generalization gap at 103.65M scale (3D & 2D):** On `4,096` unseen `N8` images (`newimg-rows.npy`, zero presence in any fit or map), exact $2^{20}$ placement matches or slightly exceeds in-map transductive queries across every neighborhood scale (`3D wide@15..10k = 99.58..69.92` vs. `99.58..68.58` in-map; `B@15 = 10.45` vs. `10.23`; `2D wide@15..10k = 99.52..60.82` vs. `99.47..60.15`). Client `pq64-d50` lookup preserves `wide@15..10k` within `0.03 pt` while trading `-0.71 pt` (3D) / `-0.62 pt` (2D) on `B@15` (`88.92%` top-1 centroid agreement across all `100,000` unseen images).
2. **Low global Shepard order & severe micro-bead clumping exposed:** Existing flagship 103.65M maps achieve very high local trustworthiness (`T(15) = 0.9897` in 3D, `0.9634` in 2D) but low global Shepard Spearman correlation (`0.0966` for `N6` 3D; `0.1186` for `U05` 2D), high Gap Index (`0.9380` 3D; `0.8745` 2D), and heavy depth-13 clumping (`42.96%` / `41.24%` of a 5M sample in leaf cells with `>64` rows; median radial ratio `0.228` vs. the `0.45` cap). These directly motivate Stage S2 (`DREAMS-CNE` / `UMAP 0.6`) and Stage S3-A (clumping cure).
3. **Raw 1,536-d DINOv2 ViT-g ground-truth audit confirms PCA-768 rankings hold:** Across MONET + 6 arriving datasets (`20,254,419` rows; `prelinger` omitted from the 1,536-d pool because no raw `dino1536.f16.npy` exists on disk), raw 1,536-d vs. PCA-768 truth overlap ranges from `76.55%` (`rxrx3`) to `88.99%` (`monet`) at `@15`. Even on `rxrx3` (58% PCA retention), R6's frozen-PCA-768 coordinates score `95.21 / 72.96 / 4.04` against raw 1,536-d truth (within `0.78 / 1.60 / 0.49 pt` of PCA-768 truth). R6 outskirts beat R5 on all four far-novel domains under raw 1,536-d truth with 95% paired bootstrap CIs strictly above zero (`+1.71` to `+3.72 pt` on `wide@400`).
4. **Frozen-$T_0$ denominator isolates truth-window drift:** Unadjusted `wide@10k` on unmoved MONET rows rose spuriously by `+0.66 pt` (`52.85 → 53.51`) after 6 arrivals because `ntop = N // 1000` grew; `wide_t0@10k` (`truth_n = 19,334,153`) removes that inflation (`52.60`, reflecting only genuine `bl250k` interior neighbor competition).

## Hash-Verified Tables (emitted by `scripts/build_v2_tables.py --stage s1`)

### Table S1.1: 103.65M MONET In-Map vs. Inductive Out-of-Sample (`N8` Unseen Images, 3D & 2D)

| Condition | Queries | wide@15 | wide@100 | wide@400 | wide@2k | wide@10k | B@15 | B@100 | B@2k | B@10k | R0.1% | T(15) | C(15) | excess15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D in-map (N6) | 4096 | 99.58 | 98.23 | 93.51 | 84.98 | 68.58 | 10.23 | 20.54 | 23.40 | 28.16 | 39.58 | 0.9897 | 0.9600 | 0.0998 |
| 3D OOS exact (N8) | 4096 | 99.58 | 98.35 | 93.76 | 85.78 | 69.92 | 10.45 | 20.46 | 24.00 | 29.20 | 40.39 | 0.9905 | 0.9639 | 0.0994 |
| 3D OOS pq64-d50 (N8) | 4096 | 99.55 | 98.36 | 93.86 | 85.87 | 70.06 | 9.74 | 19.56 | 23.58 | 29.00 | 40.44 | 0.9907 | 0.9640 | 0.1022 |
| 2D in-map (U05) | 4096 | 99.47 | 98.26 | 93.42 | 84.54 | 60.15 | 9.49 | 20.18 | 23.14 | 24.82 | 34.04 | 0.9634 | 0.9552 | 0.1037 |
| 2D OOS exact (N8) | 4096 | 99.52 | 98.31 | 93.66 | 85.25 | 60.82 | 9.55 | 20.15 | 23.82 | 25.41 | 34.85 | 0.9623 | 0.9609 | 0.1035 |
| 2D OOS pq64-d50 (N8) | 4096 | 99.49 | 98.32 | 93.76 | 85.40 | 60.97 | 8.93 | 19.27 | 23.42 | 25.18 | 34.93 | 0.9625 | 0.9612 | 0.1062 |

### Table S1.2: 103.65M Spatial Clumping, Global Shepard, & 100K Client Placement Fidelity

| Map | Shepard ρ | Depth-8 over64% | Depth-13 over64% | Depth-13 H (bits) | Gap Index | Radial med | 100K top1 same% | 100K ≤1 gap% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 103.65M 3D (N6) | 0.0966 | 98.82 | 42.96 | 16.577 | 0.9380 | 0.2283 | 88.92 | 89.19 |
| 103.65M 2D (U05) | 0.1186 | 98.90 | 41.24 | 16.600 | 0.8745 | 0.2291 | 88.92 | 89.17 |

### Table S1.3: Raw 1,536-d DINOv2 ViT-g vs. Frozen PCA-768 Truth on R5 & R6 (20.25M Pool, Frozen $N_0=19.33\text{M}$)

| Dataset | Truth 1536∩768 @15/@400 | R6 PCA-768 w15 / w400 / B15 | R6 Raw-1536 w15 / w400 / B15 | R5 Raw-1536 w15 / w400 / B15 | Δ(R6-R5) Raw-1536 w400 (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `monet` | 88.99 / 91.93 | 98.78 / 88.11 / 12.83 | 98.62 / 87.84 / 12.49 | 98.62 / 87.84 / 12.49 | -0.00 [-0.01, +0.00] |
| `bl250k` | 88.79 / 91.17 | 98.98 / 83.99 / 11.65 | 98.85 / 83.83 / 11.39 | 98.87 / 83.91 / 11.78 | -0.08 [-1.34, +1.03] |
| `rxrx1` | 77.72 / 84.59 | 98.14 / 85.95 / 6.28 | 98.02 / 85.56 / 6.21 | 98.11 / 83.85 / 5.92 | +1.71 [+0.70, +2.67] |
| `nct_crc` | 85.74 / 90.18 | 99.13 / 91.49 / 11.95 | 99.17 / 91.75 / 11.93 | 98.93 / 91.45 / 11.17 | +0.30 [-0.89, +1.42] |
| `rxrx3` | 76.55 / 83.67 | 95.99 / 74.56 / 4.53 | 95.21 / 72.96 / 4.04 | 94.60 / 71.25 / 3.14 | +1.71 [+0.21, +3.03] |
| `gz2` | 81.97 / 86.86 | 96.45 / 78.44 / 6.33 | 96.34 / 78.39 / 5.83 | 95.83 / 74.67 / 5.16 | +3.72 [+2.35, +5.05] |
| `nih_cxr` | 80.69 / 86.71 | 96.84 / 89.84 / 4.04 | 96.59 / 89.58 / 3.76 | 94.93 / 87.44 / 2.79 | +2.13 [+1.17, +3.25] |

- **Frozen-$T_0$ denominator verification (`MONET`, PCA-768):** Base-only `wide@15/100/400/2000/10000` = `98.7 / 94.99 / 87.8 / 70.85 / 52.85` (`R0.1%=41.42`); after 6 arrivals (20.25M) unadjusted `wide` shifts to `98.78 / 95.15 / 88.11 / 71.33 / 53.51` (`R0.1%=41.27`), while frozen-$T_0$ `wide_t0` stays `98.67 / 94.93 / 87.66 / 70.65 / 52.6` (`R0.1%_t0=41.21`).
