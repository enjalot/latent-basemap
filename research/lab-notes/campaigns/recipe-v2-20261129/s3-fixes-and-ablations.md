# Stage S3: `Recipe v2` Engineering Fixes, Determinism, & Dev Ablations (Freeze Point `Gate G1`)

**Date:** 2026-11-30  
**Frozen `Recipe v2` SHA-256 (`Gate G1`):** `860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831`  
**Artifact:** `<artifacts>/recipe-v2-20261129/s3/summary.json` (`.sha256` verified)  
**Tables:** Generated verbatim by `scripts/build_v2_tables.py --stage s3`.

## Executive Summary & Gate Decisions

### Stage S3.1 Mandatory Engineering Fixes (`tests/test_recipe_v2_s3.py`, 27/27 pytest PASS)
1. **Bitwise-Deterministic GPU Spherical k-Means (`basemap/recipe/centroids.py`):** Replaced non-deterministic CUDA `index_add_` with `argsort(best_i, stable=True)` + segmented `float64` prefix-sum reduction. Verified `100.0%` bitwise-identical centroids across repeated CUDA runs (`0` differing bits).
2. **Direct Float64 Local Gram (`basemap/recipe/place.py`):** Computes `(a_i - a_0)·(a_j - a_0)` and `(a_i - a_0)·(q - a_0)` directly in `float64`, eliminating intermediate FP32 Gram subtraction cancellation. Also fixed a `len(W_uniq) < 2` `inf * 0 = NaN` edge case and upgraded `coranking_metrics` to use `torch.cdist` to eliminate FP32 distance cancellation at small scales.
3. **Scale-Invariant Outskirt Geometry (`basemap/recipe/update.py`, `rooms.py`):** Normalized `shell_margin`, `t0_clearance`, `target_nn`, `radius_clamp`, `dock_gap`, and `clearance_cap` as dimensionless multiples of `r_unit = median(rrad_t0[rmass_t0 > 0])` (with `1.2x` 2D perimeter scaling). Verified `test_update_scale_invariance` in both 2D and 3D across `s ∈ {0.01, 1.0, 100.0}`: identical routing, identical cluster IDs, identical `Qnx15..400`/`T15`/`C15`, and `Y_s == s * Y_1` (`rtol=1e-5`).
4. **Per-Component Mutual-5NN Routing + Hubness-Aware Signals + Container IDs (`update.py`, `__main__.py`):** Partitioned `C_nc` on its positive-cosine mutual-5NN graph before routing so mixed batches route familiar, near-novel, and multiple OOD domains independently. Added CSLS anti-hubness (`c15_hub_r`), local $T_0$ coarse-radius ratio (`d15_t0 / rad15_t0`), and `uniq_top1_ratio` hub-collapse tracking. Fixed `step_update` container IDs (`interior_1c` inherits nearest $T_0$ container with giant splitting `>2.5x` median; outskirt islands get dedicated container IDs).
5. **Overloaded Existing-Cell Child Splitting + 500K Subsample Pre-Screen (`update.py`):** Ported `overload_factor = 2.0` child splitting (`max(2.0 * med_mass, 512)`, `added >= 0.5 * old_mass`, `2..8` children chained inside parent's `0.45` ball on the old side of majority-side placement) keeping **100.0% of existing $T_0$ rows and centroids bitwise untouched**, plus a `500,000`-row uniform pre-screen for arrivals `> 1,000,000` rows.

### Stage S3.2 Dev Ablation Gate Decisions (Strictly Dev Data)
- **Ablation S3-A (`G-PLACE` — Micro-Bead Clumping): REJECT `A1`/`A2`, KEEP `A0` (`clump_mode='none'`).** Switching the top layout to `DREAMS-openTSNE` already reduced depth-13 `over64_share` to `15.21%` (MONET 19.3M 3D) and `3.62%` (MiniLM 84.7M 3D) vs. `42.96%` on legacy 3D `N6`. Radial power `A1` and directional Voronoi `A2` cut clumping further (`7.76%`/`3.25%` on MONET 3D) but traded `-0.48` to `-3.01 pt` on `wide@400` and `B@100`, missing `G-PLACE`'s `<= 0.30 pt` loss bound.
- **Ablation S3-B1 (`G-SURG-B1` — Anchored SMACOF Relaxation): REJECT `relax=60`, KEEP `interior_anchor_relax_steps=0`.** Across Tier 1 1-shot, Tier 1 8-wave, and `bl250k`, 60-step anchored SMACOF averaged `-0.05 pt` on `wide@100..400` (worst `-0.42 pt` on `bl250k`). Dev hubness diagnostics cleanly separated interior `bl250k` (`interior_1c`) from coastal `rxrx1` (`far_ratio=5.556, rad_ratio=1.444, uniq=0.059`) and `rxrx3` (`far_ratio=9.101, rad_ratio=1.556, uniq=0.034`).
- **Ablation S3-B2 (`G-SURG-B2` — Chained `nested-4m` `c99-18-15`): ADOPT (`adopt_nested_4m=True`).** On 19.33M MONET, nested `c99-18-15` (`1.77M` nested children under `262K` `c18` parents) beat flat `c20` (`1.05M` centroids) at **every single scale** (`wide@15 +0.55`, `wide@100 +2.45`, `wide@400 +2.73`, `wide@2k +2.34`, `wide@10k +1.77`, `B@15 +0.36`, `B@10k +1.49`) AND beat flat `c18` by **`+6.04 pt` on `B@15`** (`19.28` vs. `13.24`) while shrinking the client PQ64 index by **`4.0x`** (`16.78 MB` vs. `67.11 MB`).
- **Ablation S3-C (Cross-Encoder Text Margin & 3-Seed Dev Check): KEEP `fit_all_margin_mode='raw'`, `fit_all_margin=0.033`.** On `OpenAlex 4M` Dev (`med_cos1=0.6664`), `raw=0.033` achieved `0.00%` familiar leakage and `80.62%` withheld-domain recall (matching `rel=0.10` while higher relative thresholds dropped recall to `61.73%`), and `0.00%` familiar leakage on Tier 1 MONET Dev. Three-seed Dev checks (`0, 1, 2`) showed tight seed stability on both OpenAlex 4M Dev (`nov wide@400: 45.60–46.73`) and Tier 1 MONET Dev (`nov wide@400: 85.75–86.77`, `old wide@400: 87.78–87.81`).

## Verified Tables (Emitted by `scripts/build_v2_tables.py --stage s3`)

### Table S3.1: Ablation S3-A — Micro-Bead Clumping vs. Neighborhood Preservation (Gate `G-PLACE`)

| Space | Dim | Arm (`clump_mode`) | wide@15 | wide@100 | wide@400 | B@15 | B@100 | d13 over64% | Gap Index | Radial med |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `monet_19m` | 3D | `A0` (`none`) | 98.81 | 94.92 | 88.46 | 13.24 | 24.24 | 15.21 | 0.8235 | 0.2235 |
| `monet_19m` | 3D | `A1` (`radial_power`) | 98.70 | 94.74 | 87.98 | 13.20 | 23.73 | 7.76 | 0.8218 | 0.3563 |
| `monet_19m` | 3D | `A2` (`voronoi_power`) | 98.15 | 93.43 | 86.43 | 12.66 | 21.88 | 3.25 | 0.8164 | 0.6963 |
| `monet_19m` | 2D | `A0` (`none`) | 98.71 | 94.61 | 87.92 | 12.34 | 23.97 | 32.95 | 0.7142 | 0.2196 |
| `monet_19m` | 2D | `A1` (`radial_power`) | 98.58 | 94.31 | 87.43 | 12.35 | 23.53 | 25.56 | 0.7123 | 0.3143 |
| `monet_19m` | 2D | `A2` (`voronoi_power`) | 98.23 | 93.48 | 85.91 | 12.07 | 22.22 | 15.40 | 0.7053 | 0.5222 |
| `minilm_84m_dev` | 3D | `A0` (`none`) | 97.42 | 88.87 | 76.52 | 9.46 | 14.15 | 3.62 | 0.8300 | 0.2583 |
| `minilm_84m_dev` | 3D | `A1` (`radial_power`) | 97.35 | 88.56 | 76.34 | 9.22 | 14.05 | 1.97 | 0.8284 | 0.3739 |
| `minilm_84m_dev` | 3D | `A2` (`voronoi_power`) | 96.11 | 86.84 | 73.51 | 8.71 | 13.18 | 0.63 | 0.8207 | 0.7501 |
| `minilm_84m_dev` | 2D | `A0` (`none`) | 97.32 | 88.70 | 76.24 | 8.97 | 14.01 | 17.86 | 0.7194 | 0.2550 |
| `minilm_84m_dev` | 2D | `A1` (`radial_power`) | 97.19 | 88.50 | 76.05 | 8.98 | 13.93 | 13.72 | 0.7180 | 0.3387 |
| `minilm_84m_dev` | 2D | `A2` (`voronoi_power`) | 96.27 | 87.32 | 74.28 | 8.45 | 13.44 | 6.15 | 0.7101 | 0.5586 |

- **Gate `G-PLACE` Decision:** Chosen `A0` (`clump_mode=none`).

### Table S3.2: Ablation S3-B1 — Anchored SMACOF Relaxation (0 vs. 60 Steps, Gate `G-SURG-B1`)

| Dev Benchmark | Arm | wide@15 | wide@100 | wide@400 | B@15 | B@100 | B@400 | Δw100 / Δw400 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 1-shot (novel) | `relax=0` | 98.25 | 93.65 | 86.29 | 11.73 | 23.29 | 24.60 | — |
| Tier 1 1-shot (novel) | `relax=60` | 98.19 | 93.85 | 86.16 | 11.85 | 23.26 | 24.48 | +0.20 / -0.13 |
| Tier 1 8-wave (novel) | `relax=0` | 97.70 | 94.89 | 85.56 | 7.26 | 18.28 | 26.26 | — |
| Tier 1 8-wave (novel) | `relax=60` | 97.65 | 95.03 | 85.74 | 7.49 | 18.40 | 26.33 | +0.14 / +0.18 |
| bl250k single arrival | `relax=0` | 98.53 | 93.80 | 85.21 | 12.17 | 21.89 | 21.07 | — |
| bl250k single arrival | `relax=60` | 98.74 | 93.51 | 84.79 | 12.23 | 21.73 | 20.78 | -0.29 / -0.42 |

- **Gate `G-SURG-B1` Decision:** `adopt_b1_relax=False` (`mean_mid_gain=-0.05`, `worst_delta=-0.42`).

### Table S3.3: Ablation S3-B2 — Chained `nested-4m` (`c99-18-15`) vs. Flat `c18` & `c20` on MONET 19.33M

| Hierarchy | Searchable Centroids | Client PQ64 (MB) | wide@15 | wide@100 | wide@400 | wide@2k | wide@10k | B@15 | B@10k | R0.1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat `c18-15` | 262,144 | 16.78 | 98.81 | 94.92 | 88.46 | 75.86 | 57.17 | 13.24 | 42.60 | 44.21 |
| Flat `c20-18-15` | 1,048,576 | 67.11 | 98.65 | 92.26 | 85.52 | 73.35 | 55.38 | 18.92 | 41.17 | 42.90 |
| Nested `c99-18-15` | 262,144 (+1,769,088 nested) | 16.78 | 99.20 | 94.71 | 88.25 | 75.69 | 57.15 | 19.28 | 42.66 | 44.21 |

- **Gate `G-SURG-B2` Decision:** `adopt_nested_4m=True` (client PQ64 shrink `4.0x` vs. flat `c20`).

### Table S3.4: Ablation S3-C — Cross-Encoder `fit_all` Margin Sweep & 3-Seed Dev Verification

| Mode | Param | OA4M eff thr | OA4M fam leak% | OA4M nov recall% | MONET eff thr | MONET fam leak% | MONET nov recall% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 0.033 | 0.0330 | 0.00 | 80.62 | 0.0330 | 0.00 | 77.39 |
| `relative` | 0.100 | 0.0334 | 0.00 | 80.62 | 0.0123 | 0.00 | 79.46 |
| `relative` | 0.120 | 0.0400 | 0.00 | 78.73 | 0.0148 | 0.00 | 79.40 |
| `relative` | 0.150 | 0.0500 | 0.00 | 74.31 | 0.0185 | 0.00 | 79.20 |
| `relative` | 0.180 | 0.0600 | 0.00 | 69.00 | 0.0222 | 0.00 | 78.81 |
| `relative` | 0.220 | 0.0734 | 0.00 | 61.73 | 0.0272 | 0.00 | 78.10 |

| Dev 3-Seed Verification | Seed | Old wide@400 | Familiar wide@400 | Novel wide@15 | Novel wide@400 | Novel B@15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex 4M Dev | 0 | 51.55 | 51.92 | 82.61 | 46.73 | 8.89 |
| OpenAlex 4M Dev | 1 | 51.55 | 51.80 | 82.32 | 45.60 | 9.10 |
| OpenAlex 4M Dev | 2 | 51.54 | 51.81 | 82.25 | 46.64 | 8.69 |
| Tier 1 MONET Dev | 0 | 87.80 | 88.95 | 98.25 | 86.29 | 11.73 |
| Tier 1 MONET Dev | 1 | 87.78 | 88.92 | 98.10 | 85.75 | 11.52 |
| Tier 1 MONET Dev | 2 | 87.81 | 88.90 | 98.24 | 86.77 | 12.14 |

- **Gate `G1` Frozen `Recipe v2` Choices:** `{"adopt_nested_4m": true, "clump_mode": "none", "fit_all_margin": 0.033, "fit_all_margin_mode": "raw", "hubness_aware_outskirts": true, "interior_anchor_relax_steps": 0, "outskirt_scale_invariant": true, "overload_child_split": true, "per_component_routing": true, "prescreen_500k": true, "top_dreams_lam": 0.03, "top_layout": "dreams_opentsne", "top_perplexity": 30.0}`
