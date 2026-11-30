# Latent Basemap Recipe v2 — Comprehensive Validation Campaign Report (Stages S1–S6)

**Dates:** 2026-11-29 to 2026-11-30  
**Machine:** Single-GPU Linux workstation (RTX PRO 4500 32 GiB, 24 vCPU, 128 GiB RAM)  
**Code Worktree:** `<repo>` (branch `recipe-v2-20261129`)  
**Scratch & SHA-256 Verified Artifacts:** `<artifacts>/recipe-v2-20261129/` (`14 GiB` total)  
**Locked Recipe Hash (`Gate G1`):** `FROZEN_RECIPE_V2_SHA256 = 860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831`  
**Plan:** `guides/plan-basemap-recipe-v2-20261129.md`

---

## Executive Summary

This campaign executed a six-stage, pre-registered, paper-grade validation of `basemap.recipe` (v2) spanning metrology and zero-rebuild audits (**S1**), network-free top-level layout benchmarking (**S2**), surgery hardening, Dev ablations, and `Gate G1` freeze (**S3**), strict 1:1 external static and incremental baselines (**S4**), a sealed multi-seed vision/text/104M-CLI confirmation matrix under the locked `FROZEN_RECIPE_V2_SHA256` (**S5**), and literature-bank completion plus self-contained package promotion (**S6**).

### Headline Wins

1. **Zero-Rebuild Metrology & Raw-Space Validity (Stage S1):**
   - Inductive out-of-sample placement (`N8`, 4,096 unseen images) matches in-map quality on the flagship 103.65M MONET map (`3D wide@400: 93.76 vs 93.51`; `2D: 93.66 vs 93.42`), and lightweight client `pq64-d50` lookup matches exact OOS within `<= 0.14 pt` on `wide@k` (`3D OOS w@400 = 93.86`).
   - Scoring against raw 1,536-d DINOv2 ViT-g embeddings confirms that Round 6 far-novel outskirts produce statistically significant gains in raw feature space (`gz2 +3.72 pt`, `nih_cxr +2.13 pt`, `rxrx1 +1.71 pt`, `rxrx3 +1.71 pt` on `wide@400`, all 95% CIs strictly positive). Freezing the $T_0$ denominator (`wide_t0`) eliminates post-arrival base drift artifacts.
2. **Network-Free 3D & 2D Top Layout Replaces 3-Hour GPU Neural `N6` (`315×` Faster, Stage S2.3):**
   - While pre-registered 3D `umap-learn 0.6` finalists missed `G-TOP` on `wide@2k–10k`, a single zero-tuning follow-up using **3D Barnes-Hut `DREAMS-openTSNE`** (`perplexity=30, lam=0.03`, `33–35 s` on CPU) **passed every `G-TOP` criterion across all four `N6` corpora**, beating the 3-hour GPU `N6` trainer on every corpus (`MONET 103.65M 3D wide@10k: 72.77 vs 68.58`, `3.18×` higher Shepard $\rho$; `fineweb-jina: +3.65 pt`; `jina30m: +4.86 pt`; `openalex 18.27M: +2.49 pt`).
   - In 2D, `DREAMS-openTSNE` (`14–53 s` CPU) beats legacy 2D `U05` by `+9.12 pt` on 103.65M `wide@10k` (`69.27 vs 60.15`) and even exceeds 3D `N6` on `wide@2k–10k` across all four corpora.
3. **Decisive 1:1 Static & Incremental Dominance Over External Baselines (Stage S4):**
   - On strict 1:1 4M data parity (`monet4m`, `minilm4m`, `openalex4m` × 3D & 2D × 3 seeds), `basemap.recipe v2` (`74–101 s`) beats `h-NNE` (CVPR 2022), `umap-learn 0.6` full 4M, `cuML GPU UMAP` (`nnd+spec500` and `exact15+r2000`), raw `LAMP` (Joia 2011), `Parametric UMAP`, and `ParamRepulsor` (NeurIPS 2024) by **`+6.3` to `+40.1 pt`** on `wide@400` and **`+5.6` to `+19.3 pt`** on `B@15` (every 1,000-bootstrap 95% CI strictly positive).
   - At **18M–20M corpus scale (`MONET 19.33M` & `OpenAlex 18.27M`)**, `basemap.recipe v2` completes cleanly in bounded streaming memory (`MONET 19.33M 3D: wide@400 = 88.46, T(15) = 0.9958`), whereas **both `cuML GPU UMAP` (`28–30 GiB` VRAM OOM) and `h-NNE` (96 GiB RAM cgroup OOM) fail on both corpora**.
   - On **incremental updates (`Tier 1 19.33M`, `bl250k`, `rxrx1`, 3 seeds)**, `Recipe v2` keeps **`100.0%` of $T_0$ bitwise unmoved (`0.000 r_unit` drift)** while beating frozen append by `+5.46 pt` (Tier 1), `+2.65 pt` (`bl250k`), and **`+34.23 pt` (`rxrx1`, `11.0× B@15`, `10.0 s`)**. Continual Parametric MLP with coordinate-distillation replay ($\lambda \in \{1, 10, 100\}$) suffers catastrophic `-44` to `-60 pt` forgetting on `old wide@400` (`0.59–2.45 r_unit` drift), and `UMAP 0.6 + LION ring` loses `-29.2` to `-54.3 pt` on arriving `wide@400`.
4. **Sealed Confirmation Across Vision, Native Text, and 103.65M -> 106.03M End-to-End CLI (Stage S5):**
   - **Vision 7-dataset Fwd+Rev (`MONET 19.33M`, 3D & 2D, 3 seeds):** Max order spread `1.10 pt` (3D) / `1.90 pt` (2D); `max_occ <= 5,906`; `100.0%` $T_0$ bitwise unmoved; GPU replay **100.0% bitwise identical (`max_diff = 0.0`)**.
   - **Unseen arrivals & 4-way mixed batch:** Hubness-aware outskirt gate catches `Quick, Draw!` hub collapse (`uniq_top1 = 0.121`) automatically; native 1,152-d `SigLIP 2` works zero-shot; a single mixed `apply_arrival` call cleanly separates familiar MONET (`98.5%` inside), `bl250k` (`99.97%` interior), `gz2` (`99.94%` coastal island), and `nih_cxr` (`100.0%` distinct coastal island, `119.56 r_unit` 3D / `191.54 r_unit` 2D separation).
   - **Native-encoder text surgery:** `OpenAlex 18.27M` chronological (`<2023` + 3 annual waves, `224.0 s`) matches full rebuild within `0.35 pt` (`67.17 vs 67.52` `new w@400`) with `100.0%` $T_0$ unmoved; `MiniLM 42M` (`41.96M` Wikipedia + 5 sequential arrivals) completes all 5 arrivals in `42.4 s` total.
   - **103.65M -> 106.03M `python -m basemap.recipe` CLI (3D & 2D):** Full CLI pipeline (`top --dreams` in `46.7 s` 3D / `45.7 s` 2D, 100K `pq64-d50` `query` in `95.5 s` / `98.3 s`, 8 sequential `world104` `update` calls) holds `100.0%` SHA-256 bitwise immutability on all `103,649,675` base coordinates and cuts NIH peak cell occupancy **`2.01×`** (`41,603 -> 20,689`, `3.17×` below the `65,535` `u16` limit).

### Honest Misses, Rejected Hypotheses & Caveats

- **Pre-registered S2.2 3D `umap-learn 0.6` finalists missed `G-TOP`:** Both `u06_rec_adam_k30_m0.3` and `u06_dreams_t0.05` trailed 3-hour `N6` by `-2.59` to `-6.32 pt` on `wide@10k`. The gap was closed only in the S2.3 follow-up via 3D Barnes-Hut `DREAMS-openTSNE`.
- **Two Stage S3 Dev hypotheses were rejected by their pre-registered gates:**
  - `S3-A` (`A1 radial_power`, `A2 voronoi_power`) reduced depth-13 clumping at the cost of `-0.48` to `-3.01 pt` on `wide@400` and failed `G-PLACE`; `clump_mode="none"` (`A0`) was kept.
  - `S3-B1` (60-step anchored SMACOF relaxation on new interior coarse anchors) yielded `-0.05 pt` mean mid-range gain (`worst_delta = -0.42 pt` on `bl250k`) and was rejected (`interior_anchor_relax_steps = 0`).
- **Stage S4 `wide@10k` & `cuml_exact15` caveats:** `ParamRepulsor` (NeurIPS 2024) edges `Recipe v2` by `+1.5` to `+2.0 pt` on 3D `wide@10k` across the three 4M corpora, while trailing by `-6.3` to `-18.1 pt` on `wide@400` and `3×–8×` lower `B@15`. On `monet4m 3D`, `cuML GPU UMAP (exact15+r2000)` failed pre-patch with a `ValueError` on duplicate-vector col-0 self-ties (patched in `s4_workers.py` for all remaining 5 slices).
- **Stage S4 `LAMP 0.45-bounded` parity at `wide@400`:** Clamping Joia et al.'s `LAMP` inside our `0.45 * 1-NN_gap` ball recovers `wide@400` parity (within `0.05 pt`), though `micro_source10` still beats bounded `LAMP` on every space and dimension on `wide@15` (`+0.13–1.15 pt`) and OOS `B@15` (`+0.24–1.08 pt`).
- **Stage S5.1b dataset availability:** `Places365` (`1.80M`) and `Met` embeddings are not materialized on disk under `/data` or `/data2` on the workstation and are explicitly recorded as absent rather than fetched or mocked.
- **Stage S5.2a `OpenAlex` 3-subfield withheld trade-off:** `Recipe v2` trails full 18.27M rebuild by `-5.77 pt` on `new wide@400` (`64.82 vs 70.59`), while **beating full rebuild on all three 15-NN semantic purity metrics** (`field +3.55 pt`, `subfield +4.83 pt`, `topic +2.09 pt`).

---

## Locked `FROZEN_RECIPE_V2` Configuration (`Gate G1`)

Frozen in `basemap/recipe/config.py` at the end of Stage S3 prior to any Stage S4 or S5 confirmation run, and verified by `scripts/build_v2_tables.py` on every S4 and S5 JSON summary:

```json
{
  "adopt_nested_4m": true,
  "clump_mode": "none",
  "fit_all_margin": 0.033,
  "fit_all_margin_mode": "raw",
  "hubness_aware_outskirts": true,
  "interior_anchor_relax_steps": 0,
  "outskirt_scale_invariant": true,
  "overload_child_split": true,
  "per_component_routing": true,
  "prescreen_500k": true,
  "top_dreams_lam": 0.03,
  "top_layout": "dreams_opentsne",
  "top_perplexity": 30.0
}
```
`FROZEN_RECIPE_V2_SHA256 = 860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831`

---

## Per-Stage Learning Pages & Literature Bank

### Per-Stage Campaign Reports
- **Stage S1:** [s1-metrology-and-audits.md](s1-metrology-and-audits.md) — Metrology overhaul (`score.py`, `diagnostics.py`, CLI `score`), 103.65M OOS audit, raw 1,536-d DINOv2 truth audit, frozen-$T_0$ verification.
- **Stage S2:** [s2-top-benchmark.md](s2-top-benchmark.md) — 8-family Dev top-layout screen, full-row S2.2 finalist confirmation, S2.3 3D Barnes-Hut `DREAMS-openTSNE` `G-TOP` breakthrough.
- **Stage S3:** [s3-fixes-and-ablations.md](s3-fixes-and-ablations.md) — Surgery hardening (scale-invariant outskirts, hubness-aware per-component routing, `overload_factor=2.0` child splitting, 500K pre-screen, bitwise-deterministic GPU spherical k-means), Dev ablations `S3-A`/`S3-B1`/`S3-B2`/`S3-C`, `Gate G1` freeze.
- **Stage S4:** [s4-external-baselines.md](s4-external-baselines.md) — `T6-v2` LAMP, strict 1:1 4M static+OOS baselines (3 seeds + 1,000-bootstrap CIs), 18M–20M OOM head-to-head, 5-arm incremental/continual update benchmark.
- **Stage S5:** [s5-confirmation-matrix.md](s5-confirmation-matrix.md) — Sealed multi-seed vision Fwd+Rev, unseen suite, 4-way mixed batch, `OpenAlex 18.27M` & `MiniLM 42M` native text surgery, 103.65M -> 106.03M end-to-end CLI (3D & 2D).

### Stage S6 Literature Bank Additions (`research/markdowns/`, indexed in `research/README.md`)
*(Numbers `0323`–`0330` were already occupied by an earlier 2026-11-30 session; per the plan's collision rule, new notes were added as `0331`–`0340`.)*
- **Expanded:** `0236-h-nne.md`, `0261-dreams-global-regularization.md`
- **Added:** `0331-landmark-mds-isomap.md`, `0332-plmp-loch-piecewise-linear-dr.md`, `0333-lion-tsne-outlier-oos.md`, `0334-fujiwara-streaming-dr.md`, `0335-mental-map-overlap-removal.md`, `0336-bubble-and-voronoi-treemaps.md`, `0337-lof-and-stream-novelty-clustering.md`, `0338-dynamic-drift-vector-indexes.md`, `0339-umap-06-recursive-coarsening.md`, `0340-sedlmair-2d-vs-3d-scatterplots.md`

---

## Stage S6 Promoted `basemap/recipe/` Package & Verification

Promoted into `<repo>/basemap/recipe/` with zero dependency on `experiments/`:
- `basemap/recipe/dreams.py` — `dreams_opentsne_positions` (2D FFT & 3D Barnes-Hut `DREAMS-openTSNE`, default `top --dreams` backend).
- `basemap/recipe/client.py` — `build_client_index` (`pq64-d50` + optional `nested-4m`) and `query_client_positions` inductive OOS placement (`client` and `query` CLI subcommands).
- `basemap/recipe/train_top.py` — Standalone optional `TopCentroidMLP` / `train_top_mlp` with zero campaign imports.
- `basemap/recipe/config.py` — `FROZEN_RECIPE_V2` / `FROZEN_RECIPE_V2_SHA256` default in `load_update_settings(None)`.
- `basemap/recipe/__main__.py` & `basemap/recipe/rooms.py` — GPU `space_rooms` in `step_rooms`, `MiniBatchKMeans` for `micro_cells` when `len(live) > 300_000` (eliminating the >30-min CPU hang on 1M-centroid 104M maps), `top --dreams`, `client`, `query`, `score`, and `update` CLI subcommands.
- **Test suite (`tests/test_recipe_v2_promotion.py` + existing tests):** `PYTHONPATH=. pytest -q tests/` -> **`32 passed in 24.15s`**.

---

## Resource Accounting & Provenance

- **GPU Ledger (`<artifacts>/recipe-v2-20261129/ledger.jsonl`):**
  - Stage S1: `0.40 h` (`1,450.1 s`, 2/2 ok)
  - Stage S2: `2.26 h` (`8,108.5 s` ok + `21.9 s` err, 3/4 ok)
  - Stage S3: `1.90 h` (`1,272.7 s` ok + `5,571.6 s` err before import fix, 1/2 ok)
  - Stage S4: `2.03 h` logged (`3,724.2 s` ok + `3,590.5 s` err across 5 logged entries, plus `~3.0 h` pre-OOM S4.1–S4.3 run before the `h-NNE` 96 GiB OOM killed the parent unit prior to `OOMPolicy=continue`)
  - Stage S5: `4.62 h` (`16,635.0 s`, 3/3 ok)
  - **Total logged GPU time:** `11.22 h` (`8.66 h` ok + `2.55 h` retried err; `~14.2 GPU-h` including pre-OOM S4.1–S4.3 chunk), well under the `20 GPU stage-hours` cap.
- **Scratch & Disk Footprint:** `14 GiB` total under `<artifacts>/recipe-v2-20261129/` (`env 527M`, `s1 2.3G`, `s2 727M`, `s3 2.3G`, `s4 3.8G`, `s5 4.0G`) — well within the `100 GiB` budget; `/data` and `/data2` remained `> 399 GiB` / `> 548 GiB` free throughout.
- **Hardware & Safety Gates:** Zero `nvidia_uvm`, `soft lockup`, or `general protection` alerts; 26 GiB VRAM cap and 96 GiB RAM cgroup cap enforced on every GPU/baseline job; zero SHA-256 provenance mismatches.

---

## Complete Verified Quantitative Tables (Emitted Verbatim by `scripts/build_v2_tables.py --stage all`)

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

> Verified locked `FROZEN_RECIPE_V2_SHA256 = 860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831` on `s5/summary.json`.

### Table S5.1a: Vision 7-Dataset Sequential Confirmation on `MONET 19.33M` (Forward + Reverse, 3D & 2D, 3 Seeds)

| Dim | Dataset | Fwd w@15 | Fwd w@400 | Fwd w@10k | Fwd B@15 | Fwd wide_t0@400 | Rev w@400 | Order Spread (w@400) | Intra PCA-768 / DINO-1536 w@400 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D | `bl250k` | 96.94 | 75.29 | 28.95 | 11.59 | 27.81 | 75.08 | 0.21 | 16.62 / 16.33 |
| 3D | `rxrx1` | 94.86 | 72.18 | 39.97 | 6.61 | 0.00 | 72.16 | 0.02 | 6.35 / 6.25 |
| 3D | `nct_crc` | 97.16 | 83.00 | 41.65 | 11.66 | 0.02 | 81.90 | 1.10 | 9.37 / 9.41 |
| 3D | `prelinger` | 94.73 | 66.67 | 18.83 | 8.42 | 30.59 | 67.37 | 0.70 | — (no 1536d) |
| 3D | `rxrx3` | 88.88 | 57.37 | 28.92 | 4.22 | 0.08 | 56.95 | 0.42 | 6.32 / 5.96 |
| 3D | `gz2` | 91.56 | 64.29 | 28.57 | 6.01 | 2.02 | 64.31 | 0.02 | 7.01 / 6.74 |
| 3D | `nih_cxr` | 88.41 | 75.10 | 37.39 | 3.94 | 0.01 | 75.11 | 0.01 | 3.49 / 3.40 |
| 2D | `bl250k` | 96.44 | 70.32 | 25.60 | 11.09 | 24.08 | 71.11 | 0.79 | 15.96 / 15.72 |
| 2D | `rxrx1` | 94.18 | 69.33 | 32.63 | 5.95 | 0.00 | 68.70 | 0.63 | 6.01 / 5.90 |
| 2D | `nct_crc` | 94.86 | 80.73 | 40.65 | 10.53 | 0.77 | 80.21 | 0.52 | 8.95 / 9.01 |
| 2D | `prelinger` | 94.26 | 56.24 | 16.55 | 7.98 | 30.01 | 54.34 | 1.90 | — (no 1536d) |
| 2D | `rxrx3` | 88.77 | 56.24 | 27.79 | 4.08 | 0.08 | 55.55 | 0.69 | 6.25 / 5.89 |
| 2D | `gz2` | 90.73 | 62.46 | 26.36 | 5.22 | 2.01 | 62.49 | 0.03 | 6.78 / 6.55 |
| 2D | `nih_cxr` | 87.27 | 74.17 | 36.25 | 3.28 | 0.00 | 74.20 | 0.03 | 3.41 / 3.31 |

- **Invariants:** 3D max order spread `wide@400 = 1.10 pt`, 2D max order spread `1.90 pt`; max cell occupancy `<= 5,906` (`<< 65,535`); 100.0% $T_0$ bitwise unmoved (`3D=True`, `2D=True`); GPU replay bitwise determinism: `bl250k max_diff=0.0`, `rxrx1 max_diff=0.0`.

### Table S5.1b: Unseen Arrival Suite (`Quick, Draw!` 517.5K & Native 1,152-d `SigLIP 2` 2.01M+1.08M, 3 Seeds)

| Unseen Arrival | Dim | Base Old w@400 | Arr w@15 | Arr w@400 | Arr w@10k | Arr B@15 | Arr wide_t0@400 | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Quick, Draw!` (`517.5K`) | 3D | 75.68 | 94.23 | 59.89 | 17.87 | 11.11 | 0.17 | hub collapse caught (`uniq_top1=0.121`) |
| `Quick, Draw!` (`517.5K`) | 2D | 74.57 | 93.84 | 57.74 | 16.31 | 9.99 | 0.00 | hub collapse caught (`uniq_top1=0.121`) |
| `SigLIP 2` (`2.01M + 1.08M BL`) | 3D | 57.87 | 76.76 | 39.84 | 9.40 | 11.83 | 0.02 | native 1,152-d vision-language |
| `SigLIP 2` (`2.01M + 1.08M BL`) | 2D | 54.27 | 75.40 | 38.27 | 8.75 | 10.76 | 0.08 | native 1,152-d vision-language |
| `Places365` & `Met` | — | — | — | — | — | — | — | not materialized on disk (`/data`, `/data2`) |

### Table S5.1c: 4-Way Mixed Batch Single-Call Routing (`200K fam MONET + 100K bl250k + 100K gz2 + 100K nih_cxr`, 3 Seeds)

| Dim | Slice | Outside $T_0$ $r_{95}$% | w@15 | w@400 | w@10k | B@15 | `gz2`–`nih_cxr` Island Sep ($r_{\text{unit}}$) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D | `old` | — | 96.89 | 80.99 | 42.87 | 13.01 | — |
| 3D | `familiar_monet` | 1.49% | 96.24 | 81.28 | 43.14 | 19.00 | — |
| 3D | `bl250k` | 0.03% | 97.33 | 77.51 | 28.60 | 17.32 | — |
| 3D | `gz2` | 99.94% | 95.77 | 70.18 | 35.77 | 8.15 | — |
| 3D | `nih_cxr` | 100.00% | 82.97 | 67.98 | 26.43 | 3.21 | 119.56 |
| 2D | `old` | — | 96.49 | 80.31 | 40.64 | 12.08 | — |
| 2D | `familiar_monet` | 1.37% | 96.08 | 80.79 | 40.85 | 17.48 | — |
| 2D | `bl250k` | 0.03% | 96.97 | 72.55 | 25.08 | 16.56 | — |
| 2D | `gz2` | 99.76% | 95.37 | 67.14 | 31.79 | 7.57 | — |
| 2D | `nih_cxr` | 100.00% | 80.06 | 66.34 | 25.36 | 2.79 | 191.54 |

### Table S5.2a: Native-Encoder Text Surgery — `OpenAlex 18.27M` Chronological & 3-Subfield Withheld (3D, 3 Seeds)

| Scenario | Arm | Wall (s) | $T_0$ Unmoved | Old w@400 | New w@15 | New w@400 | New B@15 | New Field@15 | New Subfield@15 | New Topic@15 |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chronological (`<2023` + 3 annual waves) | **`Recipe v2` Surgery** | 224.0 | 100.0% | 66.21 | 92.98 | 67.17 | 10.47 | 57.75 | 41.25 | 33.26 |
| Chronological (`<2023` + 3 annual waves) | Full 18.27M Rebuild | full | 0.0% | 66.39 | 94.20 | 67.52 | 13.09 | 58.23 | 41.95 | 33.70 |
| 3-Subfield Withheld (`665.7K`) | **`Recipe v2` Surgery** | 52.5 | 100.0% | 66.65 | 92.69 | 64.82 | 9.81 | 68.82 | 57.06 | 35.91 |
| 3-Subfield Withheld (`665.7K`) | Full 18.27M Rebuild | full | 0.0% | 67.04 | 94.50 | 70.59 | 12.61 | 65.27 | 52.23 | 33.82 |

### Table S5.2b: Native-Encoder Text Surgery — `MiniLM 42M` (`wiki-minilm` 41.96M + 5 Sequential Arrivals, 3D, 3 Seeds)

| Domain | Rows | w@15 | w@400 | w@10k | B@15 | wide_t0@400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wikipedia-en` (base $T_0$, 100.0% unmoved) | 41,963,755 | — | 55.19 | 15.51 | — | — |
| `code` | 50,000 | 87.41 | 48.00 | 10.03 | 17.66 | 10.56 |
| `bluesky` | 500,000 | 81.94 | 49.00 | 16.00 | 11.12 | 13.51 |
| `danish` | 23,084 | 88.91 | 67.89 | 30.49 | 7.54 | 5.36 |
| `latin` | 50,000 | 84.25 | 54.35 | 30.63 | 5.29 | 3.97 |
| `cebuano` | 3,537 | 94.34 | 79.30 | 8.59 | 22.44 | 8.11 |

- **Total wall time for all 5 sequential arrivals on 41.96M base:** `42.4 s` (`t0_bitwise_unmoved_all=True`).

### Table S5.3: 103.65M MONET End-to-End `python -m basemap.recipe` CLI Confirmation (3D & 2D, Base + 8 `world104` Collections -> 106.00M Rows)

| Dim | Base Rows -> Final Rows | `top --dreams` (s) | Base In w@400 / w@10k / B@15 | Base OOS `pq64-d50` w@400 / w@10k / B@15 | 100K Client `query` (s) | Base Max Occ -> Final Max Occ | 103.65M Bitwise Unmoved |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 3D | 103,649,675 -> 106,028,696 | 46.7 | 93.46 / 73.75 / 10.57 | 93.92 / 74.99 / 9.91 | 95.5 | 869 -> 20,689 | 100.0% (SHA-256 eq) |
| 2D | 103,649,675 -> 106,028,696 | 45.7 | 93.42 / 71.59 / 9.63 | 93.69 / 72.56 / 8.93 | 98.3 | 869 -> 20,689 | 100.0% (SHA-256 eq) |

| Step | Collection | Rows Added | 3D Centroids Added / Wall (s) / Max Occ | 2D Centroids Added / Wall (s) / Max Occ |
| ---: | --- | ---: | ---: | ---: |
| 1 | `bl` | 1,080,814 | +12,298 / 310.0s / 869 | +12,298 / 316.0s / 869 |
| 2 | `gz2` | 208,563 | +3,555 / 74.7s / 1,753 | +3,555 / 70.8s / 1,753 |
| 3 | `nct_crc` | 100,000 | +1,135 / 40.4s / 6,221 | +1,135 / 40.0s / 6,221 |
| 4 | `nih_cxr` | 100,908 | +152 / 41.6s / 20,689 | +152 / 41.5s / 20,689 |
| 5 | `prelinger` | 23,125 | +240 / 9.9s / 20,689 | +240 / 10.0s / 20,689 |
| 6 | `quickdraw` | 517,500 | +7,150 / 130.6s / 20,689 | +7,150 / 130.5s / 20,689 |
| 7 | `rxrx1` | 125,510 | +1,624 / 39.0s / 20,689 | +1,624 / 39.1s / 20,689 |
| 8 | `rxrx3` | 222,601 | +2,794 / 61.0s / 20,689 | +2,794 / 60.7s / 20,689 |

