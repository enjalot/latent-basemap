# S0: Audits, Staging, Embedding, and Frozen PCA-768 Check

**Completed:** 2026-11-23 07:54 UTC.
**Code:** `~/code/latent-basemap/experiments/local_surgery_20261123/{s0_download.py,s0_embed.py}`.
**Outputs:** `/data2/latent-basemap-research/local-surgery-20261123/s0/` (`19 GiB` retained after removing raw `rxrx1_v1.0.tar.gz` and the 35 `rxrx3-core` raw parquet shards once verified RGB composites were built).

## 1. Input Audit & T0 Selection

- **T0 for Tiers 2B and 3:** Confirmed that the existing 19,334,153-row MONET world (`/data2/latent-basemap-research/ruler-20261109/m/hunt-monet/`) has its full `pca768.f16.npy`, `2^15` and `2^18` centroid tables, `graphs.npz`, and exact `top15-18.i32.npy` on disk. Because `m/hunt-monet/map/top-15.npy` used CPU `umap-learn` rather than a neural top network, we kept `m/hunt-monet`'s exact `2^15`/`2^18` centroids and `top15-18` assignments and positioned `2^15` with the existing `H2 N6` top network (`h/h2/monet/fits/monet-n6000000-w2048-d3-s42/model-u650874.pt`, which has never seen British Library or microscopy images) so T0 and T1 share one exact coordinate frame.
- **SigLIP 2 compatibility check (decides Tier 2A):**
  - MONET `/data2/monet/siglip-random-2m/substrate.f32.npy`: `2,008,321 × 1152`, `google/siglip2-so400m-patch16-256`, L2-normalized (`norm mean 1.0000`, mean `−0.00040`, std `0.02946`).
  - British Library `/data/latent-basemap/substrates/bl-siglip2-1m/substrate.f16.npy` (exported from `/data/images/british-library-book-images/siglip2-embeddings/`): `1,080,814 × 1152`, `google/siglip2-so400m-patch16-256`, L2-normalized (`norm 1.0000`, mean `−0.00090`, std `0.02945`).
  - Direct forward check of 5 BL cover thumbnails through cached `google/siglip2-so400m-patch16-256` gave diagonal cosines `0.84–0.89` (vs off-diagonal `0.45–0.55`; residual ~0.11 from WebP 256px thumbnail re-encoding vs original full-res images). **Verdict: compatible — Tier 2A is allowed to run.**

## 2. Downloads, Microscopy Preprocessing & DINOv2 ViT-g Alignment

All downloads checked listed sizes first (`< 25 GiB` each):
- `facebook/dinov2-giant`: `4.23 GiB` (verified against 16 MONET pool thumbnails + `/data2/monet/pool-20m/dino1536.f16.npy`: exact `BitImageProcessor` recipe — short edge 256 bicubic, center crop 224, CLS token — matches stored MONET `dino1536` at mean cosine `0.9511`, max `0.9918`).
- `pangwei/wilds-rxrx1` (`rxrx1_v1.0.tar.gz`, CC-BY-NC-SA-4.0): `6.90 GiB` compressed (`125,510` 256×256 3-channel RGB wells across 4 cell types `HUVEC/HEPG2/RPE/U2OS` and 1,139 siRNAs). Tarball deleted after verified extraction.
- `recursionpharma/rxrx3-core` (CC-BY-NC-SA-4.0): `16.71 GiB` selected (`35` image parquet shards + `metadata_rxrx3_core.csv` + `OpenPhenom_rxrx3_core_embeddings.parquet`, `222,601` 6-channel wells). Converted all `222,601 / 222,601` 6-channel JP2 wells to deterministic 256×256 RGB WebP composites using Recursion's published `RGB_MAP` (`recursionpharma/rxrx1-utils/rxrx/io.py`) with per-channel 1st–99.5th percentile clipping. Raw 16.2 GiB parquet shards deleted after verified merge.
- **GPU embedding throughput (`facebook/dinov2-giant`, bf16, RTX 5090):**
  - BL 250K (stratified across `embellishments/plates/medium/covers`, seed 0): `990 s` (`252.5 img/s`)
  - RxRx1 125,510: `485 s` (`258.8 img/s`)
  - RxRx3-core 222,601: `836 s` (`266.1 img/s`)

## 3. Frozen MONET PCA-768 Check (S0.5)

Measured against `/data2/monet/random-dino-6m/pca768-model.npz` (fitted on 6M MONET web photos). `unit_subspace_ret` is `‖x @ C‖² / ‖x‖²` for unit 1536-d vectors; `centered_var_ret` is `‖(x − μ) @ C‖² / ‖x − μ‖²`; 15-NN overlap is measured on 2,000 uniform queries per dataset (own row excluded).

| Dataset | N | Unit-subspace ret (p10 / p50 / p90) | Centered var ret | 15-NN overlap (1536-d vs PCA-768) |
| --- | ---: | ---: | ---: | ---: |
| Held-out MONET (`val-dino`) | 100,000 | **84.85%** (75.5 / 86.5 / 92.9) | **85.29%** | **92.95%** |
| British Library 250K | 250,000 | **81.03%** (71.5 / 82.1 / 89.4) | **81.31%** | **89.29%** |
| **RxRx1 microscopy** | 125,510 | **58.45%** (54.0 / 57.6 / 64.4) | **59.01%** | **78.35%** |
| **RxRx3-core microscopy** | 222,601 | **59.79%** (55.4 / 58.5 / 66.4) | **60.56%** | **76.61%** |

### Microscopy 15-NN Label Purity: DINOv2 1536-d vs Frozen PCA-768 vs OpenPhenom (384-d)

| Dataset | Label | DINOv2 1536-d | DINOv2 PCA-768 | Δ (PCA − 1536-d) | Shipped OpenPhenom (384-d) |
| --- | --- | ---: | ---: | ---: | ---: |
| RxRx1 | `cell_type` (4 classes) | 91.94% | **91.61%** | −0.33 pt | — |
| RxRx1 | `well_type` (3 classes) | 82.90% | **82.93%** | +0.03 pt | — |
| RxRx1 | `sirna_id` (1,139 classes) | 0.85% | **0.87%** | +0.02 pt | — |
| RxRx3-core | `perturbation_type` (CRISPR/COMPOUND) | 72.79% | **71.97%** | −0.82 pt | **86.56%** |
| RxRx3-core | `well_type_label` (6 classes) | 36.70% | **36.29%** | −0.41 pt | **45.16%** |
| RxRx3-core | `gene` (735 knockouts) | 6.70% | **6.66%** | −0.04 pt | **9.13%** |
| RxRx3-core | `treatment` (compounds/guides) | 6.55% | **6.45%** | −0.10 pt | **7.73%** |

## Findings & Trigger

1. **Engravings (British Library):** The web-photo PCA-768 retains **81.0%** of unit vector length (`89.3%` 15-NN overlap) — almost indistinguishable from held-out MONET web photos (`84.9%` / `93.0%`).
2. **Microscopy (RxRx1 & RxRx3-core):** The web-photo PCA-768 drops **40.2%–41.6%** of unit squared length, **triggering the plan's `> 35%` rule** (`trigger_native_1536d_comparison = true`) to run the 2M MONET + RxRx3-core native 1536-d vs PCA-768 map comparison.
3. **Biological signal survives PCA-768 almost intact:** Despite dropping ~41% of vector energy, the surviving 768 dimensions retain **76.6%–78.4%** 15-NN overlap and lose **`<= 0.82` percentage points** on every biological label (`cell_type`, `well_type`, `perturbation_type`, `gene`, `treatment`). The dominant gap to domain-specific phenomics is the **encoder** (DINOv2 ViT-g vs OpenPhenom: `72.8%` vs `86.6%` on `perturbation_type`), not the frozen PCA projection.
