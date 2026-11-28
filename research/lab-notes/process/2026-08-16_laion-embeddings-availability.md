# LAION / CLIP embedding substrate — availability audit

**Machine:** GSV (research subagent, live-verified web audit)
**Date:** 2026-08-16
**Context:** `guides/plan-clip-basemap.md` §3 Layer-1 — can we obtain 30-50M
precomputed OpenAI CLIP ViT-L/14 image embeddings without embedding images
ourselves? All claims verified live (authenticated 404-vs-403 checks, HTTP
range requests, npz/faiss header parses), not from memory.

## Findings

- **Original LAION embedding repos: DELETED.** `laion/laion2B-en-vit-l-14-embeddings`
  (+ multi/nolang/H-14 siblings) return authenticated 404 on HF. the-eye
  mirror dead; deploy.laion.ai 404; knn.laion.ai refused.
- **Re-LAION-5B: metadata only.** `laion/relaion2B-en-research-safe` = 128
  parquets, 463 GB, gated:auto, Apache 2.0 (url, caption, L/14 img-text
  cosine, NSFW/watermark scores). No embeddings.
- **SURVIVING: SISAP Indexing Challenge redistributions** (ungated, HTTP 206
  verified): `hf:Coda-Research-Group/SISAP_2023_Indexing_Challenge` —
  laion2B-en-clip768v2 h5 at 100M (156.9 GB) / 30M (46.7 GB) / 10M (15.5 GB)
  + PCA variants; fp16 768-d, near-L2-normalized, OpenAI ViT-L/14 space.
  2024 repo adds query + gold-standard kNN files (ready-made graph-recall
  truth). Original S3 host dead; HF mirror is the live copy.
- **DataComp pools: fully available** (`hf:mlfoundations/datacomp_*`, 200 OK,
  ungated). Per-shard npz carries l14_img/l14_txt fp16 768-d (OpenAI L/14;
  verified by zip central-directory parse: '<f2', (505671, 768)). medium =
  128M rows / 253 shards / 786 GB total, but npz members are STORED →
  range-extract l14_img alone: ~740 MB/shard, 50M rows ≈ ~74 GB. Parquet
  captions/URLs pair per row. Caveat: 2025 CommonPool CSAM report — use
  medium pool with research-safe filtering; record hygiene posture.
- **Re-LAION rebuilt clip-retrieval index** (`laion/relaion2B-en-research-safe-index`):
  image/text faiss ~132 GB each + 242 GB metadata; header-verified
  IndexPreTransform d=768, IVF-PQ → lossy, retrieval-only, not substrate.
- **Rejected:** LAION-400M B/32 torrent (wrong space, pre-safety-filtering,
  seeder health unknown); COYO-700M (similarity scores only, no embeddings).

## Verdict

**Obtainable-with-changes.** Layer-1 plan: SISAP-30M first (single 46.7 GB
file — fits current /data; the CLIP 2M sandbox does NOT wait for the new
drive), scale to SISAP-100M, DataComp-medium l14_img as the caption-bearing
companion. Plan updated: `guides/plan-clip-basemap.md` (Layer 1 + sequencing).
