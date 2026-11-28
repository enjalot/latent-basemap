# 2026-07-11 — Basemap projection prototype in latent-scope (`ls-basemap` + `ls-umap-align`)

**Machine:** GSV. Branch: `gsv:~/code/latent-scope` @ `basemap-projection`
(off `issues-142-143-integration`, uncommitted working tree pending review).

## Goal

Let latent-scope datasets be projected through pretrained basemap (parametric
UMAP) models — mirroring how SAE support gates on the embedding model — plus a
procrustes-align utility for comparing any two umaps of the same dataset.

## What was built

**Backend (latent-scope):**

- `latentscope/scripts/basemap.py` (`ls-basemap <dataset> <embedding> <basemap_id>`):
  loads a basemap checkpoint, batched CPU inference over the dataset's
  embeddings, writes a standard `umaps/umap-NNN.{parquet,json,png}` so
  cluster/scope/explore work unchanged. Compatibility is checked against the
  embedding meta's `model_id` (prefix-normalized), plus a hard input-dim check.
- `latentscope/scripts/basemap_nets.py`: both checkpoint lineages loadable
  without importing latent-basemap — `UMAPNet` (Modal MiniLM runs,
  `{model_state_dict, config}`) and the parametric_umap library's
  `MLP`/`ResidualBottleneckMLP` (flat dict with `architecture`).
- `latentscope/models/basemap_models.json` registry (5 entries: 4× MiniLM-384
  Modal models + jina-v5-nano 768 track1 h2048) with per-model **canonical
  extents** (p0.1/p99.9 of raw output over 300k training-corpus rows; 200k for
  jina). Default `--frame canonical` maps every dataset into the model's
  stable global frame; `--frame dataset` gives per-dataset min-max.
- `ls-umap-align <dataset> <source_umap> <target_umap>` (`umapper.procrustes_align`):
  similarity-registers an existing umap onto another via the shared-index
  Umeyama transform already in `registration.py`; writes the aligned layout as
  a new umap and records `procrustes_disparity` in its meta.
- Server: `/jobs/basemap` route, `/models/basemap_models` endpoint (reports
  per-checkpoint `available`).
- Frontend: `web/src/lib/basemap.js` + a gated "Project with basemap" section
  in Setup→Umap, shown only when the registry has a model matching the
  selected embedding's model (same pattern as `SAE.js` gating).
- Tests: `tests/test_basemap.py` (9 tests: both lineages, compat/dim checks,
  canonical frame math, procrustes recovery). Full suite 248+9 green; web
  vitest 103 green.

## Model inventory / size question

Checkpoints pulled from `modal:checkpoints/pumap/` → `gsv:/data/checkpoints/pumap/*.pt`:
`model_ded_ded-{30m,15m}-bigger-model.pt` (13.6 MiB, h1024, 3.55M params),
`model_ded_ded-30m-more-global.pt` (3.8 MiB, h512, 0.99M params),
`model_v3_v3-bigger-model-1024.pt` (13.6 MiB). Largest local model:
`jina_en_2m_track1_e2_h2048` residual bottleneck, 50 MB / 12.6M params
(`gsv:~/code/latent-basemap/experiments/results/.../model.pt`).
**Inference is negligible next to training:** ~100k rows/s on CPU for the
h1024 models (300k-row extent pass took ~3 s); no GPU needed at all, so
projecting datasets while the 5090 trains is a non-issue.

## Demo results (ls-squad, 20,958 rows, MiniLM `embedding-002`)

- All 4 MiniLM basemaps projected instantly → `umap-004…007`; 16–170 points
  (0.1–0.8%) fall outside the canonical frame at p0.1/99.9 extents.
- Native CPU umap-learn fit for reference → `umap-008`.
- Procrustes disparities (lower = more similar layout): basemap→native
  0.54–0.84 (global-frame models legitimately disagree with a dataset-local
  fit); ded-15m-bigger → ded-30m-bigger **0.29** (siblings agree much more).
- `ls-cluster` (kmeans) runs fine on a basemap umap → downstream unchanged.
- Also projected `datavis-misunderstood` (765 rows) → `umap-003`.

## Correction (same day): re-centered on current-generation jina models

The initial demo used the April Modal MiniLM checkpoints only because the
latent-scope demo datasets had MiniLM embeddings — those models predate the
whole 2026-07 atlas program (collapse fix, mid-near pairs, fuzzy k50 edges)
and are now marked LEGACY in the registry. Follow-up work made the
current-generation path real:

- **Prompt parity measured:** the jina training corpora were embedded with
  vLLM `pooling_task="embed"` on raw text; latent-scope's transformers
  provider auto-applies the model's `"Document: "` prompt. Cosine between
  prompted/unprompted embeddings is **0.73–0.94** — NOT ignorable. Demo
  embeddings were made prompt-free (`sentence_transformers` direct +
  `import_embeddings`); a standing decision is needed: either future basemap
  corpora adopt `"Document: "` or latent-scope skips the auto-prompt for
  basemap-bound embeddings. Stored corpus embeddings are exactly L2-normalized,
  matching latent-scope's normalization. ✓
- **Registry now carries the current-gen models** with extents:
  `basemap-jina-nano-8m-nested-{nomn,mn4}` (residual_bottleneck h1024, 3.5M
  params, 14 MB) alongside the 2M track1 h2048.
- **Canonical extents differ hugely in scale:** nomn's p0.1/99.9 frame is
  x∈[-226,156] vs mn4's x∈[-7.1,8.9]. Projecting datavis-misunderstood
  (765 rows, prompt-free jina embedding-003): mn4 gives a well-spread
  structured map; nomn renders it as a thin corner band.
  **mn4 is the recommended projection atlas.**
  *Diagnosis corrected after measurement:* this is NOT outlier dominance —
  nomn's p1/99 ≈ p0.1/99.9 (no thin tail; MAD 35–75; central-90%-mass /
  p1/99-frame = 0.77 vs mn4's 0.61). The real mechanism is local room for
  narrow datasets: datavis footprint (p5–95) is 50%×50% of frame under mn4
  vs 45%×15% under nomn — the product-facing face of mn4's density KPI
  advantage (0.75 vs 0.60). Gate A implication logged (amended) in
  `2026-07-11_phaseA-recipe-freeze-audits.md`.
- Cross-model procrustes disparity → mn4: track1-h2048 0.45, nomn 0.85,
  legacy MiniLM projection 0.96 (near-unrelated).

## Caveats / next steps

- Registry checkpoints are absolute local paths; publish basemap models to HF
  (like `enjalot/sae-nomic-*`) and add hub loading for portability.
- No latent-scope demo dataset is embedded with jina-v5-nano yet, so the
  lineage-B path was smoke-tested directly (5k fineweb rows, sane output);
  jina task-prefix parity between latent-scope's embed step and the training
  pipeline needs checking before real use.
- Canonical-frame projections make cross-dataset overlays possible in the
  Compare view — worth wiring two scopes onto one shared basemap frame next.
- Procrustes alignment operates on the normalized [-1,1] parquets (per-axis
  anisotropic normalization already applied); good enough for comparison, but
  raw-space alignment would be slightly more faithful.
