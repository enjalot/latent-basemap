# Plan: The Mid-Layer Bridge Experiment (internal LLM/VLM activations vs. final-layer pooled embeddings)

Written 2026-11-26. **Not launched. Starts only when the owner says so.**

Follows the literature review [`research/reviews/2026-11-26-platonic-representation-hypothesis-and-global-basemaps.md`](../research/reviews/2026-11-26-platonic-representation-hypothesis-and-global-basemaps.md) (especially notes [`0313`](../research/markdowns/0313-platos-key-hazy-research.md) *Plato's Key*, [`0317`](../research/markdowns/0317-prh-structure-over-geometry.md), [`0319`](../research/markdowns/0319-theory-platonic-representations-lms.md) Doshi et al., and [`0173`](../research/markdowns/0173-platonic-aristotelian-view.md)) and the seven-round Plato campaign (`research/campaigns/plato-20261126/r4-report.md`, `r5-report.md`, `r6-report.md`, and `r7-report.md` once round 7 commits).

---

## Why

A stark empirical gap separates the Platonic Representation Hypothesis (PRH) literature from what we measured in Plato Rounds 1–7:

- **What the PRH literature reports (`0313`, `0319`, `0173`):** Strong linear/orthogonal alignment across distinct pretrained model families, peaking at **middle layers (25–50% depth)**, often recoverable in a ~256-dimensional shared subspace (`0313` *Plato's Key*) and sharpened by subtracting the linear residual from the previous layer (`0319` Doshi et al., $\tilde{h}_\ell = h_\ell - \hat{W} h_{\ell-1}$). Almost all of those studies evaluate **internal residual-stream states on single-entity / last-subject-token prompts or small concept probes**, *not* final-layer pooled document embeddings.
- **What Plato Rounds 1–7 measured on final-layer pooled embeddings:**
  - Linear Procrustes/ridge docking reached only `65–67%` `A@400` on text (`Qwen3 → Jina`) and `23–31%` into `DINOv2`; rank-256 truncation lost `3.3–10.5 pts` total `B@400` (not adopted).
  - Cross-objective vision encoders (`DINOv2` vs `CLIP`/`SigLIP 2`) failed `keep-fine` at every hierarchy level (R3–R4).
  - Linear text-to-image docking (`P5-pre`, `Qwen3 → DINOv2`) reached only `3.60%` ambient opposite-modality share at `k = 15, N = 100K` (vs `28.35%` for a trained nonlinear MLP in R2).

**Two competing hypotheses explain this gap — and they lead to opposite research agendas:**

1. **`H_depth` (Final-Layer Projection Distortion):** Pretrained backbones genuinely share a cleaner linear subspace at intermediate layers (25–50% depth), and final contrastive / next-token projection heads warp it into model-specific geometry. If true, tapping **middle layers** (or pre-head vision blocks, or Doshi layer-residuals) should yield stronger linear cross-model alignment, viable rank-256 sharing, or a narrower cross-modal modality gap even on full documents and images.
2. **`H_pooling` (Pooling Destruction):** Even at the optimal middle layer, **sequence/patch pooling** (averaging 120–500 text tokens or 256 image patches into one vector) destroys the clean single-entity alignment seen in *Plato's Key*, because different models weight which tokens or visual cues dominate a multi-concept summary differently. If true, mid-layer universality is an *entity/token/circuit* phenomenon — useful for interpretability and entity atlases, **not** a shortcut for whole-document or whole-image basemaps.

This campaign is a clean **2×2 factorial bridge** (`layer depth × pooling granularity`) designed to separate `H_depth` from `H_pooling` directly inside our exact Plato evaluation harness (`mKNN@15`, analytic-null `mKNN@1%`, Procrustes/ridge `A@15/A@100/A@400`, rank-256 retention, ambient cross-modal share, and semantic-utility guards) in ~3–4 GPU-hours before investing in any larger activation-mapping infrastructure.

**What the owner should be able to say at the end.**
1. Whether moving from final-layer pooled embeddings to middle-layer LLM activations improves linear cross-family alignment on whole text chunks (`H_depth`), or whether alignment peaks only on single-entity last-token prompts and collapses under chunk pooling (`H_pooling`).
2. Whether the *Plato's Key* rank-256 shared-subspace claim holds at middle layers when evaluated by exact kNN retention (`A@400`) rather than cosine similarity, and whether Doshi's layer-residual subtraction ($\tilde{h}_\ell = h_\ell - \hat{W} h_{\ell-1}$) helps.
3. Whether stripping the contrastive projection head and tapping middle/pre-head vision blocks narrows the `DINOv2 ↔ SigLIP 2 / CLIP` linear alignment gap.
4. Whether separate mid-layer backbones or a unified VLM's middle residual stream (`Qwen2.5-VL-3B`) materially close the linear cross-modal modality gap (`P5-pre` `3.60%`) on real images + human captions (`caption_original`).
5. Only if any mid-layer arm actually wins: whether that high-dimensional linear gain translates into better 3D basemap sharing (`keep-fine` / Procrustes docking).

---

## Verified On-Disk Assets & Model Budget

**Verified read-only on `gsv` (2026-11-26):**
- **Wikipedia titles for Entity Probe (`10,000` single concepts):** `gsv:/data/chunks/wikipedia-en-chunked-120/train/` (`41` parquet shards, `41,969,857` rows, columns `['chunk_index', 'chunk_text', 'chunk_token_count', 'id', 'url', 'title']`). Deterministic seed-42 sample of `10,000` unique non-empty Wikipedia article titles (excluding `"List of "`, `"Index of "`, `"(disambiguation)"`, and `< 2` or `> 60` char titles), formatted with fixed prompt template `"The concept of {title}"` so the last token(s) of `{title}` are cleanly localized.
- **FineWeb-Edu 120-tok chunk pool (`50,000` chunks):** Exact first `50,000` rows of Round 5's verified `fw120` subset (`gsv:/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/` + saved `Jina v5`, `Nomic`, `MiniLM`, `bge-small` embeddings in `gsv:/data2/latent-basemap-research/plato-20261126-r5/fw120/`), PLUS a `5,000`-pair same-document chunk index (adjacent `chunk_index` pairs sharing the same `url`/`id`) for the semantic-utility guard!
- **MONET paired images + machine & human captions (`50,000` rows):** Exact first `50,000` held-out rows of `gsv:/data2/monet/neomme-pairs-250k/pairs.parquet` that have non-empty `caption_original` in `gsv:/data2/latent-basemap-research/plato-20261126-captions/caption_original_250k.parquet` (all thumbnails and both caption types already on NVMe).
- **Already-cached models on `gsv:/data/hf/hub/` (zero download):**
  - `Qwen/Qwen3-Embedding-0.6B` (28-layer causal Qwen3 backbone + final embedding head — lets us compare middle layers vs final head *within the exact same model*!)
  - `jinaai/jina-embeddings-v5-text-nano-retrieval` & `nomic-ai/nomic-embed-text-v1.5` (final-pooled embedding baselines on the exact same 50K rows)
  - `google/siglip2-so400m-patch16-256` (27-layer ViT vision tower + projection head)
  - `openai/clip-vit-base-patch32` (12-layer ViT vision tower + projection head)

**Pre-registered ungated open checkpoints to fetch under `/data/hf/hub/` (`<= 22 GiB` total, all Apache-2.0 / MIT, no HF auth required, all fit in `<= 16 GiB` bf16 VRAM on RTX 5090):**
1. `Qwen/Qwen2.5-1.5B` (Apache 2.0, `~3.1 GiB`, 28 layers, `1536-d`) — Base LLM family 1.
2. `HuggingFaceTB/SmolLM2-1.7B` (Apache 2.0, `~3.4 GiB`, 24 layers, `2048-d`) — Base LLM family 2 (Llama architecture, distinct pretraining mix & tokenizer).
3. `allenai/OLMo-2-0425-1B` (Apache 2.0, `~2.9 GiB`, 16 layers, `2048-d`; fallback if unavailable: `EleutherAI/pythia-2.8b` `~5.6 GiB`, pre-registered in freeze before download) — Base LLM family 3.
4. `facebook/dinov2-base` (Apache 2.0, `~0.35 GiB`, 12 layers, `768-d`; shared with Embedding Push E2 if already cached) — Self-supervised vision backbone.
5. `Qwen/Qwen2.5-VL-3B-Instruct` (Apache 2.0, `~7.5 GiB`, 36 LLM layers, `2048-d`) — Unified VLM for `B3` only.

---

## Rules (Carried Forward; All Apply)

- **Programmatic freeze:** Build `frozen-settings.json` + `.sha256` sidecar by code before `B0`; print diffs for any amendment; every script asserts the hash on startup and hard-stops on mismatch.
- **Zero hand-typed numbers:** Every number in every page and report is generated by `br_tables.py` from verified result JSONs. Prose carries no numbers.
- **Exact GPU truth & centering discipline:** All kNN truth and Procrustes/ridge fits use PyTorch CUDA float32 with TF32 disabled (`allow_tf32 = False`). **Mean-center every layer's hidden states on the fit split ONLY** (compute fit-split mean $\mu_{\text{fit}}$, subtract from fit/val/test, then L2-normalize — never leak test mean into normalization; report both centered and raw-L2 norms in `B0`!).
- **Strict fit / val / test splits (3 split seeds `42, 43, 44`):**
  - Entity probe (`10K`): `6K` fit / `2K` val / `2K` test.
  - FineWeb-120 (`50K`) and MONET (`50K`): `30K` fit / `10K` val / `10K` test (held-out test rows never touch PCA, whitening, mean-centering, ridge `λ`, Procrustes $Q$, or Doshi residual matrix $\hat{W}$!).
- **Anti-shortcut semantic-utility guard:** Intermediate layers can exhibit artificially high linear alignment by encoding trivial surface cues (sequence length, first-token identity, boilerplate syntax, or isotropic noise collapse). Every mid-layer arm MUST report its **semantic utility score** beside its alignment score — an arm that fails the semantic guard cannot pass any decision rule!
- **Controls shown to fail each rule before use; no silent fallbacks; misses lead; worst of 3 split seeds decides.**
- **Read-only guard:** Writes allowed ONLY under `gsv:/data2/latent-basemap-research/midlayer-bridge-20261126/` (plus pre-registered HF downloads under `/data/hf/hub/`). All earlier campaigns, `/data2/monet`, `/data/embeddings`, `/data/chunks`, Hunt worlds, and articles are read-only.

---

## B0. Pre-Flight Audit, Extraction Harness & Self-Tests (Gate, ~0.2 GPU-h)

Must pass before running `B1`–`B4`:

1. **Data provenance & determinism:** Build and freeze exact index manifests for `wiki_entities_10k.parquet` (10,000 deduplicated titles), `fw120_50k.parquet` (exact row match to R5 `fw120` embeddings + verified 5,000 same-document chunk pairs), and `monet_pairs_50k.parquet` (50,000 held-out `pairs-250k` rows with verified non-empty `caption_original` and valid decoded images).
2. **Checkpoint & layer-index verification:** Load each model in `bf16`, verify exact layer counts, hidden dimensions, and hook locations (`output_hidden_states=True`, asserting zero NaN/Inf and checking that `Qwen3-Embedding-0.6B` final pooled output matches saved R1/R5 convention to `cos >= 0.999` on 128 rows, and `jina-v5-nano` uses pinned `rope_theta = 250_000.0`).
3. **Unit tests (`tests/test_br_core.py`):**
   - Synthetic orthogonal rotation $Y = X Q$ (`d = 1024`) recovered by Procrustes to `max |Q_hat - Q| < 1e-4` and `A@15 = 100.0%`.
   - Doshi layer-residual fit ($\tilde{h}_\ell = h_\ell - \hat{W} h_{\ell-1}$) fits $\hat{W}$ strictly on fit split and applies unchanged to test split (zero leakage assertion).
   - Rank-256 Procrustes / CCA projection enforces exact rank `<= 256` and matches SVD truncation on synthetic rank-256 signal.
   - Shuffled pairing and length-only dummy controls fail Rules `B1`, `B2`, and `B3` on a 2K smoke fixture.

---

## B1. Text 2×2 Factorial: Layer Depth × Pooling Granularity (Decision Test, ~1.2 GPU-h)

**Models (4 text models, 3 base LLMs + 1 embedding-tuned causal backbone, plus cached final-pooled baselines):**
- Cross-family base LLM pairs (all 3 pairs): `Qwen2.5-1.5B ↔ SmolLM2-1.7B`, `Qwen2.5-1.5B ↔ OLMo-2-1B`, `SmolLM2-1.7B ↔ OLMo-2-1B`.
- Within-family causal-vs-embedding bridge: `Qwen2.5-1.5B ↔ Qwen3-Embedding-0.6B` (both intermediate layers AND final contrastive head).
- **Exact final-pooled embedding baselines on the exact same 50K split** (recomputed at `N = 50K` so scale matches `1:1`!): `Jina v5 ↔ Nomic`, `Jina v5 ↔ Qwen3-Embedding`, `Nomic ↔ Qwen3-Embedding`.

**Factor 1 — Layer depth (`5` checkpoints per model, mapped by fractional depth `round(f * L)`):**
- `f ∈ {0.15 (early), 0.35 (mid-early / Plato's Key peak), 0.50 (middle), 0.75 (late), 1.00 (final hidden state)}`.
- **Doshi layer-residual arm (`0319`):** At the best middle depth (`f ∈ {0.35, 0.50}`), compute $\tilde{h}_\ell = h_\ell - \hat{W} h_{\ell-1}$ (ridge-regularized $\hat{W}$ fitted strictly on fit split) and score identically beside raw $h_\ell$.

**Factor 2 — Granularity / Pooling (all extracted in a single forward pass per model!):**
1. **`entity-last-token` (`10K` Wikipedia entities):** Hidden state at the final token of `"The concept of {title}"` (directly mirrors *Plato's Key* single-entity regime).
2. **`chunk-last-token` (`50K` FineWeb-120):** Hidden state at the final non-pad token of the 120-token chunk.
3. **`chunk-mean-pool` (`50K` FineWeb-120):** Attention-masked mean over all content tokens of the 120-token chunk (exact basemap pooling regime).

**Metrics (per pair × depth × pooling, 3 split seeds `42, 43, 44`, 95% bootstrap CIs on test queries):**
- Raw cross-model `mKNN@15` and analytic-null calibrated `mKNN@1%` (`k = 100` on `10K` test pool; `k = 20` on `2K` entity test pool).
- Linear **Procrustes** (orthogonal, after PCA-whitened or centered-L2 — test both, freeze primary as centered-L2 Procrustes to match Plato R1) and **Ridge** (`λ` chosen on val split) docking `A@15`, `A@100`, `A@400` on the `10K` test pool (and `A@15`, `A@100` on the `2K` entity test pool).
- **Rank-256 test (*Plato's Key* claim):** Project both spaces into their top-256 Procrustes/SVD-aligned subspace (and compare against single-encoder PCA-256 baseline!) and record exact `ΔA@400` (`A@400(rank-256) - A@400(full)`).
- **Semantic-utility guard (on `50K` FineWeb-120):**
  - *Same-document recall@15:* Among the `5,000` held-out chunks whose adjacent sibling chunk from the same document is in the `10K` test pool, fraction where the sibling appears in the model's own 15-NN.
  - *Reference semantic overlap:* Analytic-null `mKNN@1%` against saved `Qwen3-Embedding-0.6B` / `Jina v5` final embeddings.

**Controls:**
- `ctrl-shuffled`: permute row indices of Model B on test split (must score at chance).
- `ctrl-length-only`: map every chunk to a 16-d polynomial feature of `(char_len, token_len, mean_word_len)` + tiny noise (must fail semantic-utility guard).
- `baseline-final-100`: `f = 1.00` final layer of the same LLM pair AND final-pooled `Jina ↔ Nomic` / `Jina ↔ Qwen3-Embedding` on the exact same `50K` split.

**Rule B1 (Decision Test — does moving to middle layers beat final embeddings for text chunks?):**
Mid-layer LLM activations offer a genuine linear alignment advantage for document-chunk mapping (`H_depth`) if, on **`chunk-mean-pool`** (`50K` FineWeb-120, worst of 3 split seeds) for at least two of the three cross-family base LLM pairs, there exists an internal layer `f < 1.00` (raw or Doshi-residual) such that:
1. Procrustes `A@400` beats the same pair's final layer (`f = 1.00`) by `>= +5.0 pts` (95% CI clear of zero) **AND** beats the best matched final-pooled embedding baseline (`Jina ↔ Qwen3-Embedding` / `Jina ↔ Nomic` recomputed on the exact same `50K` split); **AND**
2. Rank-256 shared subspace loses `<= 2.0 pts` of `A@400` relative to full-dim Procrustes; **AND**
3. **Semantic-utility guard passes:** Same-document Recall@15 is `>= 0.70` of `Jina v5`'s same-document Recall@15 on the same pairs (ensuring alignment is semantic, not surface syntax/length).

**Explicit diagnostic readout beside Rule B1 (separating `H_depth` vs `H_pooling`):**
Tabulate the **2×2 matrix** `{entity-last-token, chunk-mean-pool} × {peak mid-layer, final layer}` for every pair. Specifically highlight whether `entity-last-token` clears high Procrustes alignment + low rank-256 loss while `chunk-mean-pool` drops sharply (`>= 10 pts` gap) — the direct signature of `H_pooling`.

---

## B2. Vision Mid-Layer Backbone Alignment (`DINOv2` ↔ `SigLIP 2` ↔ `CLIP`, Decision Test, ~0.8 GPU-h)

**Question:** Does removing the contrastive projection head and tapping intermediate ViT blocks narrow the cross-objective vision alignment gap (`DINOv2` vs `SigLIP 2` / `CLIP`) measured in Plato R1–R4?

**Inputs:** `50,000` MONET images from `monet_pairs_50k.parquet` (`30K` fit / `10K` val / `10K` test, 3 split seeds).

**Models & layer checkpoints:**
- `facebook/dinov2-base` (12 blocks): layers `{3 (25%), 6 (50%), 9 (75%), 12 (100%)}` — extract **both** `[CLS]` token and **mean-pooled patch tokens**.
- `google/siglip2-so400m-patch16-256` (27 vision blocks): layers `{7 (25%), 13 (48%), 19 (70%), 24 (89%), 27-pre-head (mean patch before attention-pool head), final-projected (1152-d)}`.
- `openai/clip-vit-base-patch32` (12 vision blocks): layers `{3 (25%), 6 (50%), 9 (75%), 12-pre-head (768-d before 512-d projection), final-projected (512-d)}`.

**Metrics (on `DINOv2 ↔ SigLIP 2`, `DINOv2 ↔ CLIP`, and `CLIP ↔ SigLIP 2`, all layer combinations across diagonal depth match + best cross-depth pair chosen on val split):**
- Analytic-null `mKNN@15` and `mKNN@1%`; Procrustes & Ridge `A@15`, `A@100`, `A@400`; Rank-256 `ΔA@400`.
- **Semantic/visual utility guard:** Analytic-null `mKNN@1%` against final `DINOv2` (visual texture/instance reference) AND against final `SigLIP 2` (semantic reference), so we can watch the exact layer where `SigLIP 2` shifts from DINO-like visual geometry to caption-like semantic geometry!

**Controls:** Shuffled image pairing (must score at chance); final-projected `100%` baseline recomputed on the exact same `50K` split.

**Rule B2 (Decision Test):**
Mid-layer / pre-head vision activations materially narrow the cross-objective vision gap if, on `DINOv2 ↔ SigLIP 2` or `DINOv2 ↔ CLIP` (worst of 3 seeds), a val-selected intermediate or pre-head layer pair beats the final-projected (`100%`) pair's Procrustes `A@400` by `>= +10.0 pts` (95% CI clear of zero) while maintaining `>= 0.75` of final-layer `SigLIP 2` or `DINOv2` reference `mKNN@1%` (no collapse to low-level color/brightness histograms).

---

## B3. Cross-Modal Mid-Layer Alignment: Separate Backbones & Unified VLM (Decision Test, ~1.2 GPU-h)

**Question:** Can mid-layer activations close the linear cross-modal modality gap (`P5-pre` `3.60%` ambient opp-mod share @15 at `N = 100K`) — either between separate mid-layer text/vision backbones OR inside a unified VLM's own middle residual stream?

**Inputs:** The `50,000` held-out image–caption pairs in `monet_pairs_50k.parquet` (`30K` fit / `10K` val / `10K` test), evaluated separately on **`caption_original` (human text)** and **`florence` (stripped machine captions)**.

**Two arms compared directly against the exact `P5-pre` linear baseline (`Qwen3-Embedding → DINOv2` ridge) and `SigLIP 2` final-layer image↔text reference recomputed on the exact same `10K` test images + `10K` test captions (`N = 20K` ambient pool, plus `50K+50K = 100K` full-pool check for the zero-training VLM arm!):**
1. **`B3a` (Separate mid-layer backbones):** Fit Procrustes and Ridge from `Qwen2.5-1.5B` peak mid-layer (`chunk-mean-pool`) captions to `DINOv2-base` and `SigLIP 2` peak mid-layer / pre-head images.
2. **`B3b` (Unified VLM mid-layer stream — `Qwen2.5-VL-3B-Instruct`, zero cross-modal training!):**
   - Pass each image alone (minimal neutral prompt `"Describe this image."`, pooling over visual tokens AND separately testing the last prompt token) and pass each caption alone (text-only forward pass, mean-pooled and last-token) through `Qwen2.5-VL-3B-Instruct`, extracting layers `{25%, 45%, 65%, 85%}`.
   - Test both **zero-translation** (raw L2 after per-modality mean-centering — removing only the 1-vector modality offset!) and **linear Procrustes** alignment between the VLM's own image stream and text stream at the same layer.

**Metrics (reported together so degenerate mode-collapse cannot pass!):**
- **Ambient opposite-modality share @15** (exact `P5-pre` metric: in the combined pool of images + captions, fraction of each item's 15 nearest neighbors belonging to the opposite modality).
- **True-pair image↔caption Recall@1, Recall@10, and Recall@50** (symmetric average of I→T and T→I on the `10K` test pairs).

**Controls:**
- `ctrl-shuffled-pairs`: permute image-caption pairing on test set (must score near chance `0.1%` on Recall@10 even if mean-centering produces high ambient mixing!).
- `baseline-p5-linear`: `Qwen3-Embedding → DINOv2` ridge on the exact same split.
- `ref-siglip2`: native `SigLIP 2` image↔text space on the exact same split.

**Rule B3 (Decision Test):**
Mid-layer representations materially narrow the linear cross-modal modality gap on human captions (`caption_original`, worst of 3 seeds) if EITHER:
- (`B3a`) Separate-backbone mid-layer linear alignment beats `baseline-p5-linear` by `>= +5.0 pts` on ambient opp-mod share @15 (CI clear of zero) AND achieves `>= 2×` `baseline-p5-linear`'s true-pair Recall@10; **OR**
- (`B3b`) Unified VLM (`Qwen2.5-VL-3B`) mid-layer states (per-modality mean-centered only, zero learned translator) clear `>= 15.0%` ambient opp-mod share @15 AND `>= 10.0%` true-pair Recall@10 on `10K` test pairs (`caption_original`).

---

## B4. Basemap Consequence Check (Gated Measurement, ~0.4 GPU-h — Runs ONLY If B1 or B2 Clears)

If **none** of `B1`–`B2` clears its rule, **skip `B4` completely** and state clearly in `br-report.md` that mid-layer activations did not clear the high-dimensional linear gate, so building mid-layer basemaps is unwarranted.

If **at least one** of `B1` or `B2` clears its rule:
- Take the winning mid-layer pair on the `50K` pool (3 map seeds, `K_fine = 2,048`, `~24.4 rows/centroid` matching production density) and build native 3D basemaps (`place_rows_ms10`) for both models.
- Run **linear Procrustes docking** and **`keep-fine`** on the winning mid-layer maps and compare `B15 / B100 / kept150 / median move` directly against the matched final-layer maps on the exact same `50K` rows. No pass/fail rule — measures whether high-dim mid-layer linear wins actually survive 3D basemap projection.

---

## Order, Pages, and Report

Run in order: `B0` (hard gate) → `B1` (text 2×2 factorial) → `B2` (vision mid-layers) → `B3` (cross-modal + VLM) → `B4` (only if `B1` or `B2` cleared).

Write learning pages and report under `gsv:/home/enjalot/code/latent-labs/research/campaigns/midlayer-bridge-20261126/`:
- `b0-audit-learning.md`
- `b1-text-2x2-learning.md` (with the full `depth × pooling` matrix & rank-256 curves)
- `b2-vision-midlayer-learning.md` (watching the DINO-to-SigLIP transition across ViT blocks)
- `b3-crossmodal-vlm-learning.md` (with `caption_original` vs `florence` and ambient share + Recall@10 side by side)
- `b4-basemap-check-learning.md` (only if triggered)
- `br-report.md` (misses first, explicit verdict on `H_depth` vs `H_pooling`, generated decision table, resource accounting, and recommendation on whether `latent-basemap` should stay on pooled embeddings or invest in mid-layer/VLM activation mapping)

Add dated entries in `logs/topics/embeddings.md` and `logs/topics/basemap.md`.

---

## Limits

- **GPU:** `5.0` stage-hours ceiling (forecast `~3.8`: `B0` 0.2, `B1` 1.2, `B2` 0.8, `B3` 1.2, `B4` 0.4). One GPU job at a time through `coordination/README.md` lease with fail-closed wait; `26 GiB` VRAM cap (`bf16` inference with batch sizing verified in `B0`); stop and report under `1 GiB` free VRAM while allocating.
- **CPU:** `30` core-hours, max `12` threads, `OMP_NUM_THREADS=1` in workers; long jobs via `systemd-run --user` with `MemoryMax` and timeout `3x` forecast; silent `> 20 min` killed, diagnosed, rerun at most once.
- **Disk:** `35 GiB` new under `gsv:/data2/latent-basemap-research/midlayer-bridge-20261126/` (intermediate layer caches stored fp16 and pruned to only selected checkpoints if approaching cap) plus `<= 22 GiB` HF model cache under `/data/hf/hub/`, keeping `>= 150 GiB` free on `/data2` and `>= 100 GiB` free on `/data`. Nothing on `/`, `/tmp`, or `/dev/shm`.
- **Network & Money:** `$0` spend. Network allowed **only** for fetching the five pre-registered ungated Apache-2.0/MIT HF checkpoints listed above (`<= 22 GiB` total). If any checkpoint fails or requires auth, skip only that arm cleanly, log it, and complete the remaining arms.
- **Wall clock:** `7` hours. At the limit, finish the experiment in hand, skip remaining experiments, and still write `br-report.md`.
- **Hard stop:** Any kernel line matching `nvidia_uvm`, `soft lockup`, or `general protection`; disk floor breach; resource ceiling reached; settings hash mismatch.
- **Read-only:** Every `plato-20261126*` folder, `embedding-push-20261126` (if present), `ruler-20261109`, `local-surgery-20261123`, `/data2/monet`, `/data/embeddings`, `/data/chunks`, Hunt worlds, Moonshine articles. Code lives in `gsv:~/code/latent-basemap/experiments/midlayer_bridge_20261126/`, tests in `tests/test_br_core.py`. Commit locally by explicit path after each experiment; never `git add -A`; **no `git push`**.

---

## Not Known Going In

1. Whether *Plato's Key* linear/rank-256 alignment survives exact kNN retrieval (`A@400`) on `10K` Wikipedia entities at `1.5B–3B` scale, or only emerges at larger (`>= 7B`) LLM scales.
2. Whether mean-pooling over 120-token FineWeb chunks destroys mid-layer linear alignment (`H_pooling`) even if single-entity prompts align cleanly (`H_depth`).
3. Whether `SigLIP 2`'s pre-head vision blocks remain close to `DINOv2` or whether contrastive training reshapes the vision transformer all the way down to early/middle blocks.
4. Whether `Qwen2.5-VL-3B`'s middle residual stream places image passes and text-only caption passes in a shared geometry once the per-modality mean offset is removed, or keeps them in nearly disjoint subspaces.
5. Whether Doshi et al.'s layer-residual subtraction ($\tilde{h}_\ell = h_\ell - \hat{W} h_{\ell-1}$) improves cross-model `A@400` or hurts document retrieval by removing low-frequency semantic structure shared across consecutive layers.

---

## Prompt for the Executing Agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-midlayer-bridge-20261126.md
in order: B0 (hard gate), B1, B2, B3, and B4 (ONLY if B1 or B2 clears its
rule), then br-report.md, and stop at its gate. Unattended execution: no
interim check-ins; your final message is the only report.

Read first: that plan in full; the PRH literature review at
latent-labs/research/reviews/2026-11-26-platonic-representation-hypothesis-and-global-basemaps.md
(plus notes 0313 and 0319); the final Plato synthesis at
latent-labs/research/campaigns/plato-20261126/r7-report.md;
latent-labs/coordination/README.md; and /home/enjalot/code/CLAUDE.md. Put new
code in ~/code/latent-basemap/experiments/midlayer_bridge_20261126/ and tests
in tests/test_br_core.py; do not edit existing Plato campaign code.

Rules above all: programmatic frozen-settings.json + .sha256 asserted by every
script; every number in every page and report generated by br_tables.py from
verified result JSONs (zero hand-typed numbers in prose); fit-split-only
mean-centering and fitting (zero test leakage); semantic-utility guard reported
alongside every alignment number; controls shown to fail each rule before use;
no silent fallbacks; misses lead; three split seeds with worst seed deciding;
keep all earlier campaign folders, /data2/monet, /data/embeddings, /data/chunks,
hunt worlds, and articles strictly read-only.

Limits: 5.0 GPU-stage hours, 30 CPU-core hours, 35 GiB under
/data2/latent-basemap-research/midlayer-bridge-20261126/ (floors: >=150 GiB
free on /data2, >=100 GiB on /data), 7 hours wall clock, $0 spend, network ONLY
for the five pre-registered ungated HF checkpoints (<=22 GiB under
/data/hf/hub/). GPU through the lease with fail-closed wait, 26 GiB VRAM cap,
one GPU job at a time; long jobs via systemd-run --user with MemoryMax and
timeout; nothing on /, /tmp, or /dev/shm. Hard-stop on nvidia_uvm, soft lockup,
general protection, <1 GiB free VRAM while allocating, disk floor breach, or
settings mismatch.

Commit locally by explicit path after each experiment (never git add -A; no push).
```

---

## Launch Amendments (owner-approved 2026-11-26; these override the text above where they differ)

The owner approved launch on 2026-11-26 after the review in `review-embedding-push-and-midlayer-bridge-20261126.md`, including the unified-model arm. Round 7's final report is committed; read it.

**A1. The two-by-two at one pool size.** For the `{entity-last-token, chunk-mean-pool} x {peak mid layer, final layer}` table, score both rows on test pools of the same size with the same k: subsample the chunk test pool to 2,000 rows (fixed seed per split seed) and use the entity pool's k. The 10,000-row chunk results are still reported and still decide Rule B1.

**A2. Rule B3, relative to the baseline on the same pool.** Round 2 measured the ridge baseline at 22.5% opposite-modality share on a 10K pool, so absolute thresholds can be met while losing to it.
- B3b passes only if, on the same pool and split, the unified model's middle-layer states (per-modality centring only, nothing learned) beat `baseline-p5-linear` on ambient opposite-modality share at 15 by at least 5.0 points with the interval clear of zero **and** reach at least the baseline's true-pair recall at 10. The plan's absolute thresholds are reported, not used.
- B3a is unchanged (it was already relative).
- Add two reference bars on the same pool and split, reported beside every arm: round 2's trained translator recipe refitted on this fit split (Qwen3 caption embeddings to DINOv2 PCA-768, `cos` loss), and `ref-siglip2`.
- B3b runs last, after B3a.

**A3. Rule B1, say which clause decided.** Report the alignment clause, the rank-256 clause and the semantic-utility clause separately for every pair and layer, and lead the page with the two-by-two table whatever the rule's outcome.

**A4. Cone statistic.** For every model, layer and pooling, report the norm of the mean of the unit vectors before and after fit-split centring, beside the alignment numbers.

**A5. Sharing the machine.** The Embedding Push campaign runs at the same time under its own agent. The GPU lease serialises the two; time spent waiting for the lease does not count toward a job's timeout or the "silent for 20 minutes" rule (log a heartbeat line while waiting); use at most 8 CPU threads; do not touch the other campaign's code or output folders. Both campaigns may fetch `facebook/dinov2-base`; whichever needs it first downloads it and the other reuses the cache. Wall clock **10** hours to allow for waiting.
