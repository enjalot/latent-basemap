# Plan: Embedding Push (dual-substrate image maps, within-family vision swap, jumper forensics, and production-scale keep-fine)

Written 2026-11-26. **Not launched. Starts only when the owner says so.**

Follows the seven-round Plato campaign (`research/campaigns/plato-20261126/r4-report.md`, `r5-report.md`, `r6-report.md`, `r7-m1-learning.md`, and `r7-report.md` once round 7 commits). Read the final synthesis in `r7-report.md` before starting; at the time this plan was written, round 7's M1 was complete and M2's selection had missed at every `m` (`Δ15 = -0.075 to -0.095` on `Qwen3 → Jina`) while M2's confirmation run was still finishing.

---

## Why

Seven rounds of the Plato campaign established sharp boundaries for frozen single-encoder embedding maps:

1. **What works:** Replacing a text encoder under a frozen map with `keep-fine` (keep each fine centroid's member list and 3D position; recompute its vector as the normalized mean of its members in the new encoder; place rows by `place_rows_ms10`, zero training) replicated across directions, 3 map seeds, `1.54M` rows, and two successive swaps on 500-token chunks (`0.96–1.00` of native quality, `86–92%` of rows keeping their 150-room region, `0.00–0.01` median move). On 120-token chunks it kept quality (`0.90–1.03`) but lost stability (`75–80%`), driven in order by chunk length, rows per centroid, and encoder size (`M1`), and confining rows to old neighborhoods (`M2` `keep-fine-local`) broke `B15` (`-7.5 to -9.5 pts` at every `m`).
2. **What is closed (do not revisit here):** Linear docking + Local Surgery (`fit_all`) for encoder swaps (R1–R2); appending translated rows into a frozen map (R2–R3); cross-objective vision layout sharing between `DINOv2`, `CLIP`, and `SigLIP 2` at any level (R3–R4); sparse SAE codes as a cross-encoder bridge (R1 `P3a`); `caption-knn` replacing a translator (R5 `K1`); confining `keep-fine` rows to old neighborhoods (R7 `M2`).
3. **What remains open for better production embedding maps:**
   - **Image maps still split visual texture from human text.** Pure `DINOv2` gives the best visual neighborhoods (`M1`) but needs a trained translator for text that stalled at `59.6%` on human `caption_original` (`R6 H1`, missing `60%`), while `SigLIP 2` retrieval hit `70.5%` on the exact same captions and Round 2 `A1` proved `DINOv2` and `SigLIP 2` already share coarse rooms out to `K = 1,800`. We never built a **dual-substrate fused `DINOv2 + SigLIP 2` map** and scored it on *both* visual fidelity and zero-translator human-text landing.
   - **The vision boundary of `keep-fine` is confounded with training objective.** Rounds 3–4 only tested vision swaps across *different* objectives (`CLIP/SigLIP 2 ↔ DINOv2`, `CLIP ↔ SigLIP 2`). We never tested a **within-family vision upgrade** (`DINOv2-B/14 ↔ DINOv2-g/14` or `CLIP-B/32 ↔ CLIP-L/14`), so we still do not know whether `keep-fine` fails on vision because of *modality* or because of *objective mismatch*.
   - **We still do not know *what* the 8–20% jumper rows are.** Round 7 `M1`/`M2` proved that room-changing rows are not border jitter (`98.4%` jump `> 1` radius) and cannot be confined without destroying `B15`. Understanding whether jumpers are genuinely multi-topic/ambiguous documents (high room entropy, low top-1/top-2 margin, high token dispersion in ColBERT) tells us whether single-vector maps have an irreducible ambiguity floor — and whether we can flag unstable items *from Map A alone* before swapping.
   - **`keep-fine` has not cleared production-scale or Local Surgery composition gates.** Before adopting `keep-fine` into the production basemap recipe, we need a 5M-row scale check (with production centroid density `~38 rows/centroid`), a post-swap `Local Surgery` arrival compatibility check, and a landmark/room-centroid churn audit.

**What the owner should be able to say at the end.**
1. Whether a single fused `DINOv2 + SigLIP 2` basemap serves both visual neighborhoods and zero-translator human-text queries (and whether PCA-768 compression keeps the win at single-encoder storage cost).
2. Whether `keep-fine` works for within-family vision encoder upgrades (`DINOv2-B ↔ DINOv2-g`, `CLIP-B/32 ↔ CLIP-L/14`), settling whether the Plato R3–R4 failure was modality or objective mismatch.
3. What geometric and textual properties distinguish the 8–20% of text chunks that jump across rooms during a `keep-fine` swap — and whether jumpers can be predicted from Map A alone before seeing Encoder B.
4. Whether `keep-fine` holds at 5M rows (`K_fine = 131,072`) and composes cleanly with `Local Surgery` for post-swap arrivals, clearing or blocking promotion to the production basemap recipe.

---

## Verified On-Disk Assets (Read-Only)

All paths verified on `gsv` on 2026-11-26:

- **MONET 2M aligned substrates (`2,008,321` rows):**
  - `gsv:/data2/monet/random-2m/dino-substrate.f32.npy` (`1536-d` DINOv2 ViT-g/14, `12 GiB`)
  - `gsv:/data2/monet/random-2m/clip-substrate.f32.npy` (`512-d` CLIP ViT-B/32, `3.9 GiB`)
  - `gsv:/data2/monet/siglip-random-2m/substrate.f32.npy` (`1152-d` SigLIP 2 So400m, `8.7 GiB`, exact row-aligned with `random-2m`, embedded from `pool-20m-thumbs256`)
  - `gsv:/data2/monet/random-dino-6m/pca768-model.npz` (production DINO PCA-768 projection)
  - `gsv:/data2/monet/pool-20m-thumbs256/` (`10,880` shards of 256px WebP thumbnails, lookup via `manifest-full.json`)
- **MONET paired images + machine & human captions (`250,000` rows, `100,000` held-out, `83,100` with human text):**
  - `gsv:/data2/monet/neomme-pairs-250k/pairs.parquet` (`id`, `thumbnail` binary, `caption_florence-2-large`, `source`)
  - `gsv:/data2/latent-basemap-research/plato-20261126-captions/caption_original_250k.parquet` (`id`, `caption_original`, `license`, `source`, row-aligned to `pairs.parquet`)
  - `gsv:/data2/latent-basemap-research/plato-20261126-r6/h1/siglip_orig_txt.npz` (cached SigLIP 2 text vectors for `caption_original`) and R3/R6 image caches
- **FineWeb-Edu 500-tok & 120-tok corpora, embeddings, and saved Plato coordinates:**
  - `gsv:/data/chunks/fineweb-edu-sample-10BT-chunked-500/train/` (`99` parquet shards, `25,959,540` rows)
  - `gsv:/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-v5-nano/train/` (`99` `.npy` shards, `768-d`, saved with EuroBERT `rope_theta = 250_000.0`)
  - `gsv:/data/embeddings/fineweb-edu-sample-10BT-chunked-500-qwen3-0.6b/train/` (`12` `.npy` shards, `1.54M` exact prefix-aligned rows)
  - `gsv:/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-colbert-v2/train/` (`chunk_offsets.npy`, `data-00000.npy` multi-vector token embeddings for shard 0)
  - `gsv:/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/` + Round 5 & Round 7 saved maps/embeddings/coordinates under `gsv:/data2/latent-basemap-research/plato-20261126-{r5,r7}/`
- **Cached HF models (`gsv:/data/hf/hub/`):** `nomic-embed-text-v1.5`, `jina-embeddings-v5-text-nano-retrieval`, `Qwen3-Embedding-0.6B`, `all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `google/siglip2-so400m-patch16-256`, `openai/clip-vit-base-patch32`.
- **Small ungated vision models to fetch ONLY for E2 (`<= 2.5 GiB` total under `/data/hf/hub/`):**
  - `facebook/dinov2-base` (Apache 2.0, ungated, `~350 MB`, `768-d`)
  - `laion/CLIP-ViT-L-14-laion2B-s32B-b82K` (MIT, ungated, `~1.7 GB`, `768-d`)

---

## Rules (Carried Forward; All Apply)

- **Programmatic freeze:** Build `frozen-settings.json` + `.sha256` sidecar by code before `E0`; print a structured diff for any amendment; every experiment script asserts exact hash match on startup and hard-stops on mismatch.
- **Zero hand-typed numbers:** Every number in every learning page and the final report is generated by `ep_tables.py` from verified result JSONs. Prose carries no numbers.
- **Decision tests vs. measurements:** `E1`, `E2`, and `E4` are pre-registered **Decision Tests** with falsifiable baselines and controls shown to fail each rule before use. `E3` is a **Measurement** (no pass/fail rule).
- **Exact GPU truth & hygiene:** Exact PyTorch CUDA float32 matmul with TF32 disabled (`torch.backends.cuda.matmul.allow_tf32 = False`) for exact kNN truth (`faiss` in `latent-basemap` venv is CPU-only). No silent fallbacks. Misses lead. Three map seeds for all decision tests; the worst seed decides.
- **Encoder consistency pin:** Any time `jina-v5-nano` is run under `transformers 5.14`, pin `rotary_emb.inv_freq` to `rope_theta = 250_000.0` in fp32 and assert `cos >= 0.999` on 128 saved rows. Any time a new vision encoder embeds from `pool-20m-thumbs256`, run `E0` alignment and thumbnail-drift audits first.
- **Read-only guard:** Every script checks a write-guard allowing writes ONLY under `gsv:/data2/latent-basemap-research/embedding-push-20261126/`. All earlier Plato folders, `ruler-20261109`, `local-surgery-20261123`, `/data2/monet`, `/data/embeddings`, `/data/chunks`, served Hunt worlds, and Moonshine articles are strictly read-only.

---

## E0. Pre-Flight Audit & Self-Tests (Gate, ~0.15 GPU-h)

Must pass completely before launching `E1`–`E4`:

1. **Row-alignment proof:** Verify exact row alignment across `random-2m/{dino,clip}` + `siglip-random-2m`, across `neomme-pairs-250k/pairs.parquet` + `caption_original_250k.parquet` + R3/R6 held-out image vectors, and across the first `5,000,000` rows of `fineweb-edu-sample-10BT-chunked-500` chunks vs saved `jina-v5-nano` shards (re-embed 128 rows with pinned `rope_theta=250_000.0` and assert median `cos >= 0.999`, min `cos >= 0.995`).
2. **Thumbnail-drift check for E2:** Verify exact row-to-thumbnail lookup from `random-2m` into `pool-20m-thumbs256` (assert 0 missing/corrupt thumbnails on a 1,000-row sample and on the full 1M E2 index). Re-embed 1,000 thumbnails with cached `openai/clip-vit-base-patch32` and compare against `random-2m/clip-substrate.f32.npy` (record median cosine and 15-NN overlap so any 256px WebP vs full-res quantization drift is measured and documented before E2 runs!).
3. **Unit tests (`tests/test_ep_core.py`):**
   - Weighted dual-substrate concatenation preserves unit norms (`||x||_2 = 1.0 ± 1e-6`) and exact `w=0` / `w=1` identity to single-encoder maps.
   - Centroid-slice text placement (`c_siglip` scoring) returns identical top-15 centroids to full-vector scoring when `w = 0.0`.
   - Shuffled controls fail Rules `E1`, `E2`, and `E4` on a 10K smoke fixture.

---

## E1. Dual-Substrate Fused Image Map (`DINOv2 + SigLIP 2`, Decision Test, ~1.2 GPU-h)

**Question:** Can one fused image substrate deliver *both* strong visual neighborhoods (`DINOv2`) and strong zero-translator human-text landing (`SigLIP 2`) on the exact same 3D map?

**Substrate construction on `random-2m` (`2,008,321` images):**
- Normalize `x_dino = L2(PCA768(DINOv2_1536))` using the production `pca768-model.npz` (so both halves are comparable dimension and match production DINO storage), and `x_siglip = L2(SigLIP2_1152)` (mean-centered per modality before L2-norm, with uncentered checked in `E0` so both conventions are transparent; freeze the centering convention in `E0`).
- Form fused vector: `x(w) = concat(sqrt(w) * x_dino, sqrt(1 - w) * x_siglip)` (`1920-d`, unit norm by construction).
- **Primary sweep:** `w ∈ {0.0 (pure SigLIP 2), 0.25, 0.50, 0.75, 1.0 (pure DINOv2)}`. Build 3 map seeds (`42, 43, 44`) using the production `place_rows_ms10` recipe (`K_fine = 65,536`, identical to Plato R1/R3 2M MONET maps) at `w ∈ {0.0, 0.50, 1.0}`, and seed `42` at `w ∈ {0.25, 0.75}`. If `w = 0.25` or `w = 0.75` is the best balance point on seed `42`, automatically run seeds `43` and `44` at that `w*` before evaluating Rule E1.
- **Storage-matched compressed arm (measurement beside primary):** At the best fused weight `w*`, fit `PCA-768` on `x(w*)` (same 768-d footprint as production DINO `M1`), build 3 map seeds, and score identically.

**Scoring (all three axes on identical query rows):**
1. **Visual fidelity (`DINOv2` exact truth on `random-2m` held-out 10K queries):** `B15`, `B100`, `B400` and ratio to pure `DINOv2` (`w = 1.0`, best native seed).
2. **Semantic fidelity (`SigLIP 2` exact truth on the same 10K queries):** `B15`, `B100`, `B400` and ratio to pure `SigLIP 2` (`w = 0.0`, best native seed).
3. **Zero-translator human-text landing (`83,100` held-out `pairs-250k` rows with `caption_original`):**
   - Place the `83,100` held-out images onto the fused 2M map using their `(x_dino, x_siglip)` vectors (giving each image its ground-truth room at `150` and `2,000` rooms on that map).
   - Place each held-out text query (`caption_original`, and separately `florence`) **with zero trained translator**: take its cached `SigLIP 2` text embedding `t_siglip`, score it against the `SigLIP 2` slice (`c_siglip`, re-normalized) of the fused map's `65,536` fine centroids, take the top-15 centroids, and call `place_rows_ms10`.
   - Score right room and right-room-or-5-nearest at `150` and `2,000` rooms, median/p90 distance in room radii, and break down by source dataset (LAION, COYO, CC12M, generated prompts) and word count (1–4, 5–10, 11–25, >25), directly matching Round 6 `H1`.

**Controls:**
- `ctrl-shuffled-fusion`: permute `x_siglip` rows independently of `x_dino` before fusing at `w = 0.50` (must fail at least one truth axis and text landing).
- `ctrl-random-text-place`: assign each text query to a random image's position (must fail text landing).
- **Baselines that must fail at least one clause:** pure `DINOv2` (`w = 1.0`, fails SigLIP truth and has no zero-translator text slice) and pure `SigLIP 2` (`w = 0.0`, tested against the DINOv2 visual clause).

**Rule E1 (Decision Test):**
Fused `DINOv2 + SigLIP 2` is promoted as a dual-purpose image basemap candidate if, at some `w ∈ {0.25, 0.50, 0.75}` (worst of 3 seeds):
1. `B100` ratio on `DINOv2` truth `>= 0.85` AND `B100` ratio on `SigLIP 2` truth `>= 0.85` (with `B15` and `B400` ratios reported prominently right beside `B100`; flag explicitly if `B15` ratio falls below `0.75` on either axis); **AND**
2. Zero-translator `caption_original` landing clears `>= 70.0%` right-room-or-5-nearest at `150` rooms (beating Round 6's best trained translator `59.6%` by `>= +10 pts` with zero training).

---

## E2. Within-Family Vision `keep-fine` Boundary Test (Decision Test, ~1.5 GPU-h)

**Question:** Did `keep-fine` fail on vision in Rounds 3–4 because it was *vision*, or because every vision pair crossed *training objectives* (`DINOv2` vs `CLIP` / `SigLIP 2`)?

**Setup on the first `1,000,000` rows of `random-2m` (`K_fine = 32,768`, `~30.5 rows/centroid`, matching the passing 500-token text density from R3/R5/R7!):**
- Embed those `1,000,000` images from `pool-20m-thumbs256` with two ungated same-objective vision backbones (fp16 saved to campaign dir, `~3.0 GiB`):
  1. `facebook/dinov2-base` (`768-d`, self-supervised — paired with existing `random-2m/dino-substrate.f32.npy` `DINOv2 ViT-g/14` `1536-d`!)
  2. `laion/CLIP-ViT-L-14-laion2B-s32B-b82K` (`768-d`, contrastive — paired with existing `random-2m/clip-substrate.f32.npy` `CLIP ViT-B/32` `512-d`!)
- *Important thumbnail-drift guard:* If `E0` finds that 256px WebP re-embedding drops `CLIP-B/32` self-cosine below `0.97` vs saved `random-2m/clip-substrate.f32.npy`, ALSO re-embed `CLIP-B/32` (tiny, ~6 min for 1M images!) from `pool-20m-thumbs256` so the CLIP pair has zero image-resolution confound, and report both raw-saved and thumbnail-matched numbers.
- Build 3-seed native maps (`42, 43, 44`) for each of the four encoders on the 1M rows, then run `keep-fine` in **both directions** for both within-family pairs:
  - `DINOv2-g/14 onto DINOv2-B/14` (upgrade) and `DINOv2-B/14 onto DINOv2-g/14` (downgrade)
  - `CLIP-L/14 onto CLIP-B/32` (upgrade) and `CLIP-B/32 onto CLIP-L/14` (downgrade)
- Also compute raw cross-encoder `mKNN@15`, `mKNN@1%`, fine-partition `AMI / seed_ceiling`, and linear `CKA` to extend Round 5 `R2`'s diagnostic table with within-family vision pairs!

**Controls:**
- `ctrl-shuffled-membership` (keep-fine with member assignments permuted; must fail quality).
- `native-aligned` (Procrustes 3D alignment of independent native map B onto map A; must fail stability).

**Rule E2 (Decision Test):**
`keep-fine` generalizes across modalities to same-objective vision upgrades if it clears Round 3's exact `U3` rule (`ratio15 >= 0.90`, `ratio100 >= 0.90`, `kept150 >= 0.80`, `median move < 1.0` radius, worst of 3 seeds) on **both directions** of at least one within-family vision pair (`DINOv2-B ↔ DINOv2-g` or `CLIP-B/32 ↔ CLIP-L/14`). Report each pair and direction separately; misses lead.

---

## E3. Jumper-Row Forensics & Ambiguity Diagnostic (Measurement, ~0.25 GPU-h)

**Question:** In `keep-fine`, what distinguishes the `8–20%` of text rows that jump `> 1` room radius into a different semantic region (and cannot be confined without breaking `B15`), and can those rows be identified from Map A *before* seeing Encoder B?

**Reused inputs (zero new maps, zero new text embeddings):**
- Saved `keep-fine` and native coordinates from Round 5 (`Qwen3 ↔ Jina` and `Nomic ↔ Jina` on `fw500`, `1M` rows) and Round 7 `M1` (`Jina ↔ Nomic` and `MiniLM ↔ bge-small` on `fw120`, `1M` rows), plus the underlying FineWeb chunk texts and shard-0 `jina-colbert-v2` token embeddings (`gsv:/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-colbert-v2/train/`).

**Definitions:**
- **Stayers:** rows keeping their 150-room region with 3D move `< 0.5` room radii.
- **Jumpers:** rows changing 150-room region with 3D move `> 1.0` room radii.

**Six pre-registered diagnostics (medians, IQRs, Mann-Whitney effect sizes, and single-feature + logistic AUROC predicting jumpers from Map A alone):**
1. **Top-centroid margin & room entropy in Map A:** `cos(x_A, c_1) - cos(x_A, c_2)`, `cos(x_A, c_1) - cos(x_A, c_15)`, and Shannon entropy over the 150-room labels of the row's top-15 Map-A fine centroids (tests whether jumpers already sit on multi-room semantic bridges in Encoder A).
2. **Hubness / reverse-kNN count:** Exact 15-NN in-degree in Encoder A and Encoder B on a 100K stratified subsample (tests whether jumpers are anti-hubs or global hubs).
3. **Local intrinsic dimension (LID):** Levina-Bickel MLE over exact 15-NN distances in Encoder A.
4. **Document structure & truncation:** Token count, Qwen3 512-token truncation indicator (on `fw500`), unique-word ratio, and TF-IDF lexical similarity to old-room vs new-room representative documents.
5. **Cross-pair document consistency:** On `fw500`, compute the Jaccard overlap and lift over chance between rows that jump under `Jina → Qwen3` and rows that jump under `Jina → Nomic` (same Map A, two completely independent target encoders!). High lift proves jumping is an intrinsic property of the *chunk* (ambiguity), not target-encoder noise.
6. **Multi-vector token dispersion (ColBERT check on shard-0 overlap of `fw500`):** Using saved `jina-colbert-v2` per-token embeddings, compare within-chunk token dispersion (`1 - mean_pairwise_token_cosine` and `1 - PCA1_explained_variance_ratio`) for jumpers vs stayers — directly testing whether jumper chunks contain multiple distinct sub-topics that single-vector pooling collapses differently across encoders.

**Reading aid:** Print 30 fixed-seed jumper chunks (`15` from `fw500`, `15` from `fw120`) with a 200-char excerpt, their old-room top-3 representative titles/excerpts, and their new-room top-3 representative excerpts. No pass/fail rule; this is a diagnostic measurement.

---

## E4. `keep-fine` Production-Readiness Gate: 5M Scale, Local-Surgery Composition & Landmark Churn (Decision Test, ~1.8 GPU-h)

**Question:** Does `keep-fine` survive two production requirements never tested in Rounds 3–7 — (a) **5M rows** with production-like fine centroid counts (`K_fine = 131,072`, `~38 rows/centroid`) and (b) **post-swap `Local Surgery` arrivals** of new documents embedded only in Encoder B?

**Three sub-checks:**
- **E4a (5M-row scale check):**
  - Take the first `5,000,000` rows of `fineweb-edu-sample-10BT-chunked-500` (existing `jina-v5-nano` embeddings already on disk across the first ~20 shards).
  - Embed the exact same `5,000,000` chunks with cached `nomic-embed-text-v1.5` (`137M` params, bf16, `~0.5–0.7 GPU-h` on RTX 5090, saved fp16 `~7.5 GiB`).
  - Build a 3-seed `5M` frozen Jina map (`K_fine = 131,072`, `~38.1 rows/centroid`, plus 3-seed native Nomic `5M` baseline maps for exact `ratio15` / `ratio100` scoring on 10K held-out queries — 10K exact GPU truth against 5M rows takes `< 2 min` on RTX 5090!).
  - Run `keep-fine` (`Nomic onto Jina 5M`) and score `ratio15`, `ratio100`, `ratio400`, `kept150`, `kept2000`, median/p90 move, and wall-clock/memory cost of the swap itself vs native rebuild.
- **E4b (Post-swap `Local Surgery` arrival composition):**
  - On the `1M` `Qwen3 onto Jina` `keep-fine` maps (3 seeds, reusing R3/R5 maps), take `100,000` held-out FineWeb-500 chunks from shard `10–11` (never present in Map A, embedded ONLY in `Qwen3`).
  - Ingest the `100K` batch into the post-swap `keep-fine` map using the production `Local Surgery` (`fit_all` / arrival placement) recipe from `local-surgery-20261123`.
  - Score **both** the `100K` newly arrived rows (against the full `1.1M` `Qwen3` exact truth) and the `1M` pre-existing swapped rows (checking zero regression from surgery, `ΔB15 >= -0.5 pts`, `ΔB100 >= -0.5 pts`, and room stability of untouched old rows `>= 98%`).
- **E4c (Landmark & Room-Centroid Churn Audit — measurement on E4a 5M maps):**
  - Measure per-room survival across the `150` top-level regions and `2,000` subregions: fraction of rooms retaining `>= 80%` member Jaccard overlap, fraction whose 3D centroid shifts `< 0.25` room radii, and fraction whose top-10 nearest exemplars to the room centroid keep `>= 50%` overlap (directly measuring whether existing Hunt-world room labels survive an encoder upgrade without re-labeling).

**Controls:**
- `ctrl-shuffled-membership` on 5M `E4a` (must fail quality).
- `ctrl-shuffled-arrivals` on `E4b` (new arrivals placed with random centroids; must fail new-row `B15/B100`).

**Rule E4 (Decision Test — production promotion gate for `keep-fine`):**
`keep-fine` clears the production-scale & composition gate for 500-token text basemaps if, on worst of 3 seeds:
1. **5M scale (`E4a`):** Clears Round 3's `U3` rule (`ratio15 >= 0.90`, `ratio100 >= 0.90`, `kept150 >= 0.80`, `median move < 1.0` radius) at `5M` rows (`K_fine = 131,072`); **AND**
2. **Surgery composition (`E4b`):** Post-swap `100K` new arrivals reach `>= 0.90` of native `B15` and `B100`, while pre-existing swapped rows lose `<= 0.5 pts` on `B15`/`B100` and retain `>= 98%` of their post-swap 150-room assignments.

---

## Order, Pages, and Report

Run in order: `E0` (hard gate) → `E3` (fast CPU/0.25h diagnostic first while verifying R5/R7 reuse) → `E1` (zero downloads) → `E2` (downloads `dinov2-base` + `CLIP-L/14`, ~2.1 GiB) → `E4` (`5M` Nomic embed + maps + surgery check).

Write four learning pages and one campaign report under `gsv:/home/enjalot/code/latent-labs/research/campaigns/embedding-push-20261126/`:
- `e0-audit-learning.md`
- `e1-fused-monet-learning.md`
- `e2-vision-keepfine-learning.md`
- `e3-jumper-forensics-learning.md`
- `e4-scale-surgery-learning.md`
- `ep-report.md` (misses first, generated decision table across `E1`/`E2`/`E4`, resource accounting, and explicit recipe recommendation for `latent-basemap` and `latent-hunt-lab`)

Add dated entries in `logs/topics/basemap.md` and `logs/topics/embeddings.md`.

---

## Limits

- **GPU:** `6.5` stage-hours ceiling (forecast `~4.9`: `E0` 0.15, `E3` 0.25, `E1` 1.2, `E2` 1.5, `E4` 1.8). One GPU job at a time through `coordination/README.md` lease with fail-closed wait; `26 GiB` VRAM cap; stop and report if `< 1 GiB` GPU memory free while allocating.
- **CPU:** `50` core-hours, max `12` threads, `OMP_NUM_THREADS=1` in workers; long jobs via `systemd-run --user` with `MemoryMax` and timeout `3x` forecast; silent `> 20 min` killed, diagnosed, rerun at most once.
- **Disk:** `35 GiB` new under `gsv:/data2/latent-basemap-research/embedding-push-20261126/` (plus `<= 2.5 GiB` model cache under `/data/hf/hub/`), maintaining `>= 150 GiB` free on `/data2` and `>= 100 GiB` free on `/data`. Nothing written to `/`, `/tmp`, or `/dev/shm`.
- **Network & Money:** `$0` spend. Network allowed **only** for fetching the two pre-registered ungated HF vision checkpoints (`facebook/dinov2-base` and `laion/CLIP-ViT-L-14-laion2B-s32B-b82K`, `<= 2.5 GiB` total) for `E2`. If either fails to download or requires auth, skip that arm cleanly, log the reason, and finish all other experiments.
- **Wall clock:** `9` hours. At the limit, finish the experiment in hand, skip remaining experiments, and still write `ep-report.md`.
- **Hard stop:** Any kernel line matching `nvidia_uvm`, `soft lockup`, or `general protection`; disk floor breach; resource ceiling reached; settings hash mismatch.
- **Read-only:** Every `plato-20261126*` folder, `ruler-20261109`, `local-surgery-20261123`, `/data2/monet`, `/data/embeddings`, `/data/chunks`, Hunt worlds, Moonshine articles. Code lives in `gsv:~/code/latent-basemap/experiments/embedding_push_20261126/`, tests in `tests/test_ep_core.py`. Commit locally by explicit path after each experiment; never `git add -A`; **no `git push`**.

---

## Not Known Going In

1. Whether concatenating `DINOv2` + `SigLIP 2` compromises local `B15` neighborhoods sharply even if `B100` stays above `0.85` (because visual-texture neighbors and semantic-caption neighbors disagree at fine scales).
2. Whether 256px WebP thumbnails in `pool-20m-thumbs256` introduce measurable drift relative to `random-2m/{dino,clip}-substrate.f32.npy` (tested explicitly in `E0`).
3. Whether `keep-fine` fails on vision because of modality (continuous pixel/patch geometry) or purely because Rounds 3–4 crossed training objectives.
4. Whether jumper rows are genuinely multi-topic chunks (predictable from Map-A entropy/margin and ColBERT token dispersion) or idiosyncratic encoder noise.
5. Whether `keep-fine` room stability holds flat from `1M` to `5M` rows when `rows/centroid` is held around `38` (`K_fine = 131,072`), or whether finer global crowding introduces new drift at `5M`.

---

## Prompt for the Executing Agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-embedding-push-20261126.md
in order: E0 (hard gate), E3, E1, E2, E4, then ep-report.md, and stop at its
gate. Unattended execution: no interim check-ins; your final message is the
only report.

Read first: that plan in full; the final Plato synthesis at
latent-labs/research/campaigns/plato-20261126/r7-report.md (plus r5-report.md,
r6-report.md, r7-m1-learning.md); latent-labs/coordination/README.md; and
/home/enjalot/code/CLAUDE.md. Reuse map/placement/surgery primitives from
~/code/latent-basemap/experiments/plato_20261126/ and local-surgery-20261123
without modifying existing campaign scripts; put new code in
~/code/latent-basemap/experiments/embedding_push_20261126/ and tests in
tests/test_ep_core.py.

Rules above all: programmatic frozen-settings.json + .sha256 asserted by every
script; every number in every page and report generated by ep_tables.py from
verified result JSONs (zero hand-typed numbers in prose); controls shown to
fail each rule before use; no silent fallbacks; misses lead; three map seeds
with the worst seed deciding; pin jina-v5-nano rope_theta=250_000.0 in fp32
whenever Jina runs; keep all earlier campaign folders, /data2/monet,
/data/embeddings, /data/chunks, hunt worlds, and articles strictly read-only.

Limits: 6.5 GPU-stage hours, 50 CPU-core hours, 35 GiB under
/data2/latent-basemap-research/embedding-push-20261126/ (floors: >=150 GiB free
on /data2, >=100 GiB on /data), 9 hours wall clock, $0 spend, network ONLY for
facebook/dinov2-base and laion/CLIP-ViT-L-14-laion2B-s32B-b82K (<=2.5 GiB).
GPU through the lease with fail-closed wait, 26 GiB VRAM cap, one GPU job at a
time; long jobs via systemd-run --user with MemoryMax and timeout; nothing on
/, /tmp, or /dev/shm. Hard-stop on nvidia_uvm, soft lockup, general protection,
<1 GiB free VRAM while allocating, disk floor breach, or settings mismatch.

Commit locally by explicit path after each experiment (never git add -A; no push).
```

---

## Launch Amendments (owner-approved 2026-11-26; these override the text above where they differ)

The owner approved launch on 2026-11-26 after the review in `review-embedding-push-and-midlayer-bridge-20261126.md`, and decided that **75% of rows keeping their room is acceptable for an encoder upgrade**. Round 7's final report (`research/campaigns/plato-20261126/r7-report.md`) is committed; read it.

**A1. Rows-kept line.** Wherever a rule in this plan uses `kept150 >= 0.80` (E2, E4), the decision line is **`kept150 >= 0.75`** by the owner's decision. Print the outcome against `0.80` beside it for continuity with rounds 3 to 7. All other clauses are unchanged.

**A2. E1, same-map baselines and what fusion buys.**
- Add two baselines scored on the same 2M maps and the same 83,100 held-out rows: (i) round 6's translator (`mixed-trained`, reuse its checkpoints) placing `caption_original` on the pure-DINOv2 map (`w = 1.0`); (ii) SigLIP 2 retrieval over the held-out images with the hit mapped to each map's rooms (retrieve-then-highlight).
- Score the pure SigLIP 2 map (`w = 0.0`) on all three axes and print how far it falls short of each clause. The fused map is only worth having if it beats `w = 0.0` on DINOv2-truth fidelity by more than the seed spread while landing text within 2 points of it.
- Rule E1 stands as written. Report beside it, with intervals, the fused map's text landing minus each same-map baseline.
- Report the bytes needed at query time for each route (centroid slices for the fused map; a SigLIP vector per image for retrieve-then-highlight).
- In E0, check that placement weights over the top 15 centroids are not flat when a SigLIP text vector is scored against image-centroid slices (report the ratio of the largest to the 15th weight for 1,000 queries, beside the same number for image queries). If they are flat, say so and add a temperature fitted on the fit split as a labelled variant.

**A3. E4, the configuration we actually serve.**
- Add a **production arm** beside the 500-token arm: the first 5,000,000 rows of `fineweb-edu-sample-10BT-chunked-120` with the saved `all-MiniLM-L6-v2` embeddings as the frozen map (prove row alignment as round 5 did), `K_fine = 65,536` (about 76 rows per centroid, the density of the 19.3M production map), and `nomic-embed-text-v1.5` embedded on the same rows as the new encoder. Three map seeds. Score exactly as E4a. This is the arm the promotion decision rests on; the 500-token arm at 38 rows per centroid is the favourable reference.
- State in the page that every map here uses round 1's quick recipe (e-means levels, UMAP top, chain), not the production trained top network. If under 0.7 GPU-hours remain uncommitted after everything else, build one production-arm map with the trained-top recipe and rerun the swap on it as a labelled extra.
- Drop the clause "retain >= 98% of their post-swap 150-room assignments" (surgery never moves existing rows, so it cannot fail). Replace it with: at most 5% of same-distribution arrivals end on newly minted centroids.
- E4b: add a second arrival batch that is new territory, built as round 2's topical split was (the rows of a random 20% of the map's coarse rooms are withheld from the map and arrive after the swap). Report arrivals' scores, rooms minted, and the false-minting share for both batches.
- Run E4c (room and landmark survival) on both arms.

**A4. E2, two confounds removed.**
- Embed **both** DINOv2 models (`dinov2-base` and `dinov2-giant`, the latter already cached from the surgery campaign under `gsv:/data2/latent-basemap-research/local-surgery-20261123/s0/models` or the HF cache; if it is not found locally, skip the DINOv2 pair and say so) from the same 256px thumbnails, on the first **500,000** rows, so resolution is not mixed into the comparison. Report the stored-vector result beside it as a labelled extra.
- For the CLIP pair use **`openai/clip-vit-large-patch14`** (same training data and objective as the cached `clip-vit-base-patch32`) in place of the LAION checkpoint, embedded with `clip-vit-base-patch32` from the same thumbnails on the same 500,000 rows. The download allowance is unchanged in size: `facebook/dinov2-base` and `openai/clip-vit-large-patch14`, at most 2.5 GiB together. The LAION checkpoint is not downloaded.
- `K_fine = 16,384` at 500,000 rows (about 30 rows per centroid, as planned).

**A5. E3, smaller.** Run diagnostics 1, 5 and 6 and the reading aid. Run 2, 3 and 4 only if time remains.

**A6. Order and limits.** E0, E1, E4, E3, E2. GPU ceiling **8.0** stage-hours; wall clock **11** hours; disk 45 GiB. The Mid-Layer Bridge campaign runs at the same time under its own agent: the GPU lease serialises the two, time spent waiting for the lease does not count toward a job's timeout or the "silent for 20 minutes" rule (log a heartbeat line while waiting), each campaign uses at most 8 CPU threads, and neither touches the other's code or output folders.
