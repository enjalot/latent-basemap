# Plan: Plato Campaign — Testing Cross-Encoder Docking, Scale Horizons, SAE Alignment, and Linear Multimodal Ceilings

Written 2026-11-26; **revised 2026-11-26 (v2) after peer review and primary-source addendum** ([`review-plato-campaign-20261126.md`](review-plato-campaign-20261126.md)). **Status: approved & executing via Neon Executor (`P0` complete; `P1` running; `P2`/`P3`/`P5-pre` updated to v2 prior to execution).**

Designed as a **single compact campaign (~5.0 GPU-hours expected; 7.0 GPU-hour ceiling)** with one stop gate at the end (`plato-report.md`). Grounded in the [2026-11-26 PRH & global basemaps review](../research/reviews/2026-11-26-platonic-representation-hypothesis-and-global-basemaps.md) and notes [`0173`](../research/markdowns/0173-platonic-aristotelian-view.md), [`0231`](../research/markdowns/0231-modality-gap.md), [`0232`](../research/markdowns/0232-platonic-representation-hypothesis.md), and [`0313`–`0322`](../research/README.md#03130322--platonic-representation-hypothesis--cross-model-alignment-november-26-2026).

> **Revision v2 summary (2026-11-26, incorporating primary-source addendum `S1`–`S8` & items `#1`–`#10`):**
> - **Corrected Section 1 framing (`S2`, `S6`, `S8`):** Removed over-synthesized claims; stated accurately what `0173`, `0316`, and `0317` each show; noted that `0313` and `0319` concern LLM hidden states (embedding docking and multilingual embedding rotation are our own extrapolations/inspirations); and noted that `0314` Theorem 1 does not cover bad-view `DINOv2` and says nothing about InfoNCE or the modality gap.
> - **`P1` (`#7`):** Gave Rule 2 an explicit consequence (`<= 3.0 pts` docking-specific loss at 256 PCs $\Rightarrow$ 256 is shared-substrate rank; else full width).
> - **`P2` (`S1`, `S3`, `S4`, `#4`, `#5`, `#6`, `#8`):** Added **`k = N/100` (1%)** alongside `0.1%` and fixed-$k$; switched neighbor-overlap null to the **analytic `k/(N-1)`** formula (verified by permutation at `N=1K`); found `K*` at **2M** for all vision pairs and confirmed only the chosen `K*` once at **19.3M** (saving ~1 GPU-h); fixed `P2` room rule to **AMI ratio only (`>= 0.70`, no `ARI or AMI` double chance)**; reported both $H_0$ **MST edge overlap** (faithful to `0317`) and **merge-hierarchy correlation** neutrally; stripped Florence-2 opening phrases (`"The image shows …"`) from MONET captions and flagged synthetic-image share (`source: synthetic-z-image`).
> - **`P3a` (`S5`, `#2`):** Added a **matched 16,384-feature TopK-32 SAE arm** trained on the same 200K 120-token embeddings for both MiniLM and Jina, scored on `1,000`-sample pools (`mKNN@10`, faithful to `0318`) AND the full 84K pool, beside our production `49K`/`98K` SAEs.
> - **`P3c` (`#3`, `S8`):** Reduced FLORES-200 Procrustes to **top-64 and top-128 PCA components** (avoiding `768×768` overfitting on 997 `dev` pairs), reported `dev` beside `devtest`, and cited `0319` as inspiration.
> - **`P5-pre` (`S7`, `#1`):** Replaced Gate Conditions 1–2 with the `galilai-group/prh-proof` `paper/runs.csv` reading (345 runs, 0 GPU-h); kept the fast **ambient linear ceiling** (~0.3 GPU-h) at 10K and 100K (with Florence-2 openings stripped); **dropped all 36 joint 3D maps unless ambient opposite-modality share at `k=15, N=100K` exceeds `5%`**.

---

## 1. Purpose & Scientific Framing

Every `latent-basemap`, centroid tree, Hunt world, Lance index, and `latent-sae` dictionary we ship today is tied to one frozen encoder. Recent 2025–2026 papers raise concrete hypotheses relevant to multi-encoder cartography — each with specific scope limits that must be stated accurately:

- **Cross-model linear/orthogonal transfer (`0313`, `0315`):** Hazy Research's *Plato's Key* (`0313`, Nov 25, 2026 blog post, no paper/code) demonstrates closed-form orthogonal Procrustes transfer on **LLM factual-recall hidden states** (retaining 74% at 256 PCs); `vec2vec` (`0315`) demonstrates unpaired translation across sentence embedding models. Applying closed-form low-rank orthogonal docking to **frozen retrieval embedding basemaps (`P1`)** is our own extrapolation from `0313`.
- **Scale and granularity of alignment (`0173`, `0316`, `0317`):** These three papers do *not* claim "global $H_0$ skeletons survive while local structure dies":
  - `0173` (*Aristotelian View*): after permutation null-calibration, global *spectral* measures (CKA) largely lose their capacity trend, while *local neighborhoods* retain significant agreement.
  - `0317` (*Structure over Geometry*): at $N = 1{,}024$, relational structure survives over metric geometry at *both* local (`mKNN`) and global ($H_0$ MST edge overlap, correlating at `0.968` with calibrated `mKNN`) scales.
  - `0316` (*Back into Plato's Cave*): as pool size grows to 15M, **fixed-$k$** cross-modal `mKNN` collapses (`13.5% → 0.8%`), whereas **proportional-$k$ (`k = N/100`) is stable** (reflecting partial coarse agreement rather than fine convergence).
  - **What `P2` tests:** The shared Macro-Atlas idea rests on `0316`'s proportional-$k$ stability — `P2` is the first direct test of whether that fixed-fraction agreement translates into shared coarse **rooms** at 2M–19.3M scale.
- **Sparse linear features & multilingual geometry (`0318`, `0319`):** `0318` reports that matched 16,384-feature TopK-32 SAEs trained on evaluation embeddings typically align better than dense vectors on `mKNN@10` at $N = 1{,}000$, noting same-modality pairs as the main weak exceptions — which `P3a` tests with *both* a matched 16K/TopK-32 replication arm and our production `49K`/`98K` SAEs. `0319` studies multilingual LLM hidden states and synthetic grammars (serving as inspiration for `P3c`'s parallel-sentence embedding diagnostic, not a direct test of `0319`).
- **Good-view JEPAs (`0314`):** Balestriero & LeCun prove orthogonal convergence (Theorem 1) only when two modalities share a good-view positive-pair distribution; `DINOv2` (corruptions of one image) is a bad-view encoder under their own definition (governed by Theorem 2's weaker kernel-mismatch bound), and `0314` does not study InfoNCE, the modality gap, or pools beyond 5,000. Its own numbers (`0.184` `mKNN@10` at $N = 1{,}024$ after up to 940M web images; `0.109` at 21.6M samples vs. `Qwen2.5-72B = 0.154`) and `paper/runs.csv` already answer whether a ~1M-caption JEPA trained from scratch could beat cached encoders (`P5-pre`).

**Framing rule:** Treat every literature claim as a **hypothesis to test on our own spaces**, expecting some to fail or attenuate at million-point scale. Separate **Decision Tests** (falsifiable, baseline-verified decision rules) from **Measurements** (descriptive readouts with confidence intervals).

### Campaign Overview & Held Follow-Ons

| Step | Type | What it runs | Expected GPU-h | Decision or measurement |
| --- | --- | --- | ---: | --- |
| **P0** | Qualification | Row-alignment proofs, unit tests, raw cross-encoder neighbor agreement ceilings, Qwen3 truncation audit, pilot docked centroid-residual check *(DONE: all gates passed)* | 0.3 | Confirms data & scorers are well-posed; sets intrinsic agreement ceilings |
| **P1** | Decision Test | 3-stage funnel (exact GPU search $\to$ query map placement + `direct-to-pos` & `native-B-procrustes3d` $\to$ 2M whole-pool + 50/50 mixed + surgery for 1 winner). Includes single-encoder truncation baselines & explicit dimensional regimes | 1.5 | Is docking a viable way to query or upgrade a frozen map while keeping coordinates? |
| **P2** | Decision Test + Measurement | Neighbor overlap across $N$ (**`k = N/100` & `k = 0.001 N` headlines**, fixed-$k$ secondary; analytic null `k/(N-1)`); room **AMI** vs. **same-encoder seed ceiling** at **2M** + single confirm of chosen `K*` at **19.3M**; separate-encoder image↔caption curve (Florence-2 prefix stripped) + NeoMME separately; shared 4,096-row $H_0$ & spectral bands | 1.2 | At what room count $K^*$ does a shared Macro-Atlas hold? |
| **P3b** | Measurement | Per-room cross-encoder agreement overlay vs. log mass, TwoNN ID, hubness | 0.1 | Where on the map do encoders agree vs. diverge? |
| **P3a** | Decision Test | **Matched 16K/TopK-32 SAE replication arm** (at $N=1\text{K}$ & $84\text{K}$) + production `49K`/`98K` SAEs vs. centered dense on **120-token chunks** with paired query bootstrap CIs | 0.7 | Do SAE features beat centered dense vectors on matched and production setups? |
| **P3c** | Measurement | Parallel-sentence FLORES-200 (`dev`→`devtest`) with **PCA-64 / PCA-128** & full Procrustes (`dev` printed beside `devtest`) + descriptive FineWeb2 chunk check | 0.2 | How much cross-lingual separation is removable without overfitting? |
| **P5-pre** | Measurement + Gate | `prh-proof` `paper/runs.csv` curve (0 GPU-h) + **ambient-space linear ceiling** (`Qwen3`/`Jina` $\to$ `DINOv2` via Procrustes & ridge on 10K/100K MONET pairs, Florence-2 prefix stripped). **Skip all 36 joint 3D maps unless ambient opp-mod share @15 at 100K > 5%** | 0.3 | Exact linear multimodal interleaving ceiling on MONET; decides if any further multimodal map work is warranted |
| **Total** | | **Core Plato Campaign (v2)** | **~4.3–5.0** *(7.0 ceiling)* | **One stop gate: `plato-report.md`** |

**Explicitly held out (require separate owner sign-off):**
- **P4 (LLM internal factual recall / dark memories):** Removed from this campaign. If wanted later, write a standalone plan starting with a 2-hour fixed-relative-depth replication on three small ungated models.
- **P5 training (Good-View Text JEPA):** Not funded here. If a trained good-view arm is ever wanted after reading `runs.csv`, run `prh-proof`'s Flickr30k quick start (small model on 145K captions) rather than a custom 20-hour design.
- **19.3M whole-pool docking (`P1` extension):** Only if 2M passes in `P1` Stage 3.
- **Unpaired docking (`vec2vec`, `0315`):** Deferred out of this campaign.

---

## 2. Execution Rules & Statistical Guards

1. **Zero hand-typed numbers:** Every table is generated by `plato_tables.py` from verified raw `.json` files.
2. **Programmatic settings freeze:** `plato_settings.py` writes `frozen-settings.json` + `.sha256` sidecar and prints diffs on any update (if settings advance for v2 `P2`/`P3`/`P5-pre`, write the new frozen file programmatically with printed diff and record which step ran under which hash!). Every script logs `settings_sha256` and active parameters; mismatch is a hard stop.
3. **Controls run first:** Every Decision Test pass line is verified to fail on controls (`ctrl-random-rot`, `ctrl-shuffled-pair`, unaligned append).
4. **Statistical discipline:**
   - **Analytic null for `mKNN` (`S4`):** Under random permutation, expected `mKNN` is `k / (N - 1)` (chance correction $< 10^{-4}$ for $N \ge 10^5$). Use the exact analytic null for neighbor overlap at all $N$, plus a single $K = 200$ permutation check at $N = 1\text{K}$ to verify code agreement.
   - **Permutation nulls where needed (`0173`):** $K = 1{,}000$ permutations for `P0` alignment checks ($p < 0.01$); $K = 200$ ($\alpha = 0.05$) for CKA (capped at $N \le 100\text{K}$) and $H_0$ topology checks on the shared 4,096-row sample.
   - **Query bootstrap vs. fit seeds:** 1 deterministic anchor fit + 1,000-resample query bootstrap for closed-form SVD arms; multiple seeds (`42, 43`) only where real variance exists (`e-means`, `direct-to-pos` MLPs, maps).
   - **Strict role disjointness:** Verified index manifests separate anchor-fit, validation, heldout reference, and heldout query sets.
5. **Honest reporting:** Misses lead every summary. Never use "works", "robust", or "validated" for a missed line or a difference inside the CI/seed spread.

---

## 3. Verified On-Disk Assets (Audited 2026-11-26)

Runtime: `gsv:/data/venvs/latent-basemap/bin/python` (`torch 2.15.0+cu132`, `faiss 1.13.2` CPU-only — GPU exact top-k via PyTorch CUDA float32 TF32-off, `scipy 1.18.1`, `sklearn 1.8.0`, `transformers 5.14.0`, `safetensors 0.8.0`, RTX 5090 32 GB).
*(Important `P0` drift fix: saved FineWeb/FineWeb2 Jina embeddings and `Jina-98K` SAE used EuroBERT `rope_theta = 250_000`; `transformers 5.14` defaults to `1_000_000`, so all `jina-v5-nano` re-embedding in `P0`/`P2`/`P3a`/`P3c` pins `rope_theta = 250_000`!)*

| Asset | Verified GSV Path | Shape / Contract | Used By |
| --- | --- | --- | --- |
| **MONET 3-encoder 2M** | `gsv:/data2/monet/random-2m/{dino,clip}-substrate.f32.npy` + `gsv:/data2/monet/siglip-random-2m/substrate.f32.npy` | `2,008,321` rows $\times$ `{1536, 512, 1152}` (`f32`), exact identical row order (NOT a prefix of `pool-20m`) | `P0, P1, P2, P3b` |
| **MONET 2-encoder 19.3M** | `gsv:/data2/monet/pool-20m/{dino1536.f16,clip512.f32}.npy` | `19,344,847` rows $\times$ `{1536 f16, 512 f32}`, exact identical row order | `P0, P2` |
| **MONET DINO PCA-768 basis** | `gsv:/data2/monet/random-dino-6m/pca768-model.npz` | Frozen $1536 \to 768$ centered PCA + L2 | `P0, P1, P2, P5-pre` |
| **Frozen MONET 19.3M map (`M1`)** | `gsv:/data2/latent-basemap-research/ruler-20261109/m/hunt-monet/` | `19,334,153` rows; `levels/18/centroids.npy` (`262,144 × 768`), `map/coords3d.f32.npy`, `rows.npy` (read-only) | `P0, P1, P2` |
| **Local Surgery R4 final recipe** | `gsv:/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-final.json` | `fit_all_margin=0.033`, `1c`, `majority_side=true`, home spring, `top_up` | `P1` Stage 3 |
| **MONET 250K image+caption source** | `gsv:/data2/monet/neomme-pairs-250k/pairs.parquet` + `gsv:/data2/monet/neomme-pairs-500k/{substrate.f32,modality,pair_id}.npy`, `ids.json` | `250,000` matched rows (`100%` exact join to `pool-20m/id.npy`). **Caveat (`#8`):** captions are Florence-2 outputs opening with `"The image shows …"` (median 40 words) and include synthetic images (`source: synthetic-z-image`) — strip shared opening phrase before embedding and report synthetic share! | `P0, P2, P5-pre` |
| **FineWeb-Edu 500-tok chunks & embeddings** | `gsv:/data/chunks/fineweb-edu-sample-10BT-chunked-500/train/`, `gsv:/data/embeddings/fineweb-edu-sample-10BT-chunked-500-{jina-v5-nano,qwen3-0.6b}/train/` | Jina: 99 shards (`25.96M × 768 f16`); Qwen3: 11 shards (`1.54M × 1024 f16`, verified exact prefix `[:140000]`/shard in `P0`, `30.47%` truncated at `max_seq=512`) | `P0, P1, P2, P3b` |
| **FineWeb-Edu 120-tok chunks** | `gsv:/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/data-00000-of-00099.parquet` (`961,400` rows) | Fits `all-MiniLM-L6-v2` `max_seq_length=256` with zero truncation confound | `P3a` |
| **Cached encoders & SAEs** | `gsv:/data/hf/hub/` (`all-MiniLM-L6-v2`, `jina-v5-nano`, `Qwen3-Embedding-0.6B`, `nomic-embed-text-v1.5`, `siglip2-so400m-patch16-256`, `sae-all-MiniLM-L6-v2-stagej-49K`, `sae-jina-v5-nano-multilingual-98K`) | Pre-cached on NVMe; pure-PyTorch `CachedTopKSae` cross-verified to `0.00e+00` (`top_acts`) | `P1, P2, P3a, P5-pre` |
| **Staged FLORES-200 & `prh-proof`** | `gsv:/data2/latent-basemap-research/plato-20261126/cache/{flores200,prh-proof}/` | Already staged on NVMe (`7.6 MB` FLORES-200 across all 20 FineWeb2 langs + English; `16 MiB` `prh-proof` incl. `paper/runs.csv`). **Zero further downloads needed.** | `P3c, P5-pre` |

---

## 4. Stage P0 — Audit, Alignment Proofs, Ceilings & Pre-Checks (~0.3 GPU-h)

**Type:** Qualification gate *(completed cleanly on 2026-11-26; see `p0-audit-learning.md`)*.

1. **Row-alignment proofs:** FineWeb `Qwen3` (`min cos 0.99974`) and `Jina` (`min cos 0.99925` after `rope_theta=250k` fix) 128-chunk GPU re-embed proof; MONET `random-2m`, `pool-20m + M1/rows.npy`, and `neomme-pairs-250k -> pool-20m` checks (`K=1000` permutations, `p < 0.01`).
2. **Qwen3 truncation audit (`#12`):** Exact share of FineWeb-Edu 500-tok chunks exceeding `max_seq=512` (`30.47%` overall, `30.27%` of queries).
3. **Intrinsic raw cross-encoder exact neighbor ceilings (`#36`):** Exact `mKNN@15/@100/@400/@0.1%` for every pair (`fw1m Qwen3↔Jina: 53.5%`, `MONET CLIP↔SigLIP2: 17.9–34.1%`, `DINO↔SigLIP2: 14.2–26.3%`, `DINO↔CLIP: 10.7–25.1%`).
4. **Pilot docked centroid residual check (`#8`):** Cosine-to-nearest-$A$-centroid on `M1` `2^18` centroids for native DINO (`med 0.8849`) vs. docked CLIP (`0.5606`) and SigLIP 2 (`0.5183`).
5. **Self-tests (`p0_selftest.py`) & settings freeze (`frozen-settings.json` + `.sha256`).**

---

## 5. Experiment P1 — Docking Funnel: Linear Alignment vs. Direct Placement & Map Alignment (~1.5 GPU-h)

**Type:** Decision Test. **Question:** Given a frozen basemap + centroid tree on Encoder $A$, what is the cheapest and highest-fidelity way to place Encoder $B$ vectors into $A$'s coordinates — for (a) **querying $A$'s frozen world** and (b) **upgrading a mixed $A{+}B$ population**?

### Explicit dimensional regimes (`#2`)
Cosine preservation holds *only* in the equal-width (or matched-PCA-$r$) case:
- **Equal width:** `Nomic (768) ↔ Jina (768)` (true orthogonal rotation $O(768)$).
- **Wider $\to$ Narrower (lossy projection):** `Qwen3 (1024) → Jina (768)`, `SigLIP 2 (1152) → DINO PCA-768`, `SigLIP 2 (1152) → CLIP (512)`, `DINO PCA-768 → CLIP (512)`.
- **Narrower $\to$ Wider (subspace residual):** `Jina (768) → Qwen3 (1024)`, `CLIP (512) → DINO PCA-768`, `CLIP (512) → SigLIP 2 (1152)`.

### Three-stage funnel
- **Stage 1 — Exact GPU search (no map, 4,096 queries, 1 deterministic fit + 1,000 query bootstrap CIs):**
  - Controls: `ctrl-random-rot`, `ctrl-shuffled-pair`.
  - Arms: `procrustes` (centered orthogonal Procrustes + Frobenius spread before L2 norm, plus `centered-only` diagnostic; anchor sweep `1K, 5K, 25K, 100K`), `procrustes-pca-r` (`r ∈ {32, 64, 96, 128, 256, 384, 512, full}`) **beside the free single-encoder truncation baseline (`A@r vs A@full`, `B@r vs B@full`)**, `ridge-rescaled`, `whitened-procrustes`, and 2 vision chains (**wider middle:** `CLIP→SigLIP2→DINO`; **narrower middle:** `SigLIP2→CLIP→DINO`) + text chain (`Qwen3→Nomic→Jina`). Report `Qwen3` truncated vs. untruncated query split.
- **Stage 2 — Query map placement + practical competitors (4,096 queries):**
  - Top 3 Stage-1 embedding-docking arms + controls placed onto frozen `Jina` 1M chained map and frozen `M1` MONET centroids (`place_rows_ms10`), compared directly against:
    1. **`direct-to-pos` (3 seeds):** Small 3-layer residual MLP (`width=1024`) trained straight from Encoder $B$ to Encoder $A$'s 3D map position on the same 25K / 100K anchors.
    2. **`native-B-procrustes3d` (3 seeds):** Encoder $B$'s own native 3D map aligned to $A$'s 3D map via 3D Procrustes on anchors (reporting retrieval + normalized 3D RMS drift).
- **Stage 3 — Whole-pool 2M docking, 50/50 mixed upgrade & surgical repair (single Stage-2 winner only; 19.3M deferred):**
  - Full-pool query (`A`-truth & `B`-truth), **50/50 mixed-population upgrade** (native-$A$ queries, arriving-$B$ queries, cross-cohort mixed queries), and **`dock-plus-surgery`** (`fit_all`, `margin=0.033`) reporting **share of docked rows staying on existing $A$ centroids**, **new rooms minted**, and **`B15/B100/B400` lift**.

### Pre-registered Decision Rules (`P1`)
*(Verify controls fail every rule; display beside `P0`'s raw exact cross-encoder agreement ceiling!)*
- **Rule 1 (Docking vs. `direct-to-pos`):** Adopt embedding-space docking over `direct-to-pos` only if it matches or beats `direct-to-pos` within `1.0 pt` on `B400` (`A`-truth AND `B`-truth) while supporting centroid/index lookup without per-map retraining.
- **Rule 2 (256-d shared-substrate rank decision, `#7`):** If `procrustes-pca-256`'s docking-specific loss (additional drop beyond the single-encoder `PCA-256` truncation baseline) is **$\le 3.0$ pts of `B400`**, adopt **256** as the canonical shared-substrate rank; otherwise keep **full target width**.
- **Rule 3 (Mixed-population upgrade & surgery):** `dock-plus-surgery` is a viable differential upgrade (not a disguised rebuild) only if **$\ge 50\%$ of docked rows stay on existing $A$ centroids** AND it lifts arriving-$B$ `B15` by $\ge +5.0$ pts over pure docking without degrading native-$A$ queries by $> 0.5$ pt.

---

## 6. Experiment P2 — Scale Horizon & Macro-Atlas Room Ceiling (~1.2 GPU-h)

**Type:** Decision Test (`K*` Macro-Atlas) + Measurement (scale curves & spectral cutoff).

### Encoder pairs
1. **Vision cross-objective (19.3M neighbor sweep; 2M for `K*`, single confirm at 19.3M):** `DINOv2 (PCA-768)` $\leftrightarrow$ `CLIP (512)` across $N \in \{1\text{K}, 10\text{K}, 100\text{K}, 1\text{M}, 4\text{M}, 19.3\text{M}\}$.
2. **Vision same-objective (2M):** `CLIP (512)` $\leftrightarrow$ `SigLIP 2 (1152)` AND `DINOv2` $\leftrightarrow$ `SigLIP 2` across $N \in \{1\text{K}, 10\text{K}, 100\text{K}, 1\text{M}, 2\text{M}\}$.
3. **Text same-modality (1.5M):** `Jina v5 nano` $\leftrightarrow$ `Qwen3-0.6B` across $N \in \{1\text{K}, 10\text{K}, 100\text{K}, 500\text{K}, 1.5\text{M}\}$.
4. **Cross-modal — separate encoders on MONET 250K (`#8`, `#16`):** Strip shared Florence-2 opening phrases (e.g., `"The image shows "`, `"This image shows "`, `"The image depicts "` — log exact regex & % stripped!) from `gsv:/data2/monet/neomme-pairs-250k/pairs.parquet` captions, record the fraction of `source: synthetic-z-image` rows, embed with **`Jina v5 nano`** (`rope_theta=250k`) and **`Qwen3-Embedding-0.6B`** (caching to `OUT_ROOT/cache/monet250k_captions_stripped_{jina,qwen3}.f16.npy` for reuse in `P5-pre`!), and pair with matched **`DINOv2 PCA-768`** across $N \in \{1\text{K}, 10\text{K}, 50\text{K}, 250\text{K}\}$. Note plainly beside the curves that Florence-2 captions + synthetic images are a weaker stand-in for human alt-text.
5. **Cross-modal — single-model contrastive comparator (labeled separately):** `NeoMME images ↔ NeoMME captions` across $N \in \{1\text{K}, 10\text{K}, 50\text{K}, 250\text{K}\}$.

### Measurements & controls (`S1`, `S3`, `S4`, `#4`, `#5`, `#6`)
1. **Neighbor overlap across $N$:**
   - **Headlines (`S1`):** **Proportional `k = N/100` (1%, matching *Plato's Cave* Fig. 4)** AND **`k = max(10, floor(0.001 N))` (0.1%)**.
   - **Secondary:** Fixed-$k$ (`10, 15, 100`).
   - **Null calibration (`S4`):** Exact analytic chance null `k / (N - 1)` at all $N$, plus one `K=200` permutation check at `N = 1K` confirming code agreement. Linear CKA permutation nulls computed only on `N <= 100K`.
2. **Room agreement `K*` at `2M` (all 3 vision pairs) and `1.5M` (text) — NOT 20 fits at 19.3M (`#4`):**
   - Fit spherical `e-means` at $K \in \{64, 150, 512, 1800, 8192\}$ with **2 seeds (`42, 43`)** per encoder on the **2M MONET set** (all 3 vision pairs share identical 2M rows!) and `1.5M` FineWeb set to obtain the **same-encoder seed ceiling** (`AMI_same`, `ARI_same`).
   - **Confirm ONLY the chosen `K*` (or `K = 150` if none passes) once at `19.3M`** for `DINO ↔ CLIP` (2 seeds $\times$ 2 encoders = 4 fits instead of 20, saving ~1 GPU-h!).
   - Report **AMI** (primary decision metric) and **ARI** (diagnostic; NO raw NMI), ceiling ratios, and **6-room containment** (`cross_contain_6`, `native_A_contain_6`, `mass_share_6`, normalized excess `(cross - mass)/(native_A - mass)`).
3. **Shared 4,096-row topology & spectral diagnostics (`S3`, `#20`):**
   - Report both **$H_0$ MST edge overlap** (faithful to `0317`) and **single-linkage merge-hierarchy correlation** (ours) neutrally — neither claimed as primary over the other.
   - **Latent Functional Map (`0321`)** on the exact same 4,096 shared rows (normalized spectral distance + diagonal dominance in bands `[1..8]`, `[9..16]`, `[17..32]`, `[33..64]`).

### Pre-registered Decision Rule (`P2`, `#5`)
- **Macro-Atlas operating point `K*` (AMI only — no `"or"` double chance):** Largest $K \in \{64, 150, 512, 1800, 8192\}$ where (a) **`AMI_cross / AMI_same_mean >= 0.70`** AND (b) normalized excess 6-room containment **`(cross_contain_6 - mass_share_6) / (native_A_contain_6 - mass_share_6) >= 0.75`**.

---

## 7. Experiment P3 — Room Overlays, Matched + Production SAEs & Regularized Multilingual Alignment (~1.0 GPU-h)

### P3b — Per-Room Platonic Agreement Overlay (~0.1 GPU-h, Measurement)
Per macro-room (`K = 512, 1800` on `FineWeb 1M Jina vs Qwen3` and `MONET 2M DINO vs SigLIP2 vs CLIP`), correlate room `mKNN@15` and mean Procrustes residual with `log_mass`, TwoNN intrinsic dimension, and 15-NN hubness skewness (Spearman $\rho$ + 95% room bootstrap CIs) and emit Latent-Scope overlay JSONs.

### P3a — Sparse SAE vs. Centered Dense Alignment on 120-Token Chunks (~0.7 GPU-h, Decision Test; `S5`, `#2`)
- **Dataset:** `200,000` chunks from `gsv:/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/data-00000-of-00099.parquet` (`100K` fit, `16K` val, `84K` test, `4,096` queries), embedded with both `all-MiniLM-L6-v2` and `jina-v5-nano` (`rope_theta=250k`).
- **Two parallel SAE comparisons (closing `S5`'s confound!):**
  1. **Faithful `0318` Matched Arm (~0.2 GPU-h):** Train an identical **16,384-feature TopK ($k=32$) SAE** on the exact same 200K centered embeddings for BOTH `all-MiniLM-L6-v2` and `jina-v5-nano` (same architecture, same expansion target `F=16384`, same `k=32`, same training distribution, ~5 min each on RTX 5090!).
  2. **Production SAE Arm:** Evaluate our cached production SAEs (`sae-all-MiniLM-L6-v2-stagej-49K` vs. `sae-jina-v5-nano-multilingual-98K`).
- **Dual evaluation pools (`S5`):** Score BOTH on **20 random subsamples of $N = 1{,}000$ (`mKNN@10`, faithful to `0318`)** AND on the **full `84K` test pool (`mKNN@15/100/0.1%`, analytic null + Stage-1 Procrustes)** across: `x_raw`, `x_cent`, `a_sae_cos` (L2 sparse cosine primary), `a_sae_jaccard` (binary Jaccard secondary), `x_hat_sae`, and `x_resid` (`x - x_hat_sae`).
- **Decision Rule (`P3a`):** Sparse SAE codes beat centered dense embeddings only if `a_sae_cos` exceeds `x_cent` on `mKNN@15` (`84K` pool) by **$\ge +1.0$ pt AND strictly above the 95% paired query bootstrap CI** — evaluated separately for the **matched 16K/TopK-32 arm** and the **production 49K/98K arm** so production differences cannot mask or spoof the replication!

### P3c — Parallel-Sentence Multilingual Alignment (~0.2 GPU-h, Measurement; `S8`, `#3`)
*(Inspired by `0319`'s similarity-vs-alignment distinction; not a direct test of `0319`'s LLM hidden-state theory.)*
- **Regularized FLORES-200 evaluation (`dev` `997` $\to$ `devtest` `1,012`, 20 FineWeb2 langs + English, `jina-v5-nano` with `rope_theta=250k`):**
  - Because a `768×768` rotation has more free parameters than `997` `dev` sentences and will overfit (`#3`), compare: (1) raw, (2) per-language mean-centered, (3) **PCA-64 Procrustes**, (4) **PCA-128 Procrustes**, and (5) full 768-d Procrustes.
  - **Report `dev` scores directly beside `devtest` scores** (`Recall@1`, `Recall@10`, `mKNN@15`) for every arm so the train–test overfitting gap is plainly visible!
- **Descriptive FineWeb2 chunk-map check (`descriptive_non_causal: true`):** Report same-language 15-NN share on 50K chunks/language before/after per-language mean-centering, explicitly noting non-parallel topic mixes and length mismatch vs. FLORES.

---

## 8. Experiment P5-pre — `prh-proof` Scaling-Law Reading & Ambient Linear Multimodal Ceiling (~0.3 GPU-h)

**Type:** Measurement + Conditional Gate (`S6`, `S7`, `#1`).

1. **Zero-GPU scaling-law reading from `prh-proof/paper/runs.csv` (345 runs, `S7`):**
   - Extract the empirical alignment-vs-training-samples curve directly from `gsv:/data2/latent-basemap-research/plato-20261126/cache/prh-proof/paper/runs.csv` (alongside `phase_law_fit.csv` and `scaling.csv`), summarizing where 1M–21.6M-sample good-view models sit relative to cached off-the-shelf text encoders (`Qwen3`, `all-mpnet`, `CLIP text`) and LLMs (`Qwen2.5-72B`). This directly settles the former Gate Conditions 1 & 2 at 0 GPU-h.
2. **Ambient-space linear multimodal ceiling on MONET 250K pairs (~0.3 GPU-h, `#1`, `#8`):**
   - Reuse `P2`'s **Florence-2-prefix-stripped** caption embeddings (`Qwen3-Embedding-0.6B`, `Jina v5 nano`) paired with matched **`DINOv2 PCA-768`** (`100K` fit, `16K` val, `100K` heldout test; nested `10K` prefix), plus `SigLIP 2 So400m` (raw & centered) and `NeoMME` (centered) on the same heldout split.
   - Fit **centered orthogonal Procrustes** AND **tuned L2 ridge (linear upper bound)** onto `DINOv2 PCA-768` (plus `ctrl-shuffled` negative control).
   - Measure in **ambient cosine space** at $N = 10\text{K}$ and $N = 100\text{K}$:
     1. **Opposite-modality neighbor share** at `k = 15` and `k = 100` (with 95% query bootstrap CIs);
     2. **Median matched-caption rank** (joint $2N$ pool and image-to-text $N$ pool);
     3. **Calibrated cross-modal `mKNN@10` and `k = N/100`**.
3. **Conditional 3D map trigger (`#1`):** **Skip all 36 joint 3D maps** unless at least one arm exceeds **`5.0%` ambient opposite-modality neighbor share at `k = 15, N = 100K`**. Only if an arm clears `5.0%` in ambient space, run the 3-seed joint 3D map test (modality ROC-AUC, 3D opposite-modality share, within-image `B15` retention) for the clearing arm(s) + `siglip2-centered` control!

---

## 9. Ceilings, Layout & Stop Gate

- **Ceilings (whole v2 campaign `P0` + `P1` + `P2` + `P3` + `P5-pre`):**
  - **GPU:** **7.0 stage-hours** (forecast ~4.3–5.0 h). Single GPU job at a time via `gpu_lease`, `26 GiB` VRAM cap, stop under `1 GiB` free while allocating.
  - **CPU:** **45 core-hours** (forecast ~18–22 h), $\le 12$ threads, `OMP_NUM_THREADS=1` in workers.
  - **Disk:** **20 GiB** new under `gsv:/data2/latent-basemap-research/plato-20261126/`, keeping `/data2 >= 150 GiB` and `/data >= 100 GiB` free. Nothing on `/` or `/tmp`.
  - **Money / Network:** **$0** spend, **zero further downloads** (FLORES-200 and `prh-proof` are already staged on NVMe).
  - **Wall clock:** **10 hours** max. 3× forecast timeout; kill/diagnose after 20-min log silence.
- **Code / Outputs / Reports:** `gsv:~/code/latent-basemap/experiments/plato_20261126/`, `gsv:/data2/latent-basemap-research/plato-20261126/`, `latent-labs/research/campaigns/plato-20261126/` (`p0-audit-learning.md`, `p1-docking-learning.md`, `p2-scale-horizon-learning.md`, `p3-sae-multiling-learning.md`, `p5-pre-ceiling-learning.md`, `plato-report.md`), plus `logs/topics/{basemap,sae}.md`.
- **Stop Gate:** Hard stop immediately on `nvidia_uvm` / `soft lockup` / `general protection` (`journalctl -k`), disk floor breach, ceiling hit, `< 1 GiB` GPU free while allocating, or settings-hash mismatch. Do not stop for a missed decision rule. Single owner gate at `plato-report.md`; local commits by path after each step; **no push**.
- **Housekeeping note (`#10`):** Historical `research/markdowns/` contains two legacy double-assigned numbers (`0231` and `0232`); per `AGENTS.md` they are left unrenamed to preserve existing cross-references and noted in `research/README.md`.
