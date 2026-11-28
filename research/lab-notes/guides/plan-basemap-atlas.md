# Basemap Atlas Program — July 2026

**Scope:** ~2 weeks on GSV (RTX 5090) in `latent-basemap`.
**Goal:** train and validate publishable global parametric-UMAP basemaps for
*specific embedding models*, with an evaluation harness we actually trust.
**Written:** 2026-07-01, after a full review of the basemap experimental
history (`logs/topics/basemap.md`, `logs/process/2026-05-09_latent-basemap-local-experiment-setup.md`),
the repo, and the literature collection.

---

## 1. Where we are (review summary)

### What's proven

- **The objective fix (2026-05-11) works.** `positive_target_mode=binary`
  moved 50k held-out kNN from ~0.025 to 0.133–0.145, *matching or beating
  standard UMAP under the same protocol* (0.1332). The parametric net can fit
  real neighborhood structure; the "stuck at 5–9%" era was an objective bug
  (P_sym probabilities as BCE targets), not a capacity limit.
- **Graph density is the strongest lever found.** At 200k mxbai-64d,
  n_neighbors 15→50 moved held-out kNN 0.1735→0.1857; k=50 is the
  quality-first default.
- **Scale infra exists but has one missing piece.** 150M MiniLM FAISS IVF_PQ
  index + `edges_150m_k15.npz` are on disk; graph caching, manifests, and the
  config-driven runner all work locally. The `.npz` edge-list trainer is
  **not wired into `ParametricUMAP.fit()`** (`run_experiment.py:335` raises
  NotImplementedError) — this blocks everything above ~300k rows.
- **Plateaus identified honestly:** rows past 200k don't transfer
  (300k ≤ 200k across seeds), width/depth give train-only gains, lower LR
  hurts, the correlation-loss branch diverges reliably with log1p distances.

### What's misframed or unsettled

1. **We've been benchmarking on the wrong substrate.** Every recent scale
   experiment ran on 64-d mxbai ColBERT *per-token* vectors — the space our
   own 2026-05-02 log flagged as pathologically anisotropic (any two feature
   centroids at cosine ≥ 0.9) and hostile to Euclidean UMAP. The product goal
   is basemaps for *pooled sentence-embedding models* (jina-v5-nano, nomic,
   MiniLM). Absolute numbers from mxbai-64d tell us little about those; the
   plateau at 0.186 may be substrate-specific.
2. **The headline metric conflates three different questions** (see §2). In
   particular, "held-out kNN" k-NNs the 20% test rows *against each other*
   inside a small subsample — it measures neither map quality nor projection
   quality as the product experiences them.
3. **No floors or ceilings.** We never computed PCA-2D / random-projection
   floors or a same-protocol cuML-UMAP ceiling above 50k. Without the
   ceiling, "0.1857" is uninterpretable — 2D kNN recall has a low intrinsic
   ceiling and the right frame is *fraction of the achievable*.
4. **The objective is not actually settled.** The LS-SQuAD recipe
   (correlation_weight=150, loss ≈ −114, corr term numerically swamps the
   UMAP BCE — it is closer to sampled MDS than UMAP) and the mxbai recipe
   (binary targets, corr branch dropped after divergence) are *different
   objectives*. Old sweep conclusions (nn=100 best, pos_ratio effects) come
   from the broken-target era and should not inform current recipes.
5. **Stability — the actual product promise — has never been measured.**
   "Stable world map" means: same map across retrains (up to rigid
   transform), and new/out-of-domain data lands in sensible places.
   `ref_procrustes` against a single seed-dependent reference UMAP is not
   that. We have zero cross-seed stability numbers and zero
   out-of-domain-projection numbers for any basemap.

### Why the approach is still worth two weeks

- Parametric already ≥ nonparametric UMAP at 50k on the *hardest* substrate.
- Inference is a forward pass: any user dataset projects in seconds — the
  latent-scope integration (issue #81) has no nonparametric alternative.
- The graph pipeline is proven to 150M vectors; the 5090 builds 100k-row
  k=50 graphs in seconds and can build multi-million-row graphs in minutes
  with GPU FAISS.
- One genuine risk, named by the literature: contrastively trained embedding
  spaces are uniformity-pressured and near-isotropic
  (`0137-alignment-uniformity.md`, confirmed for our SAE spaces in
  `2026-06-14_seed-stability-and-umap-control.md`), so the global 2D layout
  is *underdetermined* — there is no dominant axis for the map to lock onto.
  Stability will likely require explicit anchoring, not luck. The program
  treats this as a first-class experiment, not a hope.

---

## 2. Evaluation harness rebuild (do this before any new training)

The review found three divergent metric implementations
(`experiments/run_experiment.py`, `autoresearch/prepare.py`,
`validate_umap.py`) and several protocol problems. Consolidate into one
module (`basemap/eval.py`) used by everything, with the protocol below.

**Caveat discovered 2026-07-01:** past runs saved only
`config.yaml`/`manifest.json`/`results.json` — **no model checkpoints and no
2D coordinates**. Nothing historical can be re-scored, visually inspected,
or stability-tested without retraining. Consequences: (a) every future run
must persist its coordinates parquet + model weights (see Week 0), and
(b) the first GPU task of the program is regenerating 2–3 reference
seed-replicate runs (~80 min each: mxbai 200k k=50, LS-SQuAD best recipe)
to feed the new harness, the stability metrics, and the viewer.

### 2.1 Three distinct questions, three metric families

**A. Map fidelity** — is the 2D layout faithful to the high-D structure of
the corpus it was trained on? (transductive; what the atlas viewer sees)

**B. Projection fidelity** — does a *new* point land near its true
neighbors *in the existing map*? (the product metric: user data is always
out-of-sample). Protocol: for each held-out query point, find its true
high-D k-NN **among the training corpus** (GPU FAISS, full corpus — not
within a subsample), project the query, and measure recall of those
neighbors in 2D among the training-map points. This replaces the current
"test rows k-NN'd against each other" metric, which measures a third,
less relevant thing.

**C. Map stability** — same recipe, different seed (or grown corpus):
how much does the map move?

### 2.2 The metric panel

Fixed protocol: 10k anchor points, neighbors computed against the **full
dataset** via GPU FAISS (never within-subsample), k ∈ {10, 50}, identical
across all runs and datasets. Report:

- **Local:** kNN recall (A and B variants), trustworthiness **and
  continuity** (we currently never compute continuity — T alone hides
  tears), at both k.
- **Global:** Spearman distance correlation on 100k sampled pairs (Pearson
  on raw L2 is dominated by mid-range distances in concentrated spaces);
  PaCMAP-style triplet accuracy (random triplets (i,j,k): does 2D preserve
  the high-D order of d(i,j) vs d(i,k)) — cheap, robust global metric from
  `0028-trimap.md`.
- **Density:** densMAP's ρ/r correlation (log local radius high-D vs 2D,
  `0005-densmap.md`) — one line of code, tells us if the map hides density.
- **Cluster/task level:** Leiden-cluster the high-D kNN graph once per
  dataset (the graph is the source of truth, `0007-umap-connectivity-clustering.md`);
  then in 2D measure neighborhood hit + silhouette against those labels.
  Add a **linear-probe gap**: logistic probe predicting cluster label from
  768-d vs from 2D coords; the accuracy gap quantifies information lost
  (`0113-linear-probes.md`).
- **Stability:** train seed pairs; after optimal rigid alignment
  (Procrustes) report residual disparity + anchor 10-NN overlap between the
  two maps (protocol adapted from `0139-sae-seed-stability.md`). For
  incremental retraining: coordinate drift of shared points.
- **Spatially resolved:** per-region (hex-binned) trustworthiness/continuity
  heatmap (`0019-tvisne.md`) — which continents of the map are trustworthy —
  rendered into the run's HTML report.

### 2.3 Floors and ceilings (computed once per dataset, cached)

- **Floors:** PCA-2D and Gaussian random projection through the same panel.
  Anything not clearly above PCA is not working.
- **Ceiling:** cuML (RAPIDS) GPU UMAP at the same n under the identical
  panel — feasible to ≥10M on the 5090 (`0006-gpu-umap.md`: 10M ≈ 10 min).
  Headline framing for every parametric run becomes
  **"% of nonparametric ceiling"**, plus the parametric-only stability and
  projection metrics the ceiling can't do.

### 2.4 Reporting rules

- Every result states its eval mode (map-fidelity vs projection) and anchor
  protocol; transductive and inductive numbers never appear in the same
  table without labels (the manifest system already supports this — keep it).
- Metrics on different substrates (mxbai-64d vs jina-768d) are never
  compared as absolutes, only as %-of-ceiling.
- Seeds: minimum 3 for any number that feeds a decision (current practice —
  keep; stdevs have been 0.001–0.007, so 3 is adequate).

---

## 3. Pre-flight geometry diagnostics (half a day, before training)

Per target space — MiniLM-384d, jina-v5-nano-768d (English + 3 non-Latin
languages), mxbai-64d-token as contrast — compute and log a one-page
"space passport":

- Anisotropy: mean cosine of random pairs (`0138-embedding-anisotropy.md`).
- Uniformity: Wang–Isola L_uniform on a 100k sample (`0137-alignment-uniformity.md`).
- Intrinsic dimensionality (TwoNN or correlation-integral estimate,
  `0062-intrinsic-dimensionality.md`) — justifies 2D feasibility and guides k.
- Eigenvalue-spectrum slope + kNN cluster entropy (`0133-geometry-of-concepts.md`).
- Hubness of the kNN graph (skewness of in-degree at k=50).

These predict which spaces will be easy/hard to map and whether cosine vs
L2 and pre-reduction matter.

**Geometry convention (2026-07-02):** the pipeline historically mixes
metric conventions (legacy `graph.py` Annoy `dot`, eval-panel L2,
passport cosine). This is benign iff embeddings are unit-normalized —
then all three are rank-equivalent — and every space currently on disk
is (verified). `basemap/eval.py` now records a `norm_check` in every
metrics.json and warns loudly otherwise. Rule: any new space is either
unit-normalized at ingest or gets an explicit metric decision before any
graph/eval runs; non-rank quantities (density corr, Pearson-on-distances)
are never compared across conventions. **Decision point:** jina-v5-nano is
matryoshka-style trained — test whether a truncated-dim graph (e.g. first
256 dims) reproduces the full-dim k=50 graph (edge overlap ≥ 90%). If yes,
graph construction at 20M+ gets ~3× cheaper (`0061-matryoshka.md`).

**RESOLVED 2026-07-01 (Week 0 passports —
`latent-basemap/experiments/results/passports/`):** matryoshka truncation
**fails** the threshold: 256d recovers only 67.3% of the full-768 k=50
edges (128d: 51.4%), though recall@10-of-50 is 96.2% — truncation is fine
for small-k lookup, not for the dense training graph. **20M+ graph builds
use full 768 dims.** Other passport findings: jina-en is mildly
anisotropic (mean cos +0.12) with high intrinsic dim (TwoNN 26, PR 202)
and only 4.7% variance in the top-2 PCs — confirming the
underdetermined-global-layout prediction; anchoring (§4) is expected to be
necessary, not optional. **jina-zh is an outlier risk for the multilingual
atlas** (mean cos +0.34 cone, hubness skew 4.0, max in-degree 1274) —
test cosine/centering and mutual-kNN symmetrization on the Chinese slice
before the Phase 2 multilingual step. mxbai-64d passport (mean |cos| 0.92,
33% var in top-2) quantitatively confirms §1's wrong-substrate call.

---

## 4. Map stability playbook

Stability is the product promise, so the mitigations get their own section.
Two distinct problems, different fixes:

- **Gauge freedom** — rotation/reflection/scale and discrete
  continent-swaps between seeds/retrains *on the same data*.
- **Semantic drift** — the map changes when the corpus grows or the
  recipe evolves.

**Measure first.** All stability numbers use gauge-invariant metrics:
post-Procrustes residual disparity, anchor kNN overlap between maps,
cluster-assignment consistency. Von Luxburg's caution
(`0053-cluster-stability.md`) applies throughout: stability ≠ validity —
always report next to fidelity, never instead of it.

Interventions, cheapest first (Phases 1/3 test them in this order):

1. **Canonical post-hoc alignment** — Procrustes-align every map to the
   reference via a fixed anchor set *before writing coordinates anywhere*
   (baked into the exporter, §5). Free; removes the rigid-transform
   component; cannot fix continent-swaps.
2. **Deterministic anchored initialization** — pretrain the encoder to
   regress PCA-2D or Laplacian-eigenmap coordinates (deterministic
   targets), then fine-tune with the UMAP loss. All seeds start in the
   same basin, so discrete rearrangements should mostly vanish. Cheap;
   a Phase 1 candidate.
3. **Reference-atlas distillation** — run nonparametric UMAP once, freeze
   that layout as a *versioned artifact* ("the atlas"); the parametric net
   regresses it, then refines on the graph with bounded LR. Stability
   stops being emergent and becomes definitional: the atlas is data, and
   changing it is a deliberate, semver-style release. Given the isotropy
   analysis (§1 — contrastive spaces have no dominant axes to lock onto),
   this is the *expected production design*; Phase 3 quantifies how much
   each anchoring level buys over unanchored training.
4. **Anchor loss for growth** — training v2 on corpus A+B adds
   `λ‖f_v2(x) − z_v1(x)‖²` on a sample of A; sweeping λ traces the
   drift-vs-quality frontier. This is the "atlas that grows" mechanism.
5. **Landmark pinning** — choose K landmarks (k-means centroids or curated
   concepts), lay them out once deterministically (MDS on landmark
   distances), pin them with a loss term. Named continents stay put across
   every retrain — the closest thing to geographic coordinates for an
   embedding space, and highly legible in the UI.
6. **Conditioning out nuisance factors** (`0013-conditional-tsne.md`) — if
   cross-corpus/cross-language consistency matters, condition the layout
   on known nuisance attributes (source, language) so the residual
   structure is comparable across retrainings. Hold in reserve for the
   multilingual step.

Existing hooks worth reusing: latent-scope's `umapper.py` already has
`--init` (seed a UMAP from an existing layout), `--align` (AlignedUMAP),
and `--seed` — useful for generating anchored nonparametric references.

## 5. Manual inspection: latent-scope + basemap gallery

Numbers won't catch everything; every experiment should be one click from
a rendered, comparable map.

### 5.1 latent-scope as the comparison UI

latent-scope's Compare page (`/datasets/:dataset/compare/`) already does
side-by-side with linked zoom, a transition morph, click-a-point → kNN in
both maps, and per-point drift coloring (displacement / relative /
neighborhood-Jaccard — the last is exactly our stability metric). A umap
entry is just `umaps/umap-NNN.parquet` (`x,y` in [-1,1]) + a small JSON —
no import tooling needed.

- **Exporter (`experiments/export_latentscope.py`):** every basemap run
  writes its coordinates — Procrustes-aligned per §4.1 — as a umap entry
  over a standard ~100k-row inspection sample (text from
  `/data/chunks/`, embeddings from `/data/embeddings/`), with
  `input.parquet`/`meta.json` written once per dataset. Every experiment
  becomes instantly comparable at `gsv.local`.
- **Per-point diagnostics:** the eval harness emits per-point projection
  error / kNN recall / drift as parquet columns, which feed the color-by
  feature below.
- **Generalizable features live as latent-scope issues,** not basemap
  hacks: [#131 color by arbitrary per-point metric column](https://github.com/enjalot/latent-scope/issues/131)
  and [#132 shared selection across Compare panes](https://github.com/enjalot/latent-scope/issues/132)
  (brush a region in map A, see it in map B — the continent-swap
  detector). Both compose: brush a suspicious region, color by error.
- Fix the broken `~/latent-scope-demo/ls-squad` dataset (bare symlinks,
  missing `meta.json`/`input.parquet`/umap JSON) as the first exercise.

### 5.2 Basemap gallery — small multiples beyond side-by-side

Two panes don't scale to "3 seeds × 4 recipes × 3 scales". Precedent: the
SAE feature-UMAP gallery at `~/.agent/moonshine/sae-feature-umaps/`
(self-contained D3 + canvas page, grid of scatter panels with shared
controls, hover detail, judgment coloring, served via `gsv.local:8800`).
Build the analogous **basemap gallery** at
`~/.agent/moonshine/basemap-gallery/`:

- Manifest-driven: a `manifest.json` lists umap parquets + metadata
  (recipe, seed, scale, eval scores); the page renders one canvas panel
  per map in a grid, sorted/grouped by any manifest field.
- Linked hover/selection by row id across all panels (the small-multiples
  version of #132), color-by-metric dropdown fed by the per-point
  diagnostics parquet, and eval-panel scores displayed per panel.
- Panels share the canonical alignment (§4.1) so maps are visually
  superposable across the grid.
- If the pattern proves out, it graduates into latent-scope as a Compare
  "grid mode" issue — prototype basemap-side first.

## 6. The program

Primary target model: **jina-v5-nano (768d)** — ~49M chunks already on disk
(3 English corpora + 20 languages), product-relevant, and the multilingual
atlas is a unique deliverable. Secondary: **MiniLM-L6-v2 (384d)** — the
150M graph already exists, making it the scale-stress benchmark. mxbai
ColBERT basemaps are explicitly deferred (wrong substrate for this goal;
revisit for the per-token SAE atlas later).

### Phase 0 / Week 0 — CPU-first engineering (days 1–3, no GPU required)

Everything here runs on CPU; the 5090 stays free (or runs the leftover
lr=0.002 cached-200k probe and the reference seed-replicate regenerations
in the background). Work packages, parallelizable:

1. **Eval harness** (§2) as `basemap/eval.py`: full metric panel including
   the stability metrics of §4, PCA-2D + random-projection floors,
   per-point diagnostics output, spatial T/C hex-bins; validated on
   synthetic data (swiss roll, blobs) since no historical checkpoints
   exist. CPU FAISS handles full-corpus neighbor queries fine at ≤1M.
   CPU umap-learn ceilings at 200k–500k; cuML ceilings ≥1M wait for GPU.
2. **Edge-list trainer**: wire `.npz` sources/targets into
   `ParametricUMAP.fit()` (or a dedicated scale trainer) with binary
   targets + on-the-fly negatives — the gap blocking >300k rows and the
   entire 150M asset. Developed and unit-tested on CPU with synthetic
   edge lists before the first GPU run.
3. **Run persistence**: every run saves its final 2D coordinates parquet
   + model checkpoint (the 2026-05 runs saved neither — see §2 caveat)
   and calls the latent-scope exporter.
4. **Space passports** (§3) + the matryoshka truncation graph-overlap
   test — all ≤100k–200k samples, CPU.
5. **Inspection stack** (§5): latent-scope exporter, ls-squad demo fix,
   basemap gallery scaffold populated with CPU-cheap projections
   (reference UMAP, PCA floor, small umap-learn runs).

GPU work begins only after 1–3 land: regenerate reference replicates,
close the lr=0.002 loose end, freeze the mxbai testbed, then Phase 1.

### Phase 1 — Objective experiments on the right substrate (days 3–6)

Testbed: jina-v5-nano English (fineweb-edu), 200k and 500k rows, k=50
cached graphs, 3 seeds for finalists. Current best recipe (1024×3 residual
bottleneck, binary targets, pos_ratio=0.20, a=1, b=1) is the control.
Candidates, each an isolated change:

- **Negative-sampling rate & distribution.** Sweep negatives-per-positive
  (the pos_ratio inverse) 4→20 and uniform vs degree-weighted noise.
  Theory says more negatives tighten the repulsion estimate as O(M^−1/2)
  (`137`); UMAP's default SGD does not faithfully optimize its stated loss
  (Damrich & Hamprecht — **gap in our lit collection, add a summary**:
  "On UMAP's true loss function" 2021, and Böhm/Berens/Kobak
  attraction–repulsion spectrum 2022; also NCVis).
- **In-batch negatives + temperature** (SimCLR/CLIP pattern, `59`/`60`):
  treat each batch's positive-edge endpoints as mutual negatives with a
  temperature-scaled similarity. Much higher effective negative count per
  FLOP on one GPU.
- **Mid-near pairs (PaCMAP, `27`)** as the global-structure term, replacing
  the divergence-prone correlation loss: per anchor sample ~6 random
  points, keep the 2nd-nearest as a "mid-near" positive with small weight,
  annealed PaCMAP-style. This is the highest-expected-value objective
  change — it targets exactly what the correlation loss was for, with a
  bounded per-pair loss instead of a batch statistic.
- **densMAP term (`05`)** at small λ, judged by the density metric.
- **Anchored initialization:** pretrain the encoder ~2 epochs to regress
  PCA-2D (or Laplacian-eigenmap) coordinates, then fine-tune with the UMAP
  loss. Deterministic anchor → attacks convergence *and* cross-seed
  stability simultaneously (`0034-spectral-embedding.md`,
  `0003-initialization-tsne-umap.md`). Variant: regress the cuML-UMAP
  teacher layout instead (distillation), then fine-tune on the graph.

**Gate at end of Phase 1:** pick ≤2 recipe changes that improve
%-of-ceiling on projection fidelity without hurting stability. Everything
else is frozen and logged.

**GATE STATUS (2026-07-02, after the overnight round —
`logs/process/2026-07-02_jina-200k-phase1-overnight.md`):** the carried
mxbai recipe collapses on jina at every k (density corr ~0.10 vs ceiling
0.24; recall itself is fine — k50 at 142% of matched ceiling).
**Mid-near pairs adopted as recipe core**: fixes half the collapse
(density 0.16, occupancy 0.77, Spearman 0.311 > ceiling) at unchanged
recall, and as a side effect is the best gauge-stabilizer tested
(cross-seed disparity 0.054 vs 0.348 unanchored, 0.129 anchored-init).
Round 2 (2026-07-02 evening) RESOLVED the collapse: negative-rate and
kernel probes were duds (the missing force is mid-range); mn_weight_scale
dose-response is monotone and at **w=4 the parametric map matches the
ceiling on density (0.24), beats it on recall@10 (141%) and Spearman
(0.325 vs 0.271), matches continuity — recipe frozen at
midnear mn_weight_scale=4.0** (29 min/run on the fast path, commit
9bbd60d). Next: re-run the §4 anchoring ladder on this healthy recipe
(local anchor overlap ~0.055 is now the open axis), then the 500k rung. New panel additions in force: Grassmann score,
collapse index, density-matched ceilings, render-before-verdict.

**GATE STATUS (2026-07-03/04, after the ladder + frontier + scale rungs —
`logs/process/2026-07-03_anchoring-ladder-and-scale.md`):** §4 stability
RESOLVED: init-only anchoring is erased by training; **distill + ongoing
hold (§4.3/§4.4) gives same-map-every-retrain** (cross-seed disparity
6e-5, anchor overlap 0.253, occupancy at ceiling) at 112% of ceiling
recall. The §4.4 λ frontier is nearly vertical (w 2→50: adherence
0.115→0.557, recall 114%→105% of ceiling) — **w=10–20 adopted as the
atlas default**. Projection fidelity (family B) measured: in-domain 84%
of transductive ceiling; cmn 6× worse → multilingual mix must include it.
Phase-2 scale: matched-compute %-of-ceiling erodes 141%→100%→41%
(200k→500k→2M, note-179 shape) and unanchored density degrades with n,
but **distill+hold at 500k restores density (0.26) and occupancy (0.898)
at 114% of ceiling** — the anchored-atlas design is also the scale
remedy. Open: distill+hold at 2M, teacher cost curve beyond 2M (GPU UMAP
or landmark teachers), mn-dose-vs-n, NUMAP baseline, w saturation
(w=100), multilingual mix.

### Phase 2 — Scale ladder on jina (days 6–10)

500k → 2M → 8M (English) → ~25M (English + 20 languages), using the
edge-list trainer and GPU-FAISS graph builds (IVF-Flat to ~8M; IVF_PQ
above, with a recall@k≥95% check against exact search on a 100k probe —
the ANN-recall→metric-bias propagation is a known unknown, measure it once).

- Matched-compute protocol: scale epochs down as rows scale up (fixed
  total edge-samples) so "more rows at same compute" is separable from
  "more compute" — the 300k≤200k finding never controlled for this
  (300k@60ep saw 1.5× the gradient steps of 200k@60ep *and* still lost;
  re-test under the new objective before concluding rows don't help).
- Track: %-of-ceiling (ceiling computable to ~10M), projection fidelity
  from a held-out corpus (train on fineweb-edu+RPJ, project pile), 5090
  wall-clock and RSS (lazy memmaps per the ≥2 GiB rule).
- Multilingual step: does one map place 20 languages as stable continents;
  per-language projection fidelity; does an unseen language (hold one out)
  land coherently.

### Phase 3 — Stability & anchored retraining (days 8–12, interleaved)

The product-defining experiments, executing the §4 playbook ladder; all
cheap relative to Phase 2 training.

- **Cross-seed stability:** 3 seeds at 2M, unanchored vs anchored-init vs
  reference-atlas-distilled (§4.2–4.3); Procrustes-residual + anchor
  kNN-overlap. Hypothesis from the isotropy analysis: raw stability will
  be poor; each anchoring level should buy a measurable jump.
- **Anchored growth (§4.4):** train v1 on corpus A (e.g. 2M fineweb-edu);
  train v2 on A+B (add RPJ) with the anchor loss on a sample of A.
  Measure drift of A vs projection quality of B across λ. This is the
  "stable atlas that grows" claim — currently untested.
- **Landmark pinning (§4.5):** pilot with K≈256 k-means landmarks at 2M;
  check pinned-continent stability vs fidelity cost.
- **Out-of-domain projection:** project BEIR corpora (already at
  `/data/embeddings/beir`) and one fineweb2 language absent from training
  through the English basemap; spatially-resolved T/C shows where the map
  generalizes vs collapses.
- All comparisons inspected in the gallery (§5.2), not just scored.

### Phase 4 — MiniLM 150M stress run + deliverables (days 11–14)

- One 150M-edge-list training run (MiniLM, existing `edges_150m_k15.npz`)
  as the scale proof: wall-clock, throughput, quality vs a 15M slice.
  k=15 uniform edges are fine for binary targets; no P_sym needed.
- **Publish:** `basemap-jina-v5-nano-{en,multilingual}` (and
  `basemap-minilm-l6-150m` if the stress run is respectable) to HF with
  the latent-sae save/load pattern + a model card that ships the full
  eval panel and the space passport.
- Logs per `logs/README.md` (topic entry + process files per phase),
  moonshine HTML report with the map renders + spatial T/C heatmaps,
  and a research-guide §2 update.

### Explicit non-goals (this cycle)

- ColBERT per-token basemaps (wrong geometry for this goal; needs its own
  design — cosine/centering per `2026-05-02_feature-umaps-and-coactivation.md`).
- nomic-embed-text-v1.5 at scale (no local embeddings; would cost ~a day
  of 5090 embedding first — queue behind jina results, reconsider at the
  Phase 1 gate since research-guide §6 names it for HF publication).
- Billion-scale / 250M FineWeb-edu — after this program proves 25M.

---

## 7. Budget sanity (5090 wall-clock)

| item | est. |
| --- | --- |
| cuML ceilings (200k–10M, ~6 datasets) | ~2–4 h total |
| Phase 1: ~12 recipe runs × 200k–500k × 3 seeds (finalists only) | ~1.5–2 days GPU |
| Graph builds: jina 2M/8M/25M k=50 | minutes–~1 h each |
| Phase 2 ladder runs (matched compute, ~4 scales × 2 recipes × ≤3 seeds) | ~2–3 days GPU |
| Phase 3 stability (mostly reuses Phase 2 checkpoints + short anchored runs) | ~1 day GPU |
| 150M stress run | ~0.5–1 day GPU |

Fits two weeks with headroom for the usual 30% of surprises. Everything
logs to wandb + manifests as today; the eval panel runs on GPU FAISS so
per-run eval stays under ~5 min even at 8M.

## 8. Success criteria

1. Parametric ≥ **85% of the cuML ceiling** on map-fidelity kNN@50 and
   trustworthiness at 2M (it already beat the ceiling at 50k on mxbai —
   this should be attainable).
2. Projection fidelity (new-point neighbor recall into the map) reported
   for the first time, with an out-of-domain number ≥ 70% of in-domain.
3. Cross-seed anchored-recipe stability: post-Procrustes anchor 10-NN
   overlap ≥ 0.5 (vs an unanchored baseline we expect well below that).
4. One 25M-point multilingual basemap and one 150M-point MiniLM run
   trained end-to-end locally; at least one basemap on HuggingFace with a
   full eval-panel model card.
5. Every published number reproducible from a config + manifest under the
   single consolidated eval module.

---

## 9. Addendum (2026-07-09): the path to 100M+ diverse training

> **2026-07-10 update:** Track 1 completed and the §9.4 gates resolved green
> (see `logs/topics/basemap.md` 2026-07-10 and
> `logs/process/2026-07-09_track1-scale100m.md`). The month-long,
> execution-grade continuation — frozen eval standard, pre-registered
> decision rules, Phases A–D to 150M + the 25M diverse atlas — lives in
> **`guides/plan-basemap-100m.md`**, which supersedes this section's Track
> 2/3 sketches.

**Written after the scaling-law week** (`logs/process/2026-07-07_fidelity-scaling-law.md`,
`gsv:/data/latent-basemap/scaling_law.json`), in answer to the owner's
question: *"can we train on a very diverse corpus at 100M+ samples, like the
SAE does — are we tracking toward that?"*

### 9.1 Verdict

**Split.** For a *global* diverse atlas at 100M+: tracking well — density is
flat with N (N^−0.11; corrected 8M density 0.595–0.75 after the FAISS bug
fix), 8M trains on one 5090 in 3 h, the 1/N law is distribution-robust (the
mixed-corpus 4M point falls on the fineweb-only line), and babel-200k shows
all 20 in-mix languages within 0.5–1× of English recall (cmn worst at 0.47×,
vs 6× when OOD). **Diversity is not the bottleneck; scale is.**

For *SAE-like local fidelity* at 100M: not with recall@10 as the KPI. The
nonparametric ceiling itself decays N^−0.53 (extrapolated recall@10 ≈ 0.3% at
100M; a 4096² render has 16.7M pixels — 100M points is 6/pixel, so exact
10-NN is sub-pixel structure). The SAE analogy breaks on the codomain: an SAE
absorbs 100M samples because capacity (feature count) grows with data; a
2-D map is a fixed-information bottleneck no encoder can widen.

### 9.2 What "learning at 100M scale" can mean — three measurable reframings

1. **Close the gap to the ceiling.** Parametric falls from 140% of ceiling
   (200k) to 30–40% (2–4M) — but the ladder was *matched compute* (per-point
   visits ∝ 1/N) and *fixed capacity* (1024×3 at every scale). The SAE
   program scales both with data; the ladder scaled neither. Bounded upside
   (~2.5× at 4M, to a still-decaying ceiling), but unmeasured.
2. **Coarse fidelity instead of exact-neighbor fidelity.** The atlas question
   at 100M is "did you land in the right neighborhood", not "are your 10-NN
   adjacent". Density says regional structure holds flat; the cluster-level
   metrics already specified in §2.2 (Leiden cluster-hit, linear-probe gap,
   fixed-map-resolution recall) have never been run along the scale ladder.
3. **Projection fidelity as the thing that scales.** The true SAE analogue,
   unmeasured: with more training data, does an *unseen* point land better?
   The encoder does learn from more data even though the codomain can't hold
   more detail.

### 9.3 The plan — three tracks

**Track 1 — decide the science (~1.5–2 GPU-days, ≤4M scale):**

- **E1 compute-scaling arm**: 2M + 4M at 1×/2×/4× the matched budget on
  fuzzy+pr05. ("Epochs hurt past 30" dates from the broken uniform-weight
  era — re-test.) Does recall follow compute or N?
- **E2 capacity arm**: 4M at 2×/4× width, crossed with E1's best compute.
  Together: "Chinchilla for maps" — is the ceiling gap recoverable?
- **E3 coarse-fidelity panel**: add Leiden cluster-hit, fixed-resolution
  recall, linear-probe gap to the fused GPU scorer; retrain nested rungs
  200k/500k/2M (coords gone) — this simultaneously fills the exact-density
  re-measurement hole from the FAISS bug. Hypothesis: flat like density.
- **E4 projection-fidelity vs N**: one fixed held-out query set projected
  through the 200k/2M/8M checkpoints, scored at coarse granularity. The
  single most decision-relevant unmeasured number.

**Track 2 — engineering ladder to 100M+ (parallel):** streamed-X training
(memmap → pinned → GPU; OTF SAE producer precedent 370–470K/s), 16M jina
first; the **150M MiniLM run** (embeddings + `edges_150m_k15.npz` + index
all on disk; k=15 uniform edges fine with binary targets) as the fastest
100M+ datapoint; fix the mid-near CUDA crash at 8M
(`CUDA_LAUNCH_BLOCKING=1`) — post-bug-fix the dial is gentle (1.3×) so this
is de-risking; 3D-output variant at scale (2.9× local recall, free).

**Track 3 — the diverse atlas deliverable:** close out babel
(continent-stability render, held-out-language projection); 25M jina graph
(en + 20 langs, full 768d per the matryoshka finding) → diverse-atlas run
with fuzzy+pr05 + 3D; anchoring at scale under the new recipe — the 2M
distill+hold cliff predates the fuzzy fix and needs a re-run; test
subsample-teacher distillation (no teacher can exist at 100M; cuML OOMs at
8M) and **anchored growth** (v1 at 8M → v2 at 25M holding v1), the only
viable 100M stability story.

### 9.4 Decision gates

- E1/E2 bend the curve → scale compute/capacity with N; the 100M local
  target becomes %-of-ceiling.
- E3/E4 flat or improving → recall@10 formally retired as the scale KPI;
  atlas KPI = coarse fidelity + density + projection fidelity; proceed to
  the 150M / 25M runs.
- Everything null (coarse metrics also ~1/N, compute/capacity don't help)
  → a monolithic 2-D map at 100M carries only global structure; pivot to a
  **hierarchical atlas** (global basemap + per-region refinement maps /
  zoom levels) — likely the right product shape regardless.
