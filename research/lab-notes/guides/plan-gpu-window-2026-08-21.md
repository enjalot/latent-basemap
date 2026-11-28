# Plan — GPU experiment window 2026-08-21

**Status: ARMED (owner-ordered 2026-08-21).** `window-waiter-20260821.service`
watches B1 (`round0268-seed43.service`, seal ~17:15Z / 1:15 PM ET); on
unit-down + idle GPU it launches `gpu-window-20260821` running
`latent-basemap/experiments/sandbox/run_window_20260821.sh`:
**wiki embed → 5 aesthetic-cross arms (§2) → ParamRepulsor 2M (§6) → 0.6dev
sweep (§3) → review-page rebuild.** BL SigLIP (§4) follows interactively;
B2 (seed44) launches on owner release. Logs:
`/data/latent-basemap/sandbox/logs/window-20260821.log` (+ per-stage logs).
Nothing here touches round evidence; the run checkout (R13) is untouched.

## 0. Prep completed today (no GPU)

- Sandbox arm-review page rebuilt: `http://gsv.local:8800/basemap-maps/sandbox/`
  — all 44 arms (2M–25M), renders + knobs + quick-FFR/spacing, star-shortlist +
  per-arm notes (localStorage), export button. Builder:
  `latent-basemap/experiments/build_sandbox_review.py`.
- umap-learn 0.6dev review agent running; report lands at
  `scratchpad/umap-06dev-review.md` → will be distilled into §3.
- Inventory confirmed: BL SigLIP2 embeddings = 1,080,814 rows, 1152-dim fp32
  (covers 61.5K / medium 217K / embellishments 417K / plates 385K);
  wikipedia-en chunks = 41.97M rows with `title` field ready for sidecar.

## 1. Wikipedia — embed once, project through every map (GPU: ~1–1.5h embed)

Goal: see the same 42M-chunk corpus land on the 2M / 50M / 100M frames; a
reusable OOD probe and a strong demo (a corpus none of the maps trained on).

1. Embed `/data/chunks/wikipedia-en-chunked-120/train` with all-MiniLM-L6-v2,
   fp16, batch ≥2048 → `/data/embeddings/wikipedia-en-chunked-120-all-MiniLM-L6-v2/train/*.npy`
   (42M × 384 × 2B ≈ 32 GB fp16; store fp16, cast per-batch at use — lazy
   memmap discipline). Estimated 60–90 min on the 5090; script prepared today,
   smoke-tested on a 10K slice.
2. Project through: 2M R0265 seed42, 50M R0267 seed42, 100M attempt-4
   preserved model (non-evidence, fine for exploration; swap to the sealed
   seed42 when R0268 completes). ~1 min per model (rehearsal: 100M rows in
   131 s).
3. Build map packs w/ density planes + LOD points + **title-bearing text
   sidecar** (`title — chunk text` per row). CPU, runs after the window closes.
4. Look at: does wiki fill the fineweb/redpajama/pile gaps or overlay them?
   Are the 2M vs 100M placements consistent (procrustes-free comparison via
   shared reserve anchors)?

## 2. Sandbox revival — the aesthetic × fneg cross (GPU: ~2h)

OWNER-PICKED 2026-08-21: five new 2M arms crossing the looser, better-looking
kernels with the promoted fneg mechanism — does fneg recover the FFR the soft
kernels gave up, and does the landmass look survive fneg? All dose ×2,
fneg_weight 1.0. Defined in `knobs_2m.py` (dry-runs verified, horizon 160,326):

| arm | kernel | min_dist | prior no-fneg FFR |
| --- | --- | --- | --- |
| `umap-md005-x2-fneg10` | umap | 0.05 | 0.2997 |
| `umap-md020-x2-fneg10` | umap | 0.20 | 0.2723 |
| `gc-a2-md000-x2-fneg10` | gcauchy α=2 | 0.00 | 0.2561 |
| `gc-a2-md005-x2-fneg10` | gcauchy α=2 | 0.05 | (new cell) |
| `gc-a2-md020-x2-fneg10` | gcauchy α=2 | 0.20 | (new cell) |

Comparison lines: promoted `umap-md000-x2-fneg10` = 0.3378; the fneg-free
counterparts above. ~22 min/arm ≈ 2h for all five; renders land on the review
page automatically. Follow-ups for any winner: wikipedia projection through
its model (§1), interactive pack, 6.25M scale-check (~40–60 min).

## 3. umap-learn 0.6dev ideas at 2M (GPU: ~20–30 min per arm)

Review done (agent report: `scratchpad/umap-06dev-review.md`; clone at
`scratchpad/umap-06dev`, HEAD 67ca365). 0.6dev is unreleased and very active;
its scale wins are label-prop init (replaces spectral), reproducible parallel
Adam kernels, and **calibrated hard-negative sampling** — MNIST-70K full fit
41.9s → 5.6s. NN-descent/spectral changes don't apply to our cuVS graph
stage; `parametric_umap.py` is untouched upstream.

Ranked candidate arms (each = one `knobs_2m.py` arm, promoted-recipe baseline
+ the single change, scored on quick-FFR/spacing/fog + review-page render):

1. **Rank-window hard negatives** (`umap/layouts.py:1395`): per epoch, project
   the 2D embedding on a random direction, argsort, sample negatives from a
   rank window around the anchor (upstream default 200K) with `(R/N)^0.75`
   repulsion correction. Arms: R ∈ {100K, 200K, 500K, uniform-control}. The
   most transferable piece — a candidate answer to our fneg band's job with
   O(N log N) mining instead of radius bands.
2. **tanh repulsion soft cap**: repulsive grad norm capped at
   `gamma·tanh(||g||/gamma)` instead of a hard clip. One-line, isolated.
3. **exclude-graph-neighbors negative filter** as a rider on #1 (false-negative
   avoidance — overlaps our fneg motivation; worth an interaction arm).
4. **Kernel annealing**: weakened exponents `a^1/4, b^1/4` for the first 25%
   of updates, then full kernel (from the recursive-init coarsening scheme).
5. (Stretch) coarse-to-fine pretraining against a fuzzy-union-coarsened ~125K
   layout — bigger lift, only if 1–4 leave time.

Arms 1+2+4 are independent single-file changes; a 5-arm sweep ≈ 2–2.5h GPU.

IMPLEMENTED 2026-08-21 (core.py + DeviceEdgeSampler, all default-off and
guarded; CPU end-to-end tested incl. save/load + fail-closed legacy-path
refusal; fneg baseline math byte-equivalent): `rankneg_window` (per-epoch
random-projection rank-window negatives + `(2W/N)^0.75` scale),
`rankneg_exclude_neighbors` (one bounded redraw), `neg_tanh_gamma`
(loss-space analog of upstream's ±4 repulsion clip), `kernel_anneal_frac`
(exponent ramp 0.25→1.0 over the first frac of the horizon). Sweep arms in
`knobs_2m.py`: rankneg100k / 200k / 500k (fneg OFF — rank negatives replace
the band), rankneg200k-xn, rankneg200k-fneg10 (interaction),
fneg10-tanh4, fneg10-anneal25 — 7 arms ≈ 2.6h.

## 4. SigLIP / BL images (GPU: graph ~10 min + ~15–25 min per arm)

Decision point (owner): the BL corpus tops out at 1.08M rows, so a true "2M
SigLIP suite" needs a second SigLIP-embedded corpus we don't have yet. Options:

- **A (recommended first): BL-only suite at 1.08M** — this is also the "map
  trained just on the BL images" ask; the two asks collapse into one suite.
  Steps: export parquet → fp16 npy substrate (CPU, prep today); cuVS k15 kNN
  graph on 1152-dim × 1.08M (GPU ~minutes); then the standard knob suite —
  promoted recipe arm + gcauchy arm + 1–2 others (~15–25 min each; dose scales
  with edges).
  Corpus planes: covers/medium/embellishments/plates as the 4-corpus overlay.
  Thumbnails (already streaming) + fname sidecar → future image-pack viewer
  with Flickr deep links.
- **B (later, reaches 2M): SigLIP2-embed a ~1M web-image sample** (LAION/
  DataComp subset) on the 5090 to mix with BL. Requires downloading ~1M
  images — bandwidth-bound, days not hours; belongs after the 4TB drive.
  Check first whether any public dataset ships SigLIP2 embeddings directly.
- Note: SISAP LAION (30M, on disk) is CLIP ViT-L/14 768-d — a *CLIP* suite is
  ready to go with zero embedding work if wanted as a bonus arm family; it is
  not SigLIP and stays in the CLIP plan (`plan-clip-basemap.md`).

## 5. latent-scope projection integration (CPU prep; GPU trivial)

Goal: use basemap models in latent-scope like SAE models — pick a checkpoint,
project a dataset onto the frozen frame.

- Base: `latent-scope` branch `basemap-projection` (ls-basemap + ls-umap-align)
  already exists; needs an adapter for the current `ParametricUMAP.save`
  checkpoint format (R0265 2M seeds / R0267 50M / R0268 100M when sealed) and
  registration so scopes can select "basemap projection" with a checkpoint path.
- Copy canonical checkpoints to `/data/checkpoints/pumap/` with a small
  `MODELS.json` (name, dim, train rows, lineage, non-evidence flags).
- Test datasets: `ls-fineweb-edu-100k`, `ls-dataisplural` (MiniLM-embedded)
  → project through 2M and 100M models, view in latent-scope.
- Deliverable: any MiniLM-embedded latent-scope dataset can be dropped onto
  any basemap frame; SigLIP/CLIP checkpoints join once §4 / the CLIP plan
  produce them.

## 6. ParamRepulsor at 2M — sandbox, not the evidence round (GPU: ~1–2h)

What it is: ParamRepulsor (Huang et al., `0201-paramrepulsor.md`) is the
closest published competitor to our recipe — a parametric PaCMAP descendant
whose core move is **hard-negative mining with strong repulsion**, the same
family as our fneg band and the 0.6dev rank-window idea (§3.1). The baselines
branch already pins it properly (`baselines/50m-paramrepulsor`: upstream
commit be8df72, source-closure SHA-verified adapter, R0270 2M study scaffold).
The owner wants the sandbox read now, NOT the 3-seed evidence round.

1. Env once: `experiments/setup_paramrepulsor_env.sh` (pinned commit, py3.10).
2. One seed-42 run, upstream defaults, on the same 2M substrate rows the
   sandbox arms use. It builds its own ANN/pair structure — that's part of
   what's being measured. Output: coordinates + its trained encoder.
   (~1–2h GPU budget; the R0270 scaffold's conservative estimate was 2–4h.)
3. Score with our sandbox instruments (quick-FFR@0.1%, spacing, fog) and add
   an "external baseline" card to the review page next to our arms.
4. It's parametric → project wikipedia (§1) through its encoder too: OOD
   generalization, theirs vs ours, same probe corpus.
5. Learn/compete: if it beats us on FFR or looks, §3's sweep already contains
   the borrow-their-trick arms (hard-negative windows, neighbor exclusion) —
   this run turns those from speculative to targeted. Sandbox only, no sealed
   claims; the pre-registered R0269/R0270 baseline rounds stay untouched for
   the paper's baseline table later.

## Suggested window sequence (owner picks/cuts)

| slot | item | GPU |
| --- | --- | --- |
| 1 | wiki embed (§1.1) | 60–90 min |
| 2 | wiki projections ×3 + any sandbox-pick projections (§1.2, §2) | ~10 min |
| 3 | BL SigLIP graph + first 2 arms (§4A) | ~45 min |
| 4 | ParamRepulsor 2M seed-42 (§6) | ~1–2h |
| 5 | 0.6dev arms (§3, count informed by §6's result) | 20–30 min each |
| — | packs, sidecars, renders, ls-integration (§1.3, §2, §5) | CPU, after window |

Worst-case all-in: ~6h GPU. Natural split if the window is short: slots 1–4
tomorrow (wiki + SigLIP + ParamRepulsor ≈ 3.5–4.5h), the 0.6dev sweep in the
next window with §6's result informing which arms matter. B2 (seed44) launches
whenever the owner releases the GPU — owner's call at window close.
