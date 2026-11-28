# Plan — teacher distillation: 0.6dev layouts → parametric encoder

**Status: DESIGN (owner-ordered 2026-08-21). Sandbox only; no rounds until a
2M gate is met.** Motivated by the measured gap from the 2026-08-21 window
(`logs/process/2026-08-21_gpu-window.md`): upstream umap-learn 0.6dev
(transductive, CPU) scores **0.4798** quick-FFR at 2M vs our best parametric
**0.3690** (fneg10+tanh4). The prize is up to **+0.11 FFR** at 2M — if a
projectable encoder can inherit transductive layout quality.

## Why this could work — and the real question

The 0.6dev layout already exists for our 2M substrate
(`gsv:/data/latent-basemap/sandbox/2m-knobs/upstream-06dev-2m/coordinates.npy`,
2.7 min CPU to reproduce). Distillation = train our encoder (same
ResidualBottleneckMLP) to REPRODUCE that layout instead of (or alongside)
optimizing the UMAP loss from scratch. The teacher's positions are free
supervision; the encoder provides what the teacher can't: projection of new
corpora, a stable reusable frame, scale beyond an optimizer pass.

The real question is not "can an MLP fit 2M targets" (it can, that's
regression) but **what the fit costs where the encoder has to compromise**:
the teacher's layout need not be realizable as a smooth function of the
embedding — points close in 384-D that the teacher separated (or vice versa)
force the encoder to average. Where that averaging lands (FFR drop vs teacher?
OOD behavior on wikipedia?) is the experiment.

## Phase T1 — pure regression sandbox (2M, ~3 arms × ~15 min GPU)

Train encoder on (X → teacher_xy) with Huber loss (teacher coords have heavy
tails), same architecture/optimizer as the promoted recipe, horizon matched
to the ×2 dose budget for comparability:

- `distill-huber` — pure regression.
- `distill-huber-2x` — 2× longer, checks whether fit quality saturates.
- (control) teacher itself + our best trained arm, same instrument.

Score: quick-FFR@0.1% of the ENCODER's output on the 2M truth, plus
teacher-agreement (median 2D distance encoder-vs-teacher, in teacher-radius
units). PASS gate to T2: encoder ≥ 0.42 (i.e., keeps ≥ 2/3 of the teacher's
margin over 0.3690).

## Phase T2 — generalization probes (the decisive phase)

1. **Reserve-style FFR**: project held-back rows (not in the teacher fit; the
   teacher never saw them, the encoder never trained on them) and score
   discovery. This is the honest parametric-value test — the teacher cannot
   compete here at all.
2. **Wikipedia projection**: qualitative + corpus-plane renders vs the same
   projection through the promoted map (already on disk from the window).
   Does the distilled frame place an OOD corpus coherently, or does teacher
   overfit shatter it?
3. Seed stability: 2 replicate distillations, pairwise procrustes disparity
   vs the trained-recipe family band.

## Phase T3 — hybrid + scale (only if T2 passes)

- Hybrid loss: `distill + λ·umap_bce` (λ ∈ {0.1, 0.3}) — the UMAP term as a
  regularizer that keeps the map functionally smooth where the teacher is
  unrealizable; may beat both parents.
- 6.25M teacher (0.6dev CPU ~8 min, RAM fine) → distill → does the gap hold
  at the next rung? 50M teacher is ~1–2 h CPU / 77 GB fp32 — feasible on gsv;
  100M teacher (154 GB fp32) does NOT fit RAM — the flagship recipe is NOT
  threatened; this is a ≤50M quality play and/or a v2 ingredient.

## Costs and non-goals

Whole T1+T2 ≈ 1.5–2 h GPU + minutes of CPU. NOT a change to the promoted
recipe, the R0268 flagship, or any sealed lineage; if it graduates, it enters
as a new family with its own 2M calibration per protocol (future ladders
include the 2M rung — standing rule). Teacher provenance pins the 0.6dev
clone HEAD (67ca365) + seed, since upstream is unreleased and moving.
