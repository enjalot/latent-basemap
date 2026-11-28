# Plan — the 30M program (owner direction 2026-08-23, DRAFT)

> **2026-08-28 STATUS: NOT SCHEDULING AUTHORITY.** A 4th external review
> found image_map_pipeline trained with UNSEEDED model init (knobs_2m was
> seeded) — all image-runner effects smaller than ~0.018 are PROVISIONAL
> pending seeded reruns (device-int8 quality parity, both mixture-finalist
> wins, neck/width small increments, md010 delta). Gates and sections below
> predate: the seeding correction, the projection-as-product gate, the
> head-size experiment (2M/4M nested heads vs 6.25M direct → possibly NO 30M
> training at all, project instead), and the device-int8 transport verdict
> (0.987× resident — C1 demoted to 100M fallback). Rewrite after the
> controlled reruns land.

**Goal:** a 30M-point atlas for each of three embedding spaces:

1. **MiniLM 30M** — text, WITH the reddit register mixed in (the register-gap
   finding: conversational text ~62% of MiniLM's training, ~0% of the old
   substrate; +20% reddit improved reddit-OOD +12%).
2. **jina-multi 30M** — multilingual text (EN mix + 20 fineweb2 langs),
   prompted convention, ALSO with reddit mixed in. Corpus embedding underway
   (CPU background + idle-GPU windows; `jina30m-multilingual-v1`).
3. **LAION CLIP 30M** — the SISAP 30M, with near-dup handling (dup groups up
   to 3,286 copies distort geometry; dedup held FFR and cleaned satellites).

**Data philosophy:** coverage of corpus over quantity of high-quality data —
a map should have territory for every register/topic/language/visual domain.
Diversity concerns apply to ALL sources (LAION most acutely). Literature
sweep on curation/diversity techniques in flight; strategy discussion next
(owner + resource constraints).

**Recipe inputs settling this week (2M sandbox):**
- Champion stack: dose x8 + fneg + tanh4 + pos10 + rankneg500K (0.4600).
- Efficiency guess: h1024/L2/plain-mlp/bs16K/x4 (results landing tonight).
- Kernel: md000 vs md010 aesthetics call (md010 costs ~0.02 at full stack).
- Architecture: shallower + plain MLP won; width saturates ~h3072 at 2M.
- Capacity-vs-scale: distill grid (3 scales x 5 widths) fits the saturation-
  width exponent + 30M extrapolation; anchor at 6.25M before trusting.
- Batch 16K: +15% edge throughput, free choice for a new family.

**Standing constraints:** protocol applies (new family = own 2M calibration,
ladders include the 2M rung); 4TB drive needed before the 30M substrates
land; dup-aware substrate build as default for image spaces.

## Curation compute split (2026-08-23)

**CPU + current disk (can start now; MiniLM + LAION fully unblocked):**
dup detection/collapse (saved kNN + union-find), label-prop clusters,
MetaCLIP head-capping + CCS-stratified budgets, inverse-density sampling
(kth-NN distances already stored), Vendi + kNN-ball coverage scorecard,
register audits, scorecard-driven mixture selection. jina-multi curation
waits only on its embeddings (GPU windows).

**GPU-heavy:** ANN graphs for chosen 30M substrates (~1-3h each, IVF-PQ/
CAGRA); RegMix-style proxy training for mixture weights (10-20 x 20-90 min,
or ~1/4 that under the efficiency recipe); final 30M training — the earlier
~13h champion estimate is WITHDRAWN (2026-08-25): measured jina h2048
champion at 6.25M = 4.79h, so linear row scaling alone gives **~23h at 30M
at h2048**, before host-residency overhead; an h4096-width run extrapolates
to **~67h**. Width choice is the dominant cost lever (see dose-vs-width
decomposition, 2026-08-25).

## Efficiency-first revision (2026-08-26, second external review — owner approved)

Before any big release, the cheap decision ladder runs: **A1** cross-scale
common-probe audit (one frozen sample/truth through every MiniLM head incl.
the R0268 100M seed43 — decides if 100M is ever SGD-trained or
train-subset+transform); **A2** 6.25M fixed-H ladder (H=320K vs 944K — if
Δ≤0.005, horizon scales sublinearly and every wall estimate shrinks); **A3**
matched-positive-pairs cells (pos 0.15/0.20, fewer steps, constant
positives); **A4** isolated tapered-neck arms (the 75% neck in mlp.py is
untested dogma). Then perf canary at true jina shapes (the old fused-AdamW
bench was invalid — patched after import), grouped-negative-reuse K=4 behind
a flag, and the 30M admission engineering: port the round0034 pinned-slot /
combined-gather pipeline (122.6 up/s at 30M, proven) into the rankneg path
(gate: ≥85% of resident throughput at 2M), blockwise int8 substrate builder
(30M fp32 normalize would exceed RAM; whole-matrix pinning exceeds memlock).
30M itself starts as a capped checkpointed TRIPWIRE (H 0.5–1M), never the
full linear-dose schedule. Jina mixture selection is BLOCKED until
per-language jina probe truths exist (the broad suite has no language
registers). x8-h3072@6.25M runs at the A2-measured horizon, not ~944K-equiv.

## Gates before any 30M run (2026-08-25, after external review)

1. **host-int8 parity** within ±0.005 of fp16 at 2M (the −0.0123 tax must be
   factored: quantization damage vs loader path, and repaired) + a
   rankneg-compatible throughput canary on the host-resident path.
2. **Broad maximin mixture winner**: the 1M social-share × composition sweep
   scored on the full register suite (wikipedia, common-corpus, code,
   languages, each social register), selected by worst-register FFR first,
   confirmed at 2M per space. P3's reddit+CA probe is exploratory evidence
   only — too narrow for the mix decision.
3. **h4096@6.25M: REJECTED (2026-08-27).** The corrected gate is h4096's
   INCREMENTAL gain over h3072, not any-width-beats-h2048: measured ladder
   0.6871/0.6999/0.7047 means h4096 adds +0.0048 for +64% wall — fails.
   The 6.25M width run, when released, is x8-h3072 at the A2-measured
   horizon. (Caveat: all ladder numbers are quick-FFR v1; the 2026-08-27
   metric correction — weight-ranked truth, self-excluded — requires a
   v2 rescore before any width number is quoted as final.)
4. No schedule pressure: jina30m embedding is the long pole (~24d CPU ETA at
   66/300 units), and /data (~107G free) needs the 4TB drive before 30M
   substrates land. GPU time goes to decision experiments, not showpieces.

## Success measurement (defined BEFORE curation)

Primary metric: **fixed register/domain probe suite** — each probe corpus
(reddit, community-archive, wikipedia, common-corpus registers; image probes
for LAION) has its OWN frozen truth graph; candidate maps are scored by
projecting probes and measuring OOD-FFR. Comparable across ANY substrate
(in-corpus FFR is NOT: the truth changes with the data — the trap).
Aggregate: **worst-register FFR (maximin — coverage = raise the floor)** +
mean; collapse/fog unchanged as map-health gates.

Validation loop before any 30M spend: build 2-3 candidate 2M substrates from
the 150M pool (current mix vs dedup+headcap+inverse-density vs random),
train the same recipe, score the probe suite; check the pre-training
scorecard (Vendi/coverage) PREDICTS the probe results. If it does, curation
iterates on the scorecard alone (CPU, minutes) and training validates only
finalists.

**RESULT 2026-08-25: REFUTED — the scorecard ANTI-predicts.** Pre-registered
prediction [curated > random ≈ current-mix]; measured OOD probe (reddit+CA,
frozen truths) came back exactly inverted [current-mix > random > curated],
monotone on both registers. Inverse-density curation scored "most diverse"
but generalized WORST — spreading training mass into sparse input-space
regions pulls capacity toward training-space outliers, not toward where OOD
registers land. Directional caveats: small deltas (~0.017 mean), narrow
2-register probe. Consequence: do NOT steer curation by input-diversity
metrics; mixture selection goes by the broad register-suite worst-register
FFR (the gate-2 sweep) instead.
