# Plan — the jina multilingual scale ladder (owner direction 2026-09-08, DRAFT)

**Drafted 2026-09-09, GSV. Status: program card + prereg, not an authorized GPU queue.**

> **Authorization basis.** The owner initiated this in the overseer channel:
> *"I want to explore a jina multi language scale ladder. can we do better data
> coverage like the sscd that helped rare in monet."* That authorizes the
> exploration's **first step** — the two 2M arms — under the standing capped-pilot
> discipline. **The 2M-arm launch will appear prominently in STATUS with the
> design one-liner so the owner can veto/redirect on wake. Anything ≥6M is
> owner-gated.** This card is a design doc; it schedules nothing on its own.

## Goal

A stable global 2D basemap over the **jina30m-multilingual-v1** corpus (768-d
jina-v5-nano, DOCUMENT-prompted), and a controlled test of whether
**coverage-weighted draws** improve **per-language reception — especially for
rare/low-resource languages** — the cross-lingual analog of the sscd
rare-content lift observed in MONET.

## The corpus (verified 2026-09-09)

`jina30m-multilingual-v1` = 50% EN (fineweb-edu / RedPajama / pile chunked-500,
5M each = 15M) + 50% multilingual (20 fineweb2 languages × 750K = 15M) = 30M
chunks. All 23 source chunk pools present on `gsv:/data/chunks/` (3 EN + 20
fineweb2 langs, `fineweb2-<lang>-chunked-500`). Embeddings landing at
`gsv:/data/embeddings/jina30m-multilingual-v1/train/` (fp16, per-block `.done`
markers; GPU embed ~805/s, completion ~2026-09-09). Optionally add the social
jina pools later as additional registers.

## Prereg (the E1 discipline: state the aim before the run)

- **The aim is COVERAGE, not aggregate fidelity.** E1 established that on the
  honest fixed-B instrument, aggregate placement quality is nearly flat with
  scale (~+0.002/doubling). So the ladder is **not** predicted to move an
  aggregate recall number, and we will not sell it on one. The question is
  strictly: **does a language-balanced draw lift rare-language reception cohorts
  without the majority (EN) paying more than 0.01?** — the mixture-pilot pattern,
  applied cross-lingually.
- **Prediction:** proportional-draw rare-language cohorts underperform their
  share; language-balanced draws lift the rare cohorts at a small, bounded EN
  cost. If the balanced arm does NOT lift rare cohorts beyond CI, the coverage
  hypothesis fails cross-lingually and we stop (an honest negative, like A1).

## Evaluator FIRST (day one — the E1 lesson)

Seal a **multilingual eval-common** BEFORE any arm trains. Non-negotiable, and
the gate for every rung:

- **Per-language val cohorts, ≥1000 queries each** (the powered-cohort rule that
  fixed the underpowered-cohort artifact in B1). Per-language cohorts ARE the
  point of this ladder — they must resolve a 0.01 gate individually.
- **Shared reference** + provenance-stratified train/ref/val/test split, drawn
  BEFORE the arms so both arms score on identical held-out queries.
- **Original jina-768 truth** (no PCA in the truth; the arms may compress inputs
  but truth stays full-rank jina-768).
- **Fixed B = 250 and B = 2000**, self-exclusion, per-query paired bootstrap CI
  (the honest cross-arm read; not own-truth FFR, which budget-doubling inflates).
- Adapt `experiments/sandbox/eval_seal_v2.py` + `eval_common.py`; the new axis is
  **language** as the cohort key (replacing pool-provenance). Score f_theta, never Z.

## Design — two arms per rung, single-variable

| rung | arm (a) proportional | arm (b) language-balanced |
| --- | --- | --- |
| 2M (pre-authorized) | natural corpus proportions (50/50 EN/ml, ml ∝ 750K each) | equal-ish per-language floors (the sscd analog: coverage axis = LANGUAGE, cohort-level, properly powered — cleaner than row-rarity) |
| 6M (owner-gated) | same, scaled | same, scaled |

Same nested-draw discipline; the ONLY difference between (a) and (b) is the
per-language sampling weight. 12M is a later owner-gated question.

## Recipe

Champion (md000/dose4/pos0.10/rankneg=25%N/bs16k/fneg1.0/tanh4.0, umap kernel
a=1.9328/b=0.7905) + **grouped+reuse** (GROUPED_NEGATIVES=1 ENDPOINT_REUSE=1 —
its first fresh-run adoption; ~1.4× at-scale receipt confirmed on 12M-DINO) +
**device_int8** (768-d, far under the 15M ceiling) + `expandable_segments:True`
(epoch-boundary OOM fix) + **persist heads + coords + receipts** every arm.

## Sequence + gates

1. **GPU embed** (in flight, ~2.4h remaining as of 2026-09-09 06:00Z).
2. **Evaluator seal** (CPU, can overlap the tail of the embed once each
   language's rows exist).
3. **2M proportional + 2M balanced** (~1.5h each with grouped+reuse). Launch
   appears in STATUS with the one-liner.
4. **Per-language verdict** on the sealed evaluator (per-language reception
   deltas + paired CI + EN-cost check ≤0.01).
5. **Owner decides on 6M** (and whether the ladder carries a 3D-twin arm — the
   12M-DINO twin showed a real +0.017 placement bonus from a 3rd coordinate that
   is orthogonal to the flat aggregate scale ladder; worth a cross-lingual test).

## Open questions for the owner

- Language-balanced floors: hard equal (750K each capped down to the smallest
  pool) vs a softened floor (√-proportional)? Default here: soft floor unless told.
- 3D-twin arm at 2M? (cheap, and the DINO 3D bonus persisted 2M→6M→12M).
