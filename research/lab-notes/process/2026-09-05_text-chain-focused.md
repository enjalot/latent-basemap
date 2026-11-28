# 2026-09-05 — Single-seed focused text-update chain (MiniLM D384): two persisted anchored updates

**Machine:** gsv
**Assets:** `gsv:/data/latent-basemap/sandbox/text-chain-focused-20260904/` — `MapState_0/1/2` (persisted, reload-verified), `scoreboard.json`, `run-receipt.json`, `chain-manifest.json` (provenance-disjoint).
**Plan:** `guides/plan-basemap-chain-and-image-demo.md` (owner 2-day plan, item A).
**Label:** single-seed focused chain (one seed=42; not a multi-seed acceptance claim).

## What ran

Base → OrdinaryA → OOD-A → OrdinaryB → OOD-B, all from the existing S0 MiniLM head, fixed-T0 rigid frame (rotation+translation only, no scale), optimizer state RESET each update (warm-start weights, not optimizer continuation). Completed on its own in **2.20h** (00:02:45Z → 02:14:42Z), ~6h under the 8h hard deadline; watchdog disarmed without a hard-stop.

- Base (4.0M) → MapState_0; OrdinaryA (4.8M) transformed by MS0.
- OOD-A: +reddit (T3), MapState_1, reload PASS, parent = MS0.
- OrdinaryB (6.4M) transformed by MS1.
- OOD-B: +common-catalog (oodca_T3), MapState_2, reload PASS, parent = MS1 (update-from-update).

All three MapStates pass fresh-process reload-assert (reload reproduces coords ≤1e-4, learned_scale ~0.998, no collapse). Fixed T0 p90-radius denominator = 22.3924 (registered once, reused every stage).

## Gates — all PASS

| gate | value | verdict |
| --- | --- | --- |
| OOD-B CA reception gain over frozen | oodca_T3 FFR 0.3353 vs frozen 0.2447 = **+0.0906** ≥ +0.08 bar | PASS |
| 2nd/1st OOD gain ratio | 0.0906 / 0.1226 = **0.739** ∈ [0.7, 1.3] | PASS (low edge) |
| cumulative T0 movement (fixed frame) | **0.00995** of fixed p90-radius (0.99%), learned_scale 0.998 | PASS |
| anchor generalization (OOD-B) | holdout/active disp 0.231/0.158 = **1.46×** ≤ 1.5× | PASS (edge) |
| MapState reload-assert (×3) | coords ≤1e-4, no collapse | PASS |

Frozen control (MS0 over the whole timeline) trails the live chain on overall FFR (0.4782 vs 0.5163) and every cohort — widest on the OOD cohorts (reddit-T3 0.4653 vs 0.3161; oodca_T3 0.3353 vs 0.2447) — while retention holds (live T0 0.5566, T1 0.5496). The update chain earns reception on new corpus without losing prior structure.

## Two edge-notes (honest signal, prominent per overseer)

Both passing gates sit **near their thresholds**, and both point the same way:

1. **2nd/1st gain ratio = 0.739** (just above the 0.70 floor). The second OOD update buys ~74% of the first update's reception gain.
2. **Anchor holdout/active ratio = 1.46×** (just under the 1.5× cap). Held-out (unpinned) anchors drift a bit more than in-loss ones at update #2 than the anchoring ideal.

Working hypothesis: **mild diminishing returns accumulate as the chain lengthens.** The next question is a LONGER chain (update #3, #4, …) to see whether the ratio keeps sliding toward the floor or stabilizes. That is a follow-on card, not part of this run.

## Config

seed 42, λ 0.02, batch 16384, anchor_frac 0.05, anchor_holdout_frac 0.10, max_train_steps 140000, fp16 substrate, fixed T0 frame. Anchor = pin previously-visible rows to the prior LIVE layout; holdout split persisted (`oodb/anchor_holdout_ids.npy`) and the OOD-B active/holdout displacement backfilled into the scoreboard post-hoc.

## Next

- Follow-on card: extend the chain (updates #3+) to test the diminishing-returns hypothesis; still single-seed until a multi-seed noise floor lands.
- CPU-only remaining deliverable: viewer timeline export of the MS0→MS1→MS2 sequence (does not hold the GPU).
