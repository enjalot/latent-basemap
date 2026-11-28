# 2026-09-06 — Longer text-update chain (updates #3-#4): OOD absorption is corpus-dependent

**Machine:** gsv
**Assets:** `gsv:/data/latent-basemap/sandbox/text-chain-longer-20260905/` — `MapState_2/3/4` (persisted, reload-verified), `scoreboard.json`.
**Continues:** the completed 2-update scheduled chain ([2026-09-05](2026-09-05_text-chain-focused.md)) from MapState_2.
**Label:** scheduled chain (updates #3-#4). Single-seed.

## What ran

From MapState_2 (OOD-B head), on the SAME fixed-T0 frame + frozen-MS0 control: OrdinaryC(+T4)→OOD-C(+bluesky, anchored#3→MS3)→OrdinaryD(+T5)→OOD-D(+code, anchored#4→MS4). Same recipe (w=0.02, 140K cap, anchor 0.05/holdout 0.10), ≤8h cap. Completed 2.92h, all 4 updates.

## Headline: gain is corpus-dependent, NOT diminishing-returns

Per-update OOD gain over frozen MS0:
- g2 (ca)      = 0.0906
- g3 (bluesky) = 0.1711   (ratio 3/2 = 1.89 — band-violated HIGH)
- g4 (code)    = 0.0128   (ratio 4/3 = 0.075 — band-violated LOW, < +0.05)

The 2-update chain's apparent "mild diminishing returns" (0.739) was a coincidence of the ca corpus. Across 4 updates the gain ranges 0.013–0.171 (13×) and is dominated by the CORPUS, not chain position. **How much a frozen-frame map absorbs via an anchored update depends on how OOD the new corpus is, not on how many updates preceded it.**

## g4=0.013 settled by the absolutes: code was "already absorbed" (no headroom)

OOD-D cohort FFRs (post-update-4 vs frozen-MS0): **frozen-code 0.528 → updated-code 0.541** (gain 0.013). Frozen-code (0.528) is among the HIGHEST cohorts — above even the received bluesky (0.501) and ca (0.391). So code is NOT resistant to the anchored tier; frozen-MS0 already places it well and there is no headroom. Cause: the base training mix includes **starcoder (10%)** — code is near-in-distribution. The gain tracks headroom (1−frozen_FFR): bluesky frozen 0.308→gain 0.193, ca 0.244→0.147, code 0.528→0.013. Not the un-absorbable case; a stronger-w probe is unnecessary for code.

## Health (all gates held)

MapState_2/3/4 reload-assert PASS; cumulative T0 movement 0.0166 of the fixed p90-radius (frame stable across 4 updates, learned_scale 0.997); anchor holdout/active 1.34 (≤1.5×); prior cohorts retained (T0 0.561, T1 0.559, T2 0.556). The [0.7,1.3] gain-ratio band was violated both ways (g3 high, g4 low) — but the one-sided stopping rule (stop on ratio<0.70 or gain<+0.05) correctly continued through g3 and marked code as the low-gain endpoint.

## Follow-on (noted, not run)

The diminishing-returns question is closed (it's corpus-dependence). Open: a per-corpus headroom model — does gain ≈ f(1 − frozen_FFR)? The 4 points (ca/bluesky/code + the completed chain's reddit) fit a headroom trend; more OOD corpora at a second seed would test it.
