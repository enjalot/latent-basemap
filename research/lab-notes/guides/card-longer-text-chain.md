# Card: Longer text-update chain (updates #3, #4, …) — diminishing-returns test

**Status:** APPROVED with conditions (overseer 2026-09-05), now aligned — the discipline conditions are all reflected below: fixed-T0 frame, frozen-MS0 control over the full timeline, MapState persistence + fresh-process reload asserts, per-update prereg ([0.7,1.3] gain-ratio band, holdout ≤1.5×, retention −0.02), hard ≤8h wall-clock cap, "scheduled chain" labeling, #3=bluesky / #4=code named with provenance. Position: standing-queue item #2 (after the sscd-weighted 4M); launch when it reaches the front.

## Why

The completed single-seed focused text chain (Base→OrdA→OOD-A→OrdB→OOD-B, MiniLM D384, 2026-09-05; [process log](../logs/process/2026-09-05_text-chain-focused.md)) passed every gate but surfaced **two edge-signals that both point the same way**:

- 2nd/1st OOD gain ratio = **0.739** (just above the 0.70 floor): the second anchored update bought ~74% of the first's reception gain.
- Anchor holdout/active displacement = **1.46×** (just under the 1.5× cap): held-out anchors drifted a bit more than in-loss ones at update #2 than at #1.

Working hypothesis: **mild diminishing returns accumulate as the chain lengthens.** Two updates can't distinguish "levelling off within band" from "sliding toward the floor." A longer chain answers it — and it's the natural next question for the evolution/atlas story (how many drift-triggered anchored updates can one frozen-frame map absorb before it stops receiving new corpus well?).

## Proposal

From the existing **MapState_2** (the chain's current head), run **N=3 more anchored OOD updates** (#3, #4, #5), identical recipe to the completed chain:
- warm-start from the prior MapState, optimizer state RESET, anchor previously-visible rows to the prior LIVE layout (anchor_frac 0.05, holdout 0.10), fixed T0 rigid frame + fixed T0 p90-radius denominator (unchanged), λ 0.02, bs 16384, fp16.
- Each update introduces one NEW OOD tranche, provenance-disjoint (confirmed via the manifest resolver):
  **#3 = bluesky** — `substrates/evolbench-ood-bluesky` VERIFIED (4,000,000 × 384 MiniLM, same OOD-substrate format as the chain's reddit/ca tranches); slice a ~800K-1M tranche to match the chain's OOD-tranche size.
  **#4 = code** — `substrates/probe-code` VERIFIED (250,000 × 384 MiniLM); NOTE it's a smaller tranche (250K vs the chain's ~800K) — a smaller OOD cohort, fine but recorded (no evolbench-ood-code exists).
  Optional **#5** only if the chain has not hit the stopping rule by #4 (name its corpus + provenance in the receipt at that point).

Per update, record on the SAME fixed T0 frame: per-cohort FFR, cumulative T0 movement (normed), anchor active/holdout split, and the OOD cohort's reception gain over the frozen MS0 control.

## Gates (per update, frozen before scoring)

- Gain ratio (this update's OOD gain / previous update's OOD gain) ∈ **[0.7, 1.3]**.
- Anchor holdout/active displacement ≤ **1.5×**.
- **Retention: each prior cohort's FFR no worse than −0.02 vs the previous stage** (the chain must not degrade what it already placed).
- Cumulative T0 movement ≤ a registered bound (e.g. **0.03** of the fixed T0 p90-radius; currently 0.00995 after 2 updates).
- MapState reload-assert (coords ≤1e-4, no collapse) — as every step so far.

**Stopping rule:** stop the chain at the first update whose gain ratio drops **below 0.70** OR whose absolute OOD gain over frozen falls **below +0.05** — that update marks the honest capacity boundary. Report the **gain-ratio-vs-update-index curve** as the headline artifact.

## Cost

~45 min GPU per update (knn + fuzzy + anchored fine-tune) + ~10 min CPU scoring ⇒ **~3 h** for 3 updates. Fits a single GPU slot. No new data download (tranches already local). **Hard wall-clock cap: ≤8 h** — an armed watchdog hard-stops the chain at start+8h (same discipline as the completed 2-update chain's watchdog), preserving all MapStates. **Labeling: "scheduled chain"** (owner-approved standing queue item), single-seed until the noise-floor brackets it.

## Caveats / dependencies

- **Single-seed** until the [item-C noise-floor pairs](research-guide.md) land — the gain-ratio curve is provisional until we know the seed-to-seed noise on a single update's gain. Ideally run one update at a second seed to bracket the curve.
- Extends the scoped chain experiment ⇒ owner go required before launch (this card).
- Artifacts land at `gsv:/data/latent-basemap/sandbox/text-chain-longer-<date>/`, separate receipts; the completed 2-update chain's receipts are never overwritten.
