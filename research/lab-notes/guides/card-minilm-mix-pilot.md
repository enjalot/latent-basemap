# Card: MiniLM 2M mix pilot — mixture-pathology gate for a prospective large MiniLM run

**Status:** owner-QUEUED (overseer 2026-09-06) — card + run AFTER the DINO 6M ladder. This is the GATE for any prospective very-large MiniLM run (catch base displacement / social sinks before scale). NOT a 30M commitment; queued so it's ready when the owner decides.

## Draw (2M, nested-clean, MapState-persisted from birth)
Champion recipe on a 2M draw mixing:
- **base** (fineweb-edu / redpajama / pile) in the 150M-layout proportions — the bulk.
- **socials at ~5-10% each**, all confirmed LOCAL on `/data/embeddings/` (all-MiniLM-L6-v2, 120-tok):
  - reddit-tldr17-chunked-120, communityarchive-tweets, bluesky-5m-chunked-120, **twitter100m-chunked-120** (datacat check 2026-09-06: PRESENT → included).
Record composition + per-register row counts.

## Baseline
A **pure-base 2M** map on the CURRENT champion recipe — train it too (none exists on the current recipe; everything base is old-recipe). The pilot's per-cohort numbers are read as deltas vs this baseline.

## Scoring (per register)
- v2 FFR (own truth).
- per-cohort reception (base / each social register) — does mixing displace base structure or sink the socials?
- vs the pure-base baseline: base-displacement (base reception drop) + social-sink (social cohorts collapsing to a few cells: top-1%-cell mass + entropy, per the image-evolution sink lesson).

## Purpose / gate
Catch mixture pathologies (base displacement, social sinks) at 2M before committing GPU to a large MiniLM run. Publishable either way.

## Interruptibility (owner safe-preemption requirement)
Runs with `CHECKPOINT_EVERY_EPOCHS=1` → per-epoch checkpoints to `<arm>/ckpt`, auto-resume from newest (bitwise-invisible, core.py #11). **Max loss on interrupt = the current epoch.** flock+systemd-unit structure makes the queue re-orderable; a "train something else instead" preemption costs ≤1 epoch + is resumable.

## Cost / sequencing
~2M champion trains (baseline + mix) + per-register scoring. After the 6M DINO ladder. MapState-persisted. Build the draw+entries+score tooling when it reaches the slot (or in a quiet stretch during the ladder).
