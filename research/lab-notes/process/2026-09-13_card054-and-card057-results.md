# Global-distance and confined-collapse pilots

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card054-scoring/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card057-scoring/`, and [archived receipts](2026-09-13_card054-and-card057-results/).

Neither experiment promotes a model or repair. Card054 completed 30K successful updates per arm and passed 1,454 independent scoring checks. Card057 completed projection and benchmarking, followed by 227 independent checks. Audits establish the specified measurements and execution checks; they do not constitute fresh-query or training-seed replication.

## Card054: landmark correlation helps local quality, global benefit unresolved

The weak landmark-distance penalty (.02) was compared with ordinary continuation from the same full-scale 3D parent. Correlation of high-D and map distances on 900 disjoint development pairs was .1540 for the parent, .1198 for ordinary continuation and .1415 for the treatment. Its +.02167 gain over ordinary had paired 95% CI [−.00154, .04657], failing both the .03 practical margin and positive-interval criterion. It also remained below the original parent.

All local retention guards passed. Relative to ordinary, equal-nine B250 improved .00177 [CI .00030, .00332], B2000 .00300 [.00165, .00444], and continuity .00444 [.00285, .00586]. These positives warrant one bounded follow-up, not a claim that global structure improved. Card060 prospectively tests weights .1 and .5, reuses these controls and additionally requires a global gain over the parent. The 250K reference and 10,660 development queries remain exposed.

GPU occupancy charged to Card054 was 1,225.38 seconds under its 2,400-second cap. CPU scoring and audit took 116.75 and 21.99 seconds separately.

## Card057: separating a pile is easier than proving the repair useful

The inference-only repair uses information before the final activation, changes only all-final-inactive outputs, and limits displacement. We selected 512 nontraining collapsed queries for each of two 3D heads, excluding enumerated earlier panels and reviewed census samples. These are targeted development panels, not representative corpus samples. The shared reference has 250K rows. Exact fractional encoder truth and expected map-tie recovery prevent arbitrary tie ordering from supplying the baseline.

| Head | Original B15 | Repair B15 | Norm-preserving direction shuffle | Repair minus shuffle, 98.75% CI |
|---|---:|---:|---:|---:|
| Ordinary 2M | .10490 | .24544 | .23932 | +.00612 [.00312, .00924] |
| Half-strength 4M | .15857 | .26589 | .26497 | +.00091 [−.00065, .00247] |

Both repair and shuffled control separate each 512-query pile into 512 distinct FP32 coordinates. Both retain the same targeted B250 and B2000. The repair's gain over the original pile is substantial, but its gain over the control is below the required .01 for both heads. The 4M directional advantage also has an interval crossing zero. This control preserves each point's learned offset magnitude; it is not arbitrary random jitter. Its success does not yet identify whether magnitude, empirical direction structure or generic tie-breaking supplies the gain.

Active outputs remain bit-identical. Actual FP32 displacement bounds and general-panel retention screens pass. The 8,192-row mixed inference benchmark is about 23.6% slower, exceeding the 10% limit. Neither repair passes. These results concern exact activation collapse; they do not show that visible bands have been removed.

GPU controller-accounted occupancy was 5.39 seconds under a 900-second cap; this was projection, not training. CPU scoring and audit took 41.02 and 3.42 seconds. Necessary preparation pauses are recorded separately, not charged as productive GPU work. Card059 is a CPU-only decomposition of magnitude and direction on the exposed outputs; it has no promotion gate.

## Operational reconciliation

The delivered Card024 message dated September 12 at 09:35 was an old preparation report. Card024 has already completed and failed its continuity guard; no duplicate run was started. The owner's extended research deadline remains September 13 at 23:50:55 UTC. Card060 launched its guarded chain at 02:17:23 UTC; measured cost admission must precede either new training run.
