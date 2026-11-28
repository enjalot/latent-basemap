# Architecture brief — November 1, 13:07 EST

M2 completed all three 65,536-update fits, their quarter checkpoints and the full training/reference/query/calibration coordinate exports. Exact source truth and frozen source-only cohorts are complete. Quality profiles now run on saved maps alongside the density study's exact 4M source scan. M2's scoring implementation is slower than forecast; saved intermediate depth profiles permit continuation without retraining. No quality conclusion is claimed before the registered profile and uncertainty roster is complete.

The density study completed both frozen H3/H4 projections for all 4M references. All shared 1M coordinates are bit-identical, so the coming comparison can separate new-reference competition from coordinate movement. This is implementation validity, not yet density utility. Current-reference and fixed-original-target profiles remain distinct.

M1 passed native CPU and CUDA geometry/derivative checks. Its 64-update cost pilot forecasts 14,764 seconds, including 25% headroom, for the three global fits alone, above its 9,000-second card cap. This identifies an implementation cost problem; it says nothing about map quality. A bounded optimization preserving the FP64 geometry is the next distinguishing test. All three roots and four head controls remain required.

P3's owner-supplied algebraic implementation is registered under a new execution identity, preserving all four original 163,840-update fits, truth and gates. A prospective 2.5-hour D2 allocation raises its card cap to 4.75 hours within the original 48-hour envelope; the other depth slots remain available. Both-dataset arithmetic, trajectory, resume and serving checks are underway. The external owner sandbox remains a separate approximate cost, with a 1,500-second forecast hold pending reconciliation. The original eager forecast and all failed attempts remain in the ledger. A mixed-device finite-check bug was repaired; neither dataset was rejected.

M3's concrete scientific registration passed independent review. Its six-fit roster and exposure requirements remain intact; the common cost-selected horizon has not yet been chosen and no quality outcome has been opened.

Changed conclusions: no new application-quality claim since the reviewed M4 report. The strongest current lesson is that internal neighbor preservation and complementary views do not guarantee a better displayed policy. M2, fixed 1M/4M density, and M4 saved-policy regret diagnostics address different explanations for that gap. Promotion remains untested on protected confirmation data.

Settled Phase B at 2026-11-01T18:03:23.690402+00:00: 4.597147/48 GPU-stage hours and 10.199632/240 CPU-core hours, plus active work. Phase A remains separate at 8.497572 GPU-stage / 13.590042 CPU-core hours. /data has 329.4 GiB free and /data2 677.8 GiB free. Per-task storage ceilings and card clocks are unchanged.

Next: complete M2/density scoring and uncertainty, finish P3 qualification and measured full-fit admission, optimize M1's measured bottleneck, and implement the independently reviewed M3 comparison. P2's registered simpler fallback and remaining saved-artifact diagnostics stay open. [Live queue](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/status.json).
