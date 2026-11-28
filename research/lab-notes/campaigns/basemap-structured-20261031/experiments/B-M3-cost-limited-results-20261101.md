# M3: complete comparison remains computationally unresolved

**Disposition recorded 2026-11-01 23:07 EST. No architecture-quality conclusion.**

The tested batching repair reduced the sum of the six measured per-update rates from 1.058976 to 0.665699 seconds, a 1.59× speedup. All six O6/A2/M256 pilot arms on OpenAlex and MONET retained exact observed 80-update model/optimizer/scaler/event/exposure parity. The [independent cost review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m3-original-batched-cost-review-v1.json) passed that bounded evidence; it did not certify a full horizon or score geometry.

At the original minimum common exposure of 59,626 successful updates per arm, the improved implementation forecasts **49,616.19 GPU-seconds (13.7823 hours)** of variable work with the original 1.25 headroom. Setup, later rank refreshes, restart/checkpoint work, all required consumers and prior spending are additional. The entire initial card allows 7,200 GPU-seconds. Even a six-hour selected branch cannot cover this variable estimate. No production horizon was selected and no full architecture comparison is admitted.

**What did we test and change?** The original six-arm source/native/cost path and one fixed batching/finite-check synchronization change. Operator chunks grew from 256 to 2,048 rows; the field equations, six-step reverse, events, optimizer, precision and required horizons stayed fixed. The preserved source review, 66 state-field comparisons and attempted-event metadata support exact parity only on the observed pilot trajectories.

**What did we learn?** Batching removes some implementation overhead, but the measured complete six-arm minimum still exceeds the current local allowance. This is a computational finding. It is not evidence that private-feature updates, attention or residual MLP geometry are scientifically poor. A2’s initial scaler-overflow attempts remain counted.

**How certain are we?** The rate uses the worse of two 32-update windows after 16 warmup updates for each of six sequential fits. It is an extrapolation, not a constant-rate guarantee. Long-run rank refresh, exact full-horizon continuation, late checkpoints and complete scoring/serving remain unqualified and would add cost. No development, confirmation or protected outcomes were used to shorten the roster.

**What remains unanswered?** All original six full fits, exposure-qualified quality profiles, tails, geometry, application utility and scientific uncertainty. Numerical validity passed the tested native and trajectory checks; mechanism evidence and application utility are untested; promotion is unassessed.

**What observation could reopen execution?** A changed computational hypothesis must demonstrate a materially lower complete cost with the full three-arm/two-source roster intact. Fitting variable work alone into the initial two-hour card would require more than 6.89× further speedup; a six-hour allocation would require more than 2.30×, before fixed work. Alternatively, a separately reviewed complete comparison would need more than 13.78 variable GPU-hours plus measured fixed/consumer costs. No such extension is admitted here, and unused campaign hours do not override the card ceiling.

Directly tagged existing M3 records total 190.314351 GPU-seconds and 194.313871 CPU-seconds across 11 rows. These include existing reviews and failed attempts and are not new charges. Shared campaign overhead remains in its existing ledger rather than being invented as zero or charged twice. [Original clock](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m3-owner-clock-v1.json) · [question history](../questions/B-M3.md).
