# Independent Compact2 ladder registration review

Initially reviewed 2026-11-07 09:15 EST; A1 rereview completed 09:17 EST. **Final decision: PASS for the four first fits, P1/U1 and P16/U1 on both sources. A1 resolves all three precision requests. The remaining ladder is gated by the registered measured forecast.**

Scope: `registrations/ladder-v1.md` and the declared metadata in `registrations/inputs-v1.json`, with the previously reviewed compact C1/C2 findings as context. No implementation, current outcomes, arrays, numerical fits or outcome calculations were inspected. Declared bindings were read, not independently authenticated.

Initial precision requests, resolved by A1:

1. Define “fraction of the teacher gap closed” explicitly: identify the reference student, numerator and denominator, handling of a zero/nonpositive denominator, and whether paired intervals reevaluate both parts within the same family draw. Distinguish this quantity from the already specified cell/teacher ratio used for selection. Do not silently clip negative closure or overshoot.
2. Freeze the P1/U1 reproduction roster and acceptance rule before its post-run comparison: coordinate levels, query/reference/training coverage or a deterministic witness subset, route exactness, and absolute/relative coordinate tolerance. A mismatch is already correctly assigned to harness investigation; its threshold should not be chosen after observing the mismatch.
3. In `inputs-v1.json`, distinguish the inherited `created_utc` and `registration` fields from this campaign's creation time and current ladder registration. The present `registration` still names the predecessor C1/C2 file, while the newer `prior_compact_registration` has a different hash for that predecessor. Preserve their historical meanings, but label them unambiguously and add the current ladder binding. The frozen model/router/target bindings themselves are explicitly declared.

The first-fit designs are identifiable. Teacher labels, frames, A population, sampling events and learned router stay fixed; only width changes between P1/U1 and P16/U1. The larger resident model has a meaningful capacity question and measured-cost role. Fresh P1/U1 supplies the registered baseline/reproduction control rather than an unchanged filler fit. Both-source execution and full horizons remain required.

For the complete ladder, independent cosine schedules correctly prevent a short checkpoint from substituting for a separately scheduled horizon. Horizon contrasts estimate a longer-training **and stretched-schedule recipe**, not update count isolated from learning-rate timing. Width contrasts also remain conditional on one initialization scheme/seed and the frozen router's train/inference ownership mismatch. A plateau cannot identify a unique capacity, optimization, generalization or routing cause; the registration already limits that conclusion.

The population, 2M support, 2M/4M reference tiers, six budgets, two levels/views, fixed ownership categories, teacher-top15 denominators and exposed-family inference are retained. Adjacent contrasts plus baseline contrasts prevent reporting only the selected winner. The common best-cell rule is prospectively defined across both sources/tiers, with deterministic tie breaking and explicit selection bias. “Best” must mean best by that registered teacher-normalized B15 score; it does not imply the best retention, latency, footprint or all-budget quality. The separate joint B15/retention usefulness condition remains visible even if the selection score favors a cell without that joint gain.

The four completed first cells may supply the cost forecast. Before the remaining cells are admitted, it must include all remaining full fits, projections/scoring/verification, the mandatory both-source matched pair-objective comparison, failures and reserve. The 8 GPU-stage/40 numerical CPU-core hour ceilings govern the 5–7 fitting-hour target. Resource conflicts require an explicit documented reforecast/registration change, never omission because a cell looks unfavorable. This review is not a finding that the entire ladder fits the ceiling.

Deferring the exact neighborhood-pair objective is acceptable under the registered policy: neither continuation may launch until its A-only pair construction, normalization/zero cases, coordinate term, matched MSE control, full schedule and measured forecast receive their own pre-launch review. Adaptive follow-ups likewise need dated predictions and reviewed recipes; neither their selection nor a stopping decision constitutes confirmation.

For interpreting a compact-product scaling tradeoff, retain actual request payload and latency alongside the parameter ladder, using a fixed calibration timing roster comparable to C2. Parameter ratios alone do not establish request cost. This does not require changing or delaying the first-fit recipes.

No new arm, coefficient sweep or seed sweep is requested. The three clarifications concern provenance and prespecified reporting/verification definitions, not the admitted first-fit scientific recipes.

## A1 disposition

Reread the added A1 text and current manifest metadata only. Gap closure now uses the fresh P1/U1 baseline, paired per-draw teacher/student values and explicitly reported undefined denominators, without clipping. P1 replay covers all 6,656 queries, 2M training rows and 4M references at both levels, with exact routes, declared coordinate tolerance, exactness/error reporting and head/event/horizon checks before remaining-cell admission. The fixed calibration serving roster is inherited explicitly. Current and historical creation/registration fields are now separately named and the current ladder has its own declared binding.

All three requests are resolved. The manager reports no fits launched before this final disposition; that execution statement was not independently audited. No further precision amendment is required for the four first fits. Rest-of-ladder cost admission and the separately reviewed pair-objective card remain mandatory.
