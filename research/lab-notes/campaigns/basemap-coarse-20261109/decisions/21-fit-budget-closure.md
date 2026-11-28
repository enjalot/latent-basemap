# Fitting completion and remaining-budget forecast

Recorded November 09, 2026, 4:12 AM EST, after all W3 fitting, scoring and post-run verification.

The campaign has reached 6.431774 useful fitting hours, inside the requested 5–7-hour range. Total GPU-stage usage is 7.146493 hours, leaving 0.853507 hours under the hard ceiling and 0.353507 under the planning ceiling.

At each completed W3 fit's final 8,192-update rate and measured fixed overhead, another common 458,752-update two-source comparison would need 0.818636 expected fitting hours. Applying the existing 20% margin, 120-second per-fit guards and 60/30-second projection/request bounds gives 1.099444 GPU-stage hours. That guarded pair no longer fits the remaining hard allowance. The bound uses actual completed measurements, not the original probe estimate. The exact costs and bindings are in [the forecast](../reviews/final-fit-budget-forecast-v1.json).

Close fitting and complete the already planned CPU-only inventory, figures and request profiles. The requested fitting range has been met. This resource decision does not establish a general plateau or assert that untested recipes cannot improve the map. Shorter or differently sized future recipes would require new scientific controls and their own registration; none is admitted here. The campaign's conclusions remain limited to the compared architectures, losses, routing choices, anchors and scales, with exposed selection and one fitted instance.

CPU work retains its separate reserve and the 40 CPU-core-hour ceiling. Every failure remains in the ledger; protected populations stay closed. Independent W3 claims review and closure registration review precede the final CPU admission. Local commits only; no push.
