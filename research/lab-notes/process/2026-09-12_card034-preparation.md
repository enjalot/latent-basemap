# Prepare a relative-neighbor objective pilot while larger jobs run

**Machine:** GSV. **Assets:** [protocol](2026-09-12_autonomous-24h-followups/card034-grouped-relative-objective.md); `gsv:/data/latent-basemap/sandbox/overseer-codex/card034-runner-assignment.json`.

Root issues CPU preparation for three matched 300K/60K heads using grouped UMAP, learned NCE and InfoNCE. Every positive head sees one positive and nine uniform nonself noise tails, including short epoch batches. All arms share head reuse and sampler identities. InfoNCE alone is the prospective candidate, with recall gains required against both new controls plus source/sparse/continuity/practical-baseline retention. One initial gradient-scale coefficient is calibrated without evaluation outcomes.

This addresses a distinct question after Card024's recall/continuity tradeoff: whether relative competition among neighbors improves the map, rather than another sweep of absolute normalization. A standalone isolated trainer is preferred, leaving active runtimes untouched. Full resume identity, real-device canaries and measured whole-pilot cost remain mandatory. The proposed two-hour GPU cap is conditional; root has not released training or displaced the existing queue. Runner assignment is scheduled for13:40UTC when its current provider window recovers, while root continues scoring and resource oversight.

## 15:18 UTC — root release after production audit

Root completed the isolated production repairs and released conditional admission behind the existing larger-map/projection queue. Runtime commit a22b159 is pushed;28 objective/sampler checks,30 validator checks and1,936 independent metric-fixture checks pass. The actual stored initialization is unchanged: raw-parameter and named/sorted state hashes were explicitly distinguished. Resume validates actual scaler, optimizer, PERM and RNG state. Measured preflight uses the same shared engine as training and must fit all three unchanged60K fits inside7200seconds. No034GPU training has run yet.

The earlier readiness claim and root corrections are preserved in the [receipt archive](2026-09-12_autonomous-24h-followups/card034-runner-readiness.md). Runner's later session limit transferred runtime/scoring ownership to root; it did not alter the active033 job or any scientific gate.
