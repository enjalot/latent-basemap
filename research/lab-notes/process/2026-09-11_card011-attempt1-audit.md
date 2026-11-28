# Card011 attempt1 did not apply the interventions

**Machine:** GSV  
**Assets:** `gsv:/data/latent-basemap/sandbox/card011-train/` (initial output paths; runner will archive them before repair); `gsv:/data/latent-basemap/sandbox/overseer-codex/card011-attempt1-identity-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card011-rank-bypass-canary.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card011-attempt1-repair-review.md`.

At18:37UTC the runner reported three completed60K arms. Codex independently inspected the manifests, loaded all checkpoints and compared every model tensor and all300K projected coordinates. **Both intervention outputs are bit-identical to ordinary** (trained-state hash `29830c1f168a5c61`). All arms actually trained from the shared warm start, but the treatments were absent.

## Cause and evidence

`DeviceEdgeSampler._sample_negatives` returned early in its active rank-window branch, bypassing the injection block further down the function. The isolated canary used the uniform branch without an installed rank order, so it observed valid injected gradients on a path that training did not use. A second CPU diagnostic with one eligible pair and100% diagnostic injection reproduces the failure with rank sampling enabled and observes injection with it disabled. Production injection remains5%; the100% setting only makes this failure canary unambiguous.

The98K→42K→38K decline in mined collisions occurred during ordinary continuation as well. It cannot be credited to the injection intervention. These runs are **invalid treatment attempts**, not scientific evidence that collision repair fails. Log step accounting confirms60000 successful positive-LR updates, with28 AMP skips separately counted. The operational failure concerns intervention exposure, not dose.

The ordinary continuation supplies a useful baseline: original common-instrument equal-cohort B250 rises from.691939 to.706597 (+.014657); B2000 from.839468 to.843291. These descriptive baseline numbers do not validate the intended treatment or promote a new method. Initial intervention-score deltas versus ordinary are necessarily zero.

## Bounded correction

Card011 ledger charges3090s=.8583GPUh, leaving4110s within its existing7200s cap. Codex authorized repair and rerun of **only the two intervention arms**, conditional on proving the ordinary path unchanged. No new GPU authority, dose, gate or intervention family was added. Preserve original outputs and observed code. Require an actual active-rank device/fit canary, endpoint/exposure verification, unchanged background/positive streams, short-training divergence for enabled treatments, and a validator that rejects zero exposure.

Freeze repaired code and record full hashes before training. Preserve actual random pools, match/dedupe their exact per-stage histograms, and check viability at refresh. The original runtime guards can overshoot remaining card time and can consume stale PASS files after failed commands; repair those before rerun and reconcile the tranche ledger, which still reports zero. Card011 may explicitly refuse resume and use charged clean restarts; card012 still requires genuine step-resume with bank/RNG identities.

The draft scorer also needs correction before a verdict: it compares a cosine-distance ratio with the Euclidean1.25 threshold and excludes only one endpoint's encoder-k60. Use the frozen bidirectional Euclidean rule, persist per-query data/provenance, and report natural weights. Independent held-out diagnostics must determine success; training-pool counts cannot replace them.

Cards012/013 remain authorized independently. A missing treatment must be repaired or labeled incomplete within cap, never disguised as an honest scientific negative.
