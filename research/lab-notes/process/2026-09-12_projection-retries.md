# Numerical batch repair and projection preflight serialization stop

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card029-confirmation/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card032-density/`; [029 repair](2026-09-12_autonomous-24h-followups/card029-small-batch-repair.md), [032 repair](2026-09-12_autonomous-24h-followups/card032-serialization-repair.md).

Card029's original 4,096-row GPU forward exceeded the unchanged 2e-4 absolute CPU/GPU tolerance. Same-input and FP64 checks isolate batch-dependent GPU reduction differences; preprocessing is not the cause. Using 256-row forwards reduces the observed T0 CPU/GPU maximum to1.46e-4. The retry applies that batch consistently to canary, production coordinates and benchmark; it must still pass the original tolerance before fresh outcomes. Throughput will reflect the smaller actual batch. Failed run3.367s and reference-only diagnosis3.899s remain charged under the original1,200-second cap.

Card032 passed device, PCA, historical-row, resumability and encoder checks. It then failed to serialize the measured preflight decision because that value was a NumPy boolean. Explicit conversion to a Python boolean fixes the receipt path. No full-corpus streaming or quality score occurred; the3.769-second failed attempt is preserved and charged. The retry repeats preflight under the same3,600-second cap.

Card033 had already entered its separately admitted graph stage, so it continues untouched. Durable retry order is033 →029 retry →032 retry; CPU scoring/audits are separate. Retry services are included in deadline monitoring. Neither incident is a scientific failure, and no quality gate was relaxed.
