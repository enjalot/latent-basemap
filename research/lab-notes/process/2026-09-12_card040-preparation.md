# Frozen-feature readout pilot: Card040

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/card040-code/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card040-release.json`, `gsv:/data/latent-basemap/sandbox/card040-data/`.

## 16:29 UTC — conditional admission

Card039 recovered some ordering inside collapsed regions using a fixed negative activation, but remained below the two-model repair. Card040 tests whether a learned correction can recover the missing information with one frozen backbone. Two small readouts use features before or after the final ReLU. Their initialization, training rows, sampling and target corrections match; only the feature representation differs. The preactivation readout is the sole prospective candidate.

Each readout has131,266 parameters and receives20,000 FP32 updates on the existing300K training draw. The target is the existing two-model correction relative to Card039's fixed readout. Half each batch comes from rows whose final ReLU is wholly inactive. Neither evaluation rows nor fresh reserved4M queries enter training. This is an engineering test on an already exposed evaluation panel, not a fresh generalization claim.

Promotion requires better failure-panel B15 than both the fixed correction and the matched postactivation readout, fidelity to the two-model repair, and guards on general/source recall, continuity and native movement. Warm GPU inference must be at least1.5× faster than the two-model repair and cost no more than1.25× the original teacher. Correction magnitude is empirically evaluated; it is not analytically bounded.

CPU input checks8/8 and frozen-body/algebra/independent-CI/gate controls182/182 pass. Actual GPU feature fidelity, normalization, resume, gradient and measured-cost checks are still required before training. Both fits and preparation must fit a30-minute cap, with10minutes per fit. A failed time admission stops the experiment without reducing the prescribed dose.

Runtime commit4339ea4 is pushed to `https://github.com/enjalot/latent-basemap/tree/card040-hidden-readout`. Root owns runtime, scoring and audit. The conditional timer waits after Card038; no Card040 GPU work has run. See [frozen protocol](2026-09-12_autonomous-24h-followups/card040-preactivation-readout.md), [readiness](2026-09-12_autonomous-24h-followups/card040-root-readiness.md), and [adapter literature note](../../research/markdowns/0257-frozen-feature-correction-adapters.md).
