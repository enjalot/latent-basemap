# Card034 prelaunch review and failure controls

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/card034-code` at `a07bd16`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card034-release.json`; [CPU receipt](2026-09-12_autonomous-24h-followups/card034-prelaunch-hardening-cpu.json); [review and correction](2026-09-12_autonomous-24h-followups/card034-readonly-review.md).

The independent runner review found no blocking production defect, but identified missing tests of persistent failure and wrong-data resume identity. Root temporarily held the queued release, added actual-device canary cases, and restored the release after CPU checks and source freezing. The active Card033 runtime was untouched. Scientific coefficients, doses, controls and promotion gates are unchanged.

The new device tests require a persistent nonfinite forward to stop at 300 attempts without changing the last coherent checkpoint; a restored near-limit counter must enforce the same bound. Wrong substrate and graph identities must fail with the specific identity error. An epoch-triggered checkpoint must precede a later epoch boundary, and its resumed endpoint must match the uninterrupted run. Actual device execution is still pending and mandatory before admission.

Eight CPU checks pass, including the production nonfinite-forward branch with only CUDA autocast mocked. This is narrower than a GPU or complete resume test. The code and manifest are pushed on `card034-grouped-relative`.

The review initially overstated Adam's invariance to a constant loss multiplier and inferred gradient overflow from scalar loss magnitude. Both inferences were withdrawn. A small CPU AdamW example with changing clipping regimes gives an endpoint difference of 0.03280 across 40 steps; it disproves general invariance but predicts neither the size nor direction of a Card034 effect. Actual overflow, skipped exposure and cost will be measured during device preflight and training.
