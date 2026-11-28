# Card012 training completed; quality scoring pending

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/card012-train/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card012-chain.log`; [completion audit](2026-09-12_card012-training-completion-audit.json).

At 00:31:55 UTC both uniform and error-directed replay arms completed 140,000 successful updates. Each recorded three distinct bank refreshes at 35K/70K/105K, constant learning rate 0.0001, and the same original T0 warm-start hash. Both logged 64 AMP overflow skips, no nonfinite-loss or model-gradient skips, and 140,000 successful optimizer steps; skips did not shorten the dose.

The two accepted training stages occupied 2,565 and 2,556 seconds. Card012's ledger totals 6,181 seconds (1.717 GPU-hours), including preparation and the stopped attempt, below its 9,000-second cap. Cards011–012 total 11,270 seconds of the 21,600-second tranche. Card013 retains its separate 5,400-second cap and the September12 05:04:45 UTC operational deadline.

The completion audit checked manifests and verified that all four live runtime source files still match their admitted hashes. This is a source copy plus admission hash guard, **not an isolated executable checkout**; the automated notification's “execution-pinned” wording is broader than established. The linked audit is not a substitute for full checkpoint, bank, input and coordinate validation.

Runner-owned CPU scoring started at approximately 00:32 UTC using the corrected scorer committed as `25969aa`. The fresh reserved 10K remains untouched. No quality verdict or promotion follows from training completion. Full pre-scoring validation and fixed development gates must pass their respective checks; a valid scientific failure is an honest completed experiment. Card013 follows under existing authority.
