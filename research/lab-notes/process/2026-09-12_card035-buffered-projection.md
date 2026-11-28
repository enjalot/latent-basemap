# Card035 — bitwise-preserving buffered output transfers

**Machine:** GSV. **Assets:** [frozen code, addendum and probes](2026-09-12_autonomous-24h-followups/card035-buffered-readiness/), `gsv:/data/latent-basemap/sandbox/overseer-codex/card035-full/`. Reviewed2026-09-12 22:55 UTC.

A separate helper batches CPU output transfers after each head while preserving strictFP32 arithmetic and each256-row model forward. All22 CPU boundary/inactive controls pass. The actualGPU test on32768 predetermined reference rows and allfour heads yields bitwise-identical coordinates and positive-activation counts over three alternating repeats. Median projection-only time improves .263663→.229817s,1.147×. This passes the prospective10% elapsed-time reduction rule, so retry2 uses buffered copies.

The full path includes raw input reads, normalization, checkpointing, writes and hashing; no1.147× end-to-end claim is made. The original numerical/correctness/resource/cost gates remain unchanged. The amended helper was frozen before any retry output, and preparation stays within the original2400s total cap. Full-corpus projections are running; no quality verdict yet. The original helper and other active/frozen runtimes were not edited.

A900-query interactive neighborhood viewer is also prepared, with49 synthetic-interface checks passing. It will only publish independently audited fullcloud arrays, with a separate export audit and live browser test. No synthetic examples were published.
