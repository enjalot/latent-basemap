# Card040: restore the declared activation before retrying the readout pilot

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card040-loader-repair.md`, `gsv:/data/latent-basemap/sandbox/card040-retry-code/`, archive `logs/process/2026-09-12_autonomous-24h-followups/card040-loader-retry/`.

The bank builder stopped before any outputs or training: the older frozen loader ignored the continuation checkpoint's saved final_activation and constructed ReLU instead of the declared LeakyReLU(.01). The existing activation assertion caught the mismatch. First-attempt occupancy2.82594s stays charged.

A new detached worktree at9b0353a explicitly restores the saved activation, asserts its metadata and proves all weights unchanged. On256 identical CPU inputs it matches the original Card019 activation-aware runtime bitwise, maximum difference0. The broader CPU canary passes183 checks and now loads both checkpoints. Original source, failed execution, release and log remain preserved; the original worktree used by separate band diagnostics stays untouched.

Retry follows049 and precedes051, within the original1800s card/600s arm caps and owner deadline. Actual GPU bank, resume and throughput admission remain mandatory. Scorers now import the corrected isolated worktree; their gates are unchanged. This is an execution repair, with no scientific outcome yet.
