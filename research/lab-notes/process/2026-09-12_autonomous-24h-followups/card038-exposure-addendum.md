# Card038 exposure and sampler clarification

Recorded 2026-09-12T14:53:59.575799+00:00, before any Card038 GPU canary, benchmark or training. The scientific sampler and doses are unchanged.

The existing ranked-negative sampler refreshes its ordering from the current model at each epoch. Different-width models therefore cannot be promised identical negative point IDs, even when their generator seeds and positive PERM draws match. The matching claim is narrowed to attempted positive-edge probes and independent random-stream behavior. Negative-pair digests are reported, not forced equal. AMP skips also distinguish attempted from successful exposure.

The proven core lacks total positive/noise exposure counters. Root adds a default-off, read-only observer in the isolated038 core: count actual batch targets before each attempt, count successful pairs after a positive-LR optimizer update, and save positive/negative pair digests at fixed attempted steps1/30K/60K/120K/180K. It draws no randomness and alters no loss or data. Counts live in the existing checkpointed train_stats. Its device canary must show observer-on versus observer-off bitwise-identical model, optimizer and sampler state, and identical continuation after resume. The measured preflight includes observer overhead. No claim is made that dose times nominal batch equals actual exposure.
