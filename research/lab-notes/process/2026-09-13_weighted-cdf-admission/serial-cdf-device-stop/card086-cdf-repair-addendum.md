# Card086 numerical sampling repair

Root decision, 2026-09-13. This addendum changes the numerical construction of the sampling CDF before either production arm has trained. The original protocol, failed attempt, and diagnostic remain preserved.

The unchanged full-data CUDA sampler produced 25 decreasing CDF intervals, with a minimum interval of −2.220446049250313e-16. Its terminal residual, +1.5543122344752192e-15, passed the original normalization check. No quality interpretation follows from this initialization failure.

Both arms will use the same isolated constructor adapter: serial FP64 accumulation of their existing stored weights, division by that accumulation's own terminal, and a verbatim upload of the frozen array. There is no weight floor, deletion, change of binary targets, or relaxed numerical acceptance. Positive zero-width probability must remain at most 1e-10; intentional zero weights must retain zero probability. Full arrays, algorithm, normalization, and provenance are bound to training and resume identity.

The all-one control must match its original device CDF exactly and reproduce actual sampled positive indices, negative indices, and random-generator state. Its 512-node production-model canary must match the old-construction training endpoint and optimizer state. Both arms must pass genuine midpoint and epoch resume controls. Full 2M preflights must prove numerical behavior and measured admission for both complete 60K arms. A failed proof stops the chain.

Canary admission caching is permitted only with complete content checks before and after the canary, metadata and release-identity checks on each invocation, and restoration of the ordinary admission function on every exit. Production admission remains unchanged. Preflight execution reservations are settled before the chain admits production against cumulative actual occupancy; discarded attempts remain charged. The 3600-second total, 1600-second per-arm caps, dual GPU leases, 32 GiB GPU-process-tree memory limit, 16 GiB separate CPU scorer limit, and owner deadline are unchanged.

The scorer uses the isolated repaired runtime and new model-output directory. Instruments, metric definitions, practical thresholds, confidence intervals, controls, and promotion gates are unchanged. Card089 may reuse the repaired all-one baseline only after completion, canonical deep validation and actual-device compatibility evidence. No public map replacement is authorized by this repair.
