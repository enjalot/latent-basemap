# R0104 control-arm co-tenant observation

At approximately `2026-07-29T17:02:00Z` through
`2026-07-29T17:03:20Z`, while R0104 attempt 3 was completing the final
roughly 10,000 updates of `fp16_control`, the planner launched the repository
test suite without setting `CUDA_VISIBLE_DEVICES=""`. One legacy test opened
a second CUDA process (PID `3241126`, approximately 596 MiB VRAM) beside the
R0104 runner (PID `3139789`). The planner detected the second process via
`nvidia-smi` and terminated the test suite. No further planner-side GPU test
will run while a research queue is active.

The immutable control receipt records the timing effect:

- overall steady rate: `106.9898 updates/s`;
- median window: `107.7 updates/s`;
- windows 195–197: `80.4`, `74.5`, and `78.9 updates/s`;
- one warning at window 196, but no abort;
- exact `500,000` successful updates, zero AMP/numerical skips, and all
  execution checks passed.

This was separate-process compute contention. It did not modify repository
bytes, input arrays, graph/sampler state, optimizer state, or the model
process's memory. Its plausible effect is limited to wall time and throughput;
the paired scientific KPI comparison is value-based rather than
throughput-based. Nevertheless, Result/Review 0104 must cite this note and
must not claim that the control arm was uninterrupted or that the profiler's
sampled `co_tenant_pids: []` proves otherwise.

The reviewer should reject or rerun only if another receipt inconsistency,
numerical/accounting defect, or value-level reason makes the brief scheduling
contention scientifically material. The observation alone does not justify
discarding an otherwise exact 500k-update control.
