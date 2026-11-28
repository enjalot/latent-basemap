# 120M deliberate-scale session — 2026-07-27

This is the durable planner/reviewer handoff for the 18-hour session begun at
2026-07-27T03:04Z. Terminal round results and reviews remain authoritative;
this note records the cross-round reasoning, prepared-but-unissued work, and
live evidence that is otherwise easy to lose between agents.

## Program position

The representative-only balanced MiniLM ladder has reviewed evidence through
90M. Review 0076 releases
`capability:minilm-balanced-30m-45m-60m-90m-scale-geometry-v1`: the 90M map
is non-inferior to the 30M and 60M controls on the same retained 30M universe
and passes all registered full-90M non-density checks.

The 120M rung is intentionally decomposed:

1. reviewed approximate-search qualification (R0081);
2. complete representative-only graph construction (R0078);
3. independent selected-policy holdout (R0082);
4. one coverage-aligned seed-42 train (R0079);
5. matched 90M/full 120M/OOD evaluation and local map publication (R0080).

Do not jump to 150M before the reviewed R0080 decision. If 120M passes, retain
the same graph and sampler law at 150M. If it fails, diagnose or bisect the
90M→120M interval without changing multiple causes at once.

## Reviewed search policy and independent confirmation

Review 0081 is partial for reporting/process reasons but releases the exact
`minilm-balanced-120m-gpu-ivfpq-search-qualified-v2` capability:

- selected policy: `nprobe=128`, exact-rerank shortlist width `256`;
- mean exact-reranked unambiguous recall@15: `0.9035807291666668`;
- p10 unambiguous recall@15: `0.7333333333333333`;
- qualification SHA-256:
  `ec062f5ce0fc30c3ee10e1a8f2839a7e26b1a38529fa3ae526da2d1f3796d787`;
- qualification identity:
  `fe6a36446742298e182929ed848cf9e3c18b7e22629a055f0e05890e2e3b79b2`;
- filtered-index SHA-256:
  `3ca5548a552bab6b13a01009eed3d3f9a35151ee42370b98f3a0b849633561a8`.

Because the mean margin over the `0.90` floor is only `0.00358` and the same
sample selected the policy, R0082 is issued as an independent selected-policy
confirmation. It uses seed 82, 8,192 retained queries, exact truth/rerank, and
the fixed `(128, 256)` policy. It cannot tune or sweep. Release:
`basemap-100m/round-0082` at
`5e5d6c23866a9cabf5401b72c4ea59f6a2bdc8a7`.

The sequenced Review 0077 addendum truthfully releases only the failed R0077
receipt/index as direct evidence to R0081; it does not turn the failed v1
policy into a capability. This cleared the stale Roundwatch missing-review
display without rewriting the negative scientific result.

## R0078 live graph evidence

R0078 runs release `883a4e1e2b8e4e986e11e9428b1d2bf550fcc64e`
from the canonical detached run checkout. It builds 1,200 resumable 100k-row
shards over 118,067,492 retained representatives and 1,932,508 excluded rows,
for an expected 1,771,012,380 directed k15 edges. No training occurs.

At this note's initial publication, R0078 was beyond shard 800, GPU utilization
was normally 100%, VRAM was about 8.9 GiB, process RSS was stable near 54 GiB,
and no failed marker, kernel error, memory pressure, or receipt gap existed.

Independent live audits established:

- FineWeb (shards 0–399): 38,999,905 retained, 1,000,095 excluded,
  584,998,575 edges — exact registered accounting.
- RedPajama (shards 400–799): 39,682,390 retained, 317,610 excluded,
  595,235,850 edges — exact registered accounting.
- Representative byte audits at early shards and both corpus-transition
  shards found exact shape/dtype, excluded-source `-1` rows, in-range retained
  destinations, no self edges, and 15 distinct destinations per retained
  source.

At the 18-hour closeout checkpoint (2026-07-27T20:55Z), receipts 0–1002
were present and contiguous: 98,761,565 retained rows, 1,538,435 excluded
rows, and 1,481,423,475 valid edges. The 203 completed Pile shards averaged
27.35 seconds/shard and 259.56 µs/search query. GPU utilization remained
100%, process RSS remained near 54 GiB with about 95 GiB machine memory
available, and no failed marker, CUDA/Xid error, OOM, or kernel kill existed.
The corpus-calibrated completion forecast remained approximately 22:25Z.

### Performance lesson

The original eight-hour estimate extrapolated too much from early FineWeb.
Measured search cost was approximately:

- FineWeb: `227.43 µs/query`;
- complete RedPajama: `244.18 µs/query`;
- first Pile shards: approximately `259 µs/query`.

R0073 independently showed the same corpus ordering and warned that Pile would
be slowest. Once corpus-weighted, the R0078 finish forecast tightened to about
22:20–22:33Z, or roughly 8.5–8.75 node-hours including setup/assembly. The
runner checks its eight-hour queue cap only between nodes, so it will not kill
this one resumable node mid-build; the result must report the estimate miss
honestly.

For a future 150M graph, use one independently resumable node per corpus (or
smaller) plus a deterministic CPU assembly node. Estimate each node from its
analogous completed corpus. Do not extrapolate a full graph from early
FineWeb, and do not change search policy merely to recover an estimate.

## Prepared downstream releases

R0079's CPU-side implementation is pushed but not issued:

- branch: `basemap-100m/round-0079`;
- release: `e8a560eb6d369af7427fe29c30c634da60467ded`;
- one 1,982,221-update seed-42 train;
- canonical host-int8 sampler, batch 8,192, positive ratio 0.05, bf16;
- exact reviewed R0078 graph and passing reviewed R0082 confirmation required;
- measured R0075 calibration projects about 4.5 hours at ~122 updates/s,
  with a seven-hour cap and an 80 updates/s floor.

The audit corrected inherited performance-window geometry. Two hundred windows
would have made the claimed 63-second sub-floor abort take about 4.1 minutes
at this longer horizon. R0079 now uses 793 windows of at most 2,500 updates,
so two windows at the 80 updates/s floor close within 62.5 seconds. It also
discovers the one issued dated round file rather than hardcoding July 27.

R0080's CPU-side implementation is pushed but not issued:

- branch: `basemap-100m/round-0080`;
- release: `8aa52844d0941125c84fbf3fe48a19723f33408c`;
- exact matched 90M comparison against R0075;
- full-120M representative checks;
- Dadabase/jokes, TREC-COVID, code, science, and Latin OOD projections;
- fixed renders and immutable local registry snapshot/publication;
- raw (not six-decimal-rounded) non-inferiority decisions;
- date-independent issued-round discovery.

The combined 30M→120M training/evaluation/OOD/registry regression selection
passed 65/65 CPU tests. R0079 must be issued only after exact reviewed R0078
and R0082 evidence exists. R0080 must be issued only after exact reviewed
R0079 model/receipt evidence exists.

## Roundwatch and repository state

A four-hour Roundwatch activity lease expired while the single long R0078 node
continued correctly, briefly hiding the active round. A temporary heartbeat
now follows the real R0078 runner PID, reports shard progress, and closes from
the terminal verdict.

The permanent fix is pushed in `workshop` at
`188b4eea632b9492138e65a4efe378c1417f8bd7`: the slim runner now renews its
activity lease every 60 seconds while a node subprocess is alive. Timeout
semantics are preserved. The new regression plus the Roundwatch suite passed
43/43.

At the last repository audit, all relevant worktrees were clean and their
local/upstream tips matched, and direct `ls-remote` checks confirmed the same
objects on the remote:

- `latent-labs/main`: `b3e344bfd461...` before this closeout-note update;
- `latent-basemap/main`: `abb134a29ee3...`;
- `workshop/main`: `188b4eea632b...`;
- R0078: `883a4e1e2b8e...`;
- R0079: `e8a560eb6d36...`;
- R0080: `8aa52844d094...`;
- R0081: `01e36ecc3ba3...`;
- R0082: `5e5d6c23866a...`.

## Exact next handoff

1. Let R0078 finish; publish its honest result and independent review.
2. Run/review issued R0082 immediately after the GPU is free.
3. If and only if both exact capabilities pass, issue R0079 from the prepared
   release with the late materialized artifact and review hashes.
4. Review the R0079 execution receipt/model, then issue R0080 from its prepared
   release.
5. Use R0080's pre-registered matched/full decision to choose 150M versus
   diagnosis/bisection. OOD and local map artifacts remain separately labeled,
   useful non-gating evidence.
