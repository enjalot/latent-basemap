# October 19–20 baseline benchmark

Owner-authorized execution of the [eight-condition plan](../../../latent-labs/guides/plan-basemap-benchmark.md), with the [metric review](../../../latent-labs/research/reviews/2026-10-19-basemap-benchmark-metric-review.md) incorporated before scoring. Luna workers own data roles, baseline execution and metrics; the parent agent reviews their artifacts and manages admission.

Live artifacts: `gsv:/data2/latent-basemap-research/benchmark-20261019/`. The immutable input plan and review are under `registrations/`. `campaign.json` records the requested matrix, resource caps and the conservative deadline interpretation: **October 20, 2026, 09:00 America/New_York / 13:00 UTC**. The [benchmark page](http://gsv.local:5194/explorations-benchmark) reads a periodically refreshed status snapshot. A completed infrastructure job is not a completed benchmark cell.

The initial local limits are 24 CPU threads in aggregate, 88 GiB reserved job memory, one GPU job at a time, 30 GiB VRAM and 18 GPU job-hours. Jobs preserve at least 20 GiB available host memory and 100 GiB free on `/data2`. New artifacts are capped at 200 GiB. No paid cloud jobs are authorized by this campaign. The scheduler retains failed attempts and their costs, enforces timeouts over process groups, and acquires both historical GPU locks plus the run-controller's OFD lease. Occupancy time and sampled GPU utilization are reported separately.

## Execution order

1. Unit and synthetic checks, including independent arithmetic witnesses, checkpoint replay and immutable-reference insertion.
2. Small real-data checks with fully documented identity and protected-role exclusions.
3. All eight 524,288-row pilots, with exact role counts and saved coordinates.
4. The 2M comparisons, then the 4M comparisons as measured budgets allow. CPU fitting/scoring and GPU work have independent queues.
5. Review every completed result, retain failures/missing cells, and close out by the deadline. Only reviewed runs with at least 2M training rows support comparative claims.

Production roles need stable IDs, family identities, exact-vector digests and a consolidated registry of prior protected roles. Test queries remain sealed during development. Existing heads require a match of training IDs, preprocessing, graph, recipe and exposure history before reuse. OpenAlex and the other embedding conditions have different established neural recipes; their configurations are frozen and recorded separately.

## Running a reviewed job

```bash
.venv/bin/python -m experiments.benchmark_20261019.scheduler --spec /absolute/job-spec.json
```

A job spec provides `id`, an argv array, `threads`, `memory_gib`, `disk_gib`, `seconds`, `gpu`, `is_fit`, and expected output paths. Exit 75 means deferred admission; use a new revision ID after an executed attempt fails. The scheduler creates `jobs/<id>/{spec,state,receipt}.json`, `stdout.log`, and sampled `resources.jsonl`. Both launch and finish are recorded. Large jobs must have reviewed input/configuration identities and fit their runtime bound before the cutoff.

Focused checks live in `tests/test_benchmark_20261019_*.py`. They are run in the repository's Python environment. UMAP fitting uses the installed 0.6 environment and records a hash of its installed source; the repository's different UMAP installation is not used for those fits.

## Initial verified work

- Scheduler admission, deadline, duplicate-ID, reserved-environment and descendant-timeout checks pass.
- Synthetic UMAP fitting and frozen-reference projection pass. These are implementation checks, not map-quality measurements.
- The initial exact CUDA source-truth canary passes full-reference scalar witnesses and a fractional cutoff-tie fixture. Its first failed import attempt is retained in the job ledger.
- OpenAlex metadata extraction joined 24,260,000 candidate-store rows to source work IDs and normalized DOI hashes. Protected-role closure and production roles are separate steps.

The live receipts and subsequent review records take precedence over this initial status.
