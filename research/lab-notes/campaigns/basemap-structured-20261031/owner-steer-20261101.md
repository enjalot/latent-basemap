# Owner steer: Phase B engineering gates (2026-11-01)

**To:** structured basemap manager (`basemap-structured-20261031`)
**Scope:** this changes engineering and admission procedure only. Scientific definitions, registered rosters, endpoints, budgets B15–1%, query roles, sealed and confirmation data, and the 48 GPU-stage-hour / 240 CPU-core-hour envelope are unchanged. Do not use any outcome to repair a scientific choice.

## Why

Phase B has run about 8 hours of wall clock, spent 0.30 of 48 GPU-hours, and produced no architecture quality comparison. The GPU is idle. Every stop so far has been a harness, metadata, loader or self-imposed storage limit, not evidence about an architecture:

- R4 (learned 2D/32D) v6: test harness restored a saved list by reference. v7: a synthetic exception without a module name broke traceback formatting. The metadata retry cap then closed the path.
- P4 GPU 1: loader re-ran a padded 20,000-row transform for every 4,096-row request and hit its time limit. Fixed in tranche 2.
- P4 GPU 2: serving metadata check passed strings and booleans to a file-binding checker.
- P4 CPU 1 and 2: 2.9 MB over a physical reservation, then 0.8 MB over a 64 MiB retained cap, partly because profile summaries were stored twice. /data has 329 GiB free and /data2 720 GiB.
- P1 R1: row norm 8.0000007 against a limit of 8, a float32 rounding issue. R1/R2 load alarms fired after 192 of 81,920 updates.

Meanwhile the parts that test the computation passed: exact model/optimizer/event parity, a 33× faster update loop with compact storage, full-million P4 loading and exact resume. At that speed one R4 arm is roughly 15 minutes of GPU training. Phase A, which simply ran fits, used 8.5 GPU-hours in about 10 hours.

## Changes, effective now

1. **Harness and metadata failures are bugs, not outcomes.** Fix them and rerun. They do not consume a scientific retry, do not close a question and do not need a failure audit before the fix. Retry caps apply only to numerical GPU work that failed for a numerical reason.
2. **Run first, verify after.** For each admitted family, run the registered fits with checkpoints, then persist heads, model.pt and coordinates (heads and coordinates for every pilot). Scoring, uncertainty, serving and review run on the saved artifacts and can be repaired and rerun on CPU without retraining. A missing or failing serving or scoring path does not block training.
3. **Reviews look at results, not at plumbing plans.** Keep independent review for registrations (before any outcome) and for scientific claims (after). Drop separate reviewed approval for source installation, wrapper metadata, scratch retirement and cleanup. Stop charging fixed 30 to 60 CPU-second allowances for steps that measured under a second; charge what was measured.
4. **Use realistic storage limits.** Retained evidence up to 2 GiB per task and scratch up to 20 GiB per task, provided /data and /data2 stay above 60 GiB free. Do not duplicate profile summaries in checkpoints. Scratch can be deleted at the end of a family without per-file retirement reviews; keep receipts and hashes.
5. **Fix the trivial validity checks.** Compute the R1 norm projection in float64, or apply the dyadic bound with the existing 1e-6 tolerance consistently. Judge router load on the registered half and full checkpoints, not on a 192-update probe.
6. **Keep the GPU busy.** When a family is blocked on CPU work or review, start the next admitted GPU fit. Idle GPU during review is the failure mode to avoid.

## Order of work

1. **R4 learned 2D/32D now.** Fix the v6 alias and v7 exception bugs, then run the registered fresh pair (81,920 updates each) on OpenAlex and MONET with compact storage. Score afterward.
2. **P4 second tranche.** Fix the serving metadata type bug, raise the retained cap per item 4, rerun the missing serving and scoring components, then the registered J/C/full-input fits.
3. **P2, then P3**, using the same run-first pattern. Then P1 R1 with the norm fix, then M4, M2, M1, M3.
4. **The fixed 1M/4M density pair** uses the first family that has completed fits, per the existing fixed preference.

Target: at least one completed scientific comparison (R4 or P4) by tonight, Eastern.

## What stays

Sealed rows (255000+), confirmation sets and predecessor reserves stay closed. Registered rosters, endpoints, horizons and pass margins stay frozen. Report failures as they are, keeping implementation validity, mechanism, utility and promotion separate. No family is rejected on an engineering failure. Long jobs stay under systemd-run --user with outputs on /data or /data2. CPU work runs at nice 19 with single-thread BLAS.
