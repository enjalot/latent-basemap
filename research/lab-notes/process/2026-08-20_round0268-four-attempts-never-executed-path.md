# 2026-08-20 — R0268 100M flagship: four attempts, four failure modes, and the never-executed post-training path

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/runs/round-0268/` (queue, logs, salvage/attempt{3,4}-preserved),
`gsv:~/code/latent-basemap-run` (run-checkout), branch `basemap-100m/round-0208`
**Round:** basemap-100m R0268 (100M ×2 host-int8 flagship, n=3). Seed-42 has been trained FOUR times
(~98 GPU-h) without yet producing a usable cell — every failure was in the post-training plumbing, none
in the science.

## The four failure modes (each one step downstream of the last)

| attempt | launch | wall | died where | root cause |
| --- | --- | --- | --- | --- |
| 1 | `run_in_background` task | 23.83h | 100M transform (`model.transform`) | external SIGINT — Claude-harness background-task ~24h reap |
| 2 | `setsid nohup` (ppid=1) | 1.8h | early in training | systemd **session-scope** reap (setsid changes session-id + ppid but NOT the cgroup; the launching `session-N.scope` was `State: closing`) |
| 3 | `systemd-run --user` | 23.86h | 100M transform | node `CellWatchdog` **swap-growth abort** (threshold 1 GiB): reading the 153.6 GB fp32 substrate evicts other jobs' anon pages to swap → >1 GiB growth → `interrupt_main()` |
| 4 | `systemd-run --user` (R9) | 23.86h | **train-receipt assembly** | latent **`int8_full` use-after-del**: `del model, int8_dataset, int8_full` then `int8_full["manifest_signature"]` in the receipt → `UnboundLocalError` |

Fixes, in order: (1) launch under a session-independent cgroup — `systemd-run --user`, not
`setsid`/`nohup` (memory `gpu-run-liveness-check`); (2) R9 **seal-before-transform** phase split — seal
the train receipt BEFORE the unguarded transform so a transform-phase death can't burn the train, and
run the transform OUTSIDE the CellWatchdog (correct guard scope); (3) R11 — drop `int8_full` from the
`del` + refactor both receipt assemblies into pure, EXECUTION-tested helpers + a use-after-del AST guard
across all four handlers + a whole-pipe rehearsal gate.

## The lesson: a code path that never runs to completion accretes bugs at every step

The train→save→**receipt→seal→transform→transform-receipt→done** path had NEVER executed end-to-end in
any attempt. Pre-R9 the receipt ran AFTER the transform, and the transform always crashed first
(attempts 1, 3) — so the receipt assembly's latent `int8_full` bug sat masked. R9 correctly moved the
receipt earlier, and the bug fired on attempt-4 for the first time. Each fix validated the LAST failure
while a new one waited one step downstream:
- attempt-1 fix (launch mode) → attempt-3 hit the watchdog;
- attempt-3 fix (phase split) → attempt-4 hit the receipt bug;
- attempt-4 fix (int8_full) → the transform-receipt / done-marker / runner-validation steps were STILL
  never-executed.

**Why review kept missing it:** the R9/R10 tests were STRUCTURAL (asserting seal-before-transform
ORDER via AST) and never EXECUTED the receipt assembly; two independent adversarial source reviews read
the dict where a `del`'d name still parses as defined (`UnboundLocalError` is a runtime property invisible
to source/AST-name analysis). This is exactly the "boundary NameError that costs a 24h train" the
review process had explicitly flagged as the thing to prevent — and it still cost attempt-4.

**The durable countermeasures (R11):**
1. Both receipt dicts are built by PURE helpers (`_assemble_train_receipt`, `_assemble_transform_receipt`)
   with unit tests that EXECUTE them on representative inputs — any KeyError/unbound/bad-index fails in
   <1 s, not after 24 h.
2. An AST use-after-del detector runs against ALL FOUR node handlers (guarded by a detector-fires test).
3. A mandatory **whole-pipe rehearsal** before attempt-5: the REAL seed-42 node runs via the REAL runner
   (`experiments/round0268_rehearsal.py` + a NON-EVIDENCE rehearsal queue) with ONLY `model.fit` stubbed
   to load attempt-4's byte-identical preserved model — so receipt assembly, seal, the fixed transform
   poll, the 100M transform, the transform-receipt, the done-marker, and the runner's validation all
   execute for real (~40 min) before another 24 h train is risked. The rehearsal validates the whole pipe
   at once, which is the only thing that would have caught this class.

## Positive finding: the recipe is byte-stable across seeds/runs

Attempts 3 and 4 (identical seed 42, data, dose, on the fixed host-int8 path) produced **byte-identical**
`model.pt` — sha256 `5bc2cd58cf81de2acf376f4b58bc37f9b7a38e13b9351f27efa52397308ff2b0` — and each logged
the exact same dose accounting (`8,327,508 / 8,327,508 succeeded, 0 AMP-skips, 0 non-finite`). This is
genuinely valuable evidence about the recipe: the 100M ×2 host-int8 training is fully deterministic and
numerically clean at scale. The science was never in question across these four attempts; only the
plumbing failed, and it failed loudly and fail-closed every time, with **zero corrupted evidence**.

## Salvage stays closed

All four clean-but-unsealed trains are preserved as NON-EVIDENCE (`salvage/attempt{3,4}-preserved/`),
never panel inputs. Byte-identical determinism does NOT reopen salvage: a receipt attests what happened
in the live process that trained the artifact; reconstructing a dead process's telemetry is fabrication
regardless of how reproducible the weights are. The hard line from attempt-1 holds. Seed-42 retrains
(attempt-5) on the R11 node after the rehearsal passes.

## Coda (2026-08-22): seed43 sealed clean, then owner wind-down

**Attempt-5 (seed43) sealed clean** on the R11-hardened node — the first flagship cell to complete the
whole pipe (train → save → seal train-receipt → transform → transform-receipt → done) end-to-end, 23.91h
gpu wall, runner terminal `succeeded`. Real evidence (schema clean, no rehearsal marker): all 10
train_checks TRUE, optimizer_updates 8,327,508 (exact ×2, 0 skips), transform_checks pass; map collapse
1.0176 / fog 0.1924 (healthy). This is the R11 validation in production: the never-executed path now
executes at scale, first try. The R11 rehearsal (whole pipe, `model.fit` stubbed to attempt-4's
byte-identical model) had passed first try the day before — the gate did its job.

**Then the owner wound R0268 down INCOMPLETE (2026-08-22):** B2 (seed44), B3 (seed42 retrain), B4
(panel+gate) cancelled; the seed42 retrain-vs-exception question moot. Not a failure — a redirect to a
next-generation recipe ladder on a new data mixture (sandbox found dose×8 + tanh neg-loss cap +
pos_ratio 0.10 at +30% quick-FFR; a Reddit register gap motivates the new mix). seed43's cell is banked;
all preserved non-evidence stays. **The durable yield of this campaign is the hardening infra** — phase
split, pure execution-tested receipt helpers, use-after-del guard, the rehearsal harness, per-node
interruptible queues, and the launch discipline — all of which carry forward. Closure: `basemap-100m/result-0268-2026-08-22.md`.
