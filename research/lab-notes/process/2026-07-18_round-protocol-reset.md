# 2026-07-18 — basemap-100m round protocol reset to slim v2

**Machine:** GSV
**Assets:** `gsv:~/code/latent-labs/basemap-100m/{README.md,AGENT_STARTUP.md}`;
`gsv:~/code/workshop/rounds/runner.py` (workshop commit `ad41a93`);
`gsv:~/code/.roundwatch/archive-v1-2026-07-18/`;
`gsv:/data/latent-basemap/runs/round-0017/queue/attempt-1-controller/`

## Correction — 2026-07-19

This note's original “accepted map” and fp16 causal language was premature.
R0017's independent review found 396 AMP-path events (not 299) and showed that
the released accounting cannot distinguish scaler overflow from a genuine fp16
model-gradient non-finite. R0018 proves that the bf16 treatment completed; it
does not identify the fp16 failure mechanism.

R0018's registered panel also mislabeled a uniform bounding-box random control
as the same-architecture untrained-projector floor, and its aggregate numerical
check used three nonexistent guard keys. A post-hoc no-training correction used
three deterministic exact-architecture MiniLM initializations against the same
R0018 map/query/truth artifacts; each scored 0.0004 FFR, giving a conservative
trained lift of 1072×. The actual persisted guards are finite/non-collapsed and
pass under their real names. Thus R0018 remains a strong complete candidate,
but “accepted” is reserved for independent review. Total GPU-required node
wall across every R0018 attempt was 3.3649 h, not the earlier ≈4.0 estimate.
Receipt:
`gsv:/data/latent-basemap/runs/round-0018/posthoc-untrained-floor.json`.

## Why

Owner review of the round program found an inverted verification economy.
Since the protocol started 2026-07-16:

- 17 round contracts, 8 results, 14 reviews (~500 KB of governance markdown)
  against **0.0006 reviewed GPU hours** on the ledger.
- Rounds 0006/0014/0015/0016/0017 were all the *same* ~3.5 GPU-hour
  experiment (seed-42 30M MiniLM rung); none reached CUDA.
- Every launch failure was a governance-layer defect, not a science defect:
  0014/0016 `refs/heads` vs `refs/remotes/origin` spelling; 0015 an
  input-cardinality bookkeeping mismatch (133 vs 139) plus a service-binding
  invalidation; 0017 attempt 1 a controller↔child launch-capability
  handshake (`child did not consume its inherited launch capability`).
- One-attempt governors made each of these typo-class failures *terminal*,
  forcing a fresh round + review + supersession cycle per typo. Round 0005
  spent 24.6 wall hours reaching a terminal result with zero GPU work.
- The verification machinery itself (sha256 of git/python/import closures,
  event-log double-reads, hash-pinned per-round dispatch shells keyed to
  ledger event IDs) defended against a Byzantine adversary that does not
  exist on a single-user workstation, while the bugs that historically hurt
  the science (silent weighted→uniform sampler fallback, scorer ID-path
  recall) were caught by cheap in-code checks and ordinary post-hoc review.

Meanwhile the pre-protocol overnight chain (2026-07-15→16, simple fail-stop
DAG + pre-run verification) had produced G1, O1, O2, and the 3-seed backfill
in one night.

## What changed

Retired: gate authorities, capability handshakes, tooling identity
verification, per-round dispatch scripts (archived to
`gsv:~/code/.roundwatch/archive-v1-2026-07-18/`), owner launch clicks,
review-gated launches, one-attempt terminal governors.

Kept: pre-registered round files with acceptance rules; fail-closed
science-level checks inside the release checkout (pipeline/sampler stamps,
exact update accounting, 45 upd/s perf floor, input-pack seals); canary
node; honest result files copied from receipts; independent post-hoc
reviewer watcher; GPU-hour caps + single flock lease; clean detached pushed
release checkouts; roundwatch as ledger/dashboard only.

New: `workshop/rounds/runner.py` (`bin/roundrun`) — ~300-line sequential
runner: preflight (release SHA + clean tree + input sizes), flock lease,
wait-on-busy-GPU, per-node subprocess with the queue's child environment,
done/failed markers, per-node logs, GPU-hours budget guard, best-effort
ledger updates, `runner-terminal.json`. Failure doctrine: pre-CUDA errors
retry in-round (done nodes skip); post-training aborts stop and preserve
evidence, relaunch needs an explicit `--retry-failed` + dated round
addendum. Standing bound: preparation wall ≤ 25% of expected GPU hours.

## Verification

- `roundrun --preflight-only` on the round-0017 queue: release
  `146981f7` clean, 143 declared inputs present at declared sizes.
- Node-dispatch dry test under the sealed venv: `configure_round0017()` +
  `_node_job` contract pass without the controller handshake.
- First real exercise: round 0017 → 0018 (see `logs/topics/basemap.md`).

## Outcome (2026-07-18, same day)

The slim runner drove the 30M rung to a **first accepted map** and, in doing
so, exercised exactly the failure-class discipline it was built for. An Opus
subagent ran the process cold from `AGENT_STARTUP.md` end-to-end (preflight →
tmux launch → canary → training steady state) with essentially no protocol
friction on its final attempt.

The bugs surfaced marched strictly *inward*, from governance to real science
code, each cheaply fixable in-round:

1. **Governance (retired-machinery residue):** the round-0005 controller's
   launch-capability handshake was still hard-wired into the scoring modules
   (`panel_v2`, `eval`, `compare_panel_cache`, `score_complete_panel`).
   Severed at release level; scientific checks untouched.
2. **Latent training bug:** `_abort_on_first_nonfinite` made the GradScaler's
   designed first-step calibration overflow terminal (fixed: first-strike
   only on genuine non-finites).
3. **Precision:** fp16 AMP diverged at 408k/500k on the low-distance gradient
   singularity → **bf16** (round 0018).
4. **Two latent scorer bugs:** `StreamedCoordinateArray` (the lazy 30M
   coordinate view, live since R0014) lacked N-D fancy indexing and
   `min`/`max`; the panel projection metric needs both. None had ever run
   before because no prior attempt completed training.

None of 2–4 were caused by the slim protocol; it *exposed* them by finally
reaching the science. Each fix cost a diagnose→fix→retry cycle of tens of
minutes, not a fresh round + review + supersession — the whole point. Real
GPU: 2.12 h for the accepted artifacts, ≈4.0 h including the two failed panel
re-runs (done-markers preserved the 2.1-GPU-h training across every retry).
Contrast the retired regime: 0.0006 reviewed GPU h across 17 rounds in the
three prior days.

Runner hardening landed during the exercise: `--retry-failed` now archives
both the stale failed-marker and the partial node output dir (workshop
`5d75d1b`), so a retry doesn't trip the release code's fresh-directory
refusal. Operator footgun observed twice: `git checkout --detach` advancing
the *worktree* instead of the run checkout because cwd persisted — always
pass `-C <run-checkout>` for the release advance.
