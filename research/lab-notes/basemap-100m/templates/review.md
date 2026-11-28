---
round_id: "XXXX"
created_utc: "YYYY-MM-DD"
status: partial
reviewer: planner-reviewer
round: round-XXXX-YYYY-MM-DD.md
round_sha256: "FULL_64_CHARACTER_SHA256"
result: result-XXXX-YYYY-MM-DD.md
result_sha256: "FULL_64_CHARACTER_SHA256"
verified_release_commit: "FULL_40_CHARACTER_SHA"
gpu_hours_actual: null
implementation_wall_hours_actual: null
review_wall_hours_actual: null
end_to_end_wall_hours_actual: null
paused_or_stalled_wall_hours_actual: null
releases: []
blocks: []
superseding_rounds: []
---

# Review XXXX — independent verification

## Verdict

Lead with `accepted`, `partial`, or `rejected`, then state exactly what survives.
Result completion alone is not evidence acceptance.

## Receipt verification

Verify the result's full implementation/release SHAs, implementation commit
message, ancestry, pushed reachability, clean run checkout, queue-manifest hash,
controller records, declared inputs/outputs, and raw artifact hashes. Record
independent commands/calculations.

## Contract matrix

| round requirement | evidence | verdict | notes |
| --- | --- | --- | --- |
| requirement | pinned artifact/hash | pass/fail/provisional | reason |

## Correctness and scientific interpretation

Distinguish implementation behavior, diagnostic observations, and claims the
design identifies. Check cohorts, controls, budgets, self-exclusion, conventions,
uncertainty, renders, and guardrails. Withdraw invalid aggregate fields
explicitly.

## Performance review

Compare estimated and actual GPU/wall time by phase; account for idle lease time,
retries, OOMs, cache hits, throughput, VRAM, and estimator error. State the new
calibration to use in later rounds.
Fill `gpu_hours_actual` from independently reconciled GPU-exclusive node time;
Roundwatch uses this reviewed value for the monthly budget ledger.
Independently reconcile active implementation wall, review wall, end-to-end
calendar wall, and paused/stalled intervals. State whether the estimate reset
threshold was crossed and whether the manager responded before continuing.

## Released and blocked downstream work

Name exact artifacts/decisions released, their hashes, and the rounds that may
consume them. State what remains blocked and why. Never release “all downstream
work” when only one artifact passed. Name capability artifacts explicitly; a
round-level verdict is not a substitute for a consumer binding the exact
accepted artifact and hash.
Use `capability:<name>` in `releases` for a reusable exact capability. Use a
four-digit round ID only when the release is intentionally restricted to that
one consumer. Never use `*`.

## Required corrections and next priorities

Give implementation-ready fixes in order. Material new science becomes a new
round rather than an edit to the completed contract.

## Knowledge-base updates

Record the topic-log correction, roadmap amendment, ledger update, and any
evidence-status changes made by this review.
