---
round_id: "XXXX"
created_utc: "YYYY-MM-DD"
status: draft
kind: experiment
priority: P1
planner: planner-reviewer
roadmap: ../guides/plan-basemap-100m.md
base_commit: "FULL_40_CHARACTER_SHA"
execution_authority: autonomous-gpu
can_change_frozen_decision: false
production_or_publishing: false
required_reviews: []           # rounds whose review released a capability below
capability_dependencies: []    # e.g. ["30m-input-pack-v1"] — consumed by hash
capabilities_produced: []      # e.g. ["30m-map-seed42"] if a later round consumes this
supersedes: []
gpu_hours: { minimum: 0.0, expected: 0.0, maximum: 0.0 }
end_to_end_wall_hours: { minimum: 0.0, expected: 0.0, maximum: 0.0 }
---

# Round XXXX — <one-line experiment name>

Standing machinery (admission, gates, failure classes, git/worktree, time
accounting, budget) is inherited from `README.md`. This file states only the
science and the bounds. Keep it to one page.

## Hypothesis

One or two sentences: what question this run answers and what result would
change our decision. Name the frozen decision it can inform (or "none").

## Treatment

- **Code:** unchanged from `base_commit` unless a bullet says otherwise. If code
  changes, list the exact behavioral diff and its focused test — nothing more.
- **Data:** the exact capability artifact(s) and full hash consumed. No "latest".
- **Config:** the exact treatment cells — model, recipe, seed(s), update budget,
  precision, sampler/residency path. State the actual `train_accounting` values
  the result must confirm (pipeline, sampler, positive-sampling semantics).
- **Non-goals:** what must NOT change (kept explicit so a run cannot broaden).

## Acceptance

Pre-registered metrics, thresholds, uncertainty (seed count), guards, and
renders. Say which outputs are diagnostic-only. State what an accepted review
releases (capability name + who may consume it).

## Bounds

- GPU budget (min/expected/max) and the branch that produces the max.
- One admission canary: the ≤5-min hot-loop check that hands directly to
  training (no audit or second canary between them — see README time accounting).
- Abort: the numerical/resource/deadline stops after a CUDA child starts.

Everything else — clean detached release, pushed reachability, input identities,
honest receipts, and post-hoc review — is standing protocol, not restated here.
