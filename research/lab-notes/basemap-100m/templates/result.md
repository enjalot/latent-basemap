---
round_id: "XXXX"
created_utc: "YYYY-MM-DD"
status: draft
runner: gpu-runner
round: round-XXXX-YYYY-MM-DD.md
base_commit: "FULL_40_CHARACTER_SHA"
implementation_commit: "FULL_40_CHARACTER_SHA"
release_commit: "FULL_40_CHARACTER_SHA"
pushed_ref: "refs/heads/basemap-100m/round-XXXX"
branch: "basemap-100m/round-XXXX"
run_checkout: "gsv:~/code/latent-basemap-run"
queue_manifest: "gsv:/absolute/path/to/queue.json"
gpu_hours_reported: 0.0
active_preparation_wall_hours_reported: 0.0
calendar_wall_hours_reported: 0.0
paused_or_stalled_wall_hours_reported: 0.0
capabilities_produced: []
---

# Result XXXX — <terminal outcome in one line>

Before committing, replace `draft` with exactly one terminal status:
`complete`, `failed`, or `blocked`.

Generate every mechanical section with
`~/code/workshop/bin/roundreport /absolute/path/to/queue.json` and paste its
output verbatim (protocol v2.1): receipt-derived frontmatter values, the
runner terminal receipt, node wall table, input/output hash tables, and wall
accounting. Never transcribe a hash or wall number by hand. Your prose covers
the digest, contract deviations, execution receipt, and interpretation.

## Digest

In a few sentences: what ran, terminal verdict, main scientific numbers, actual
GPU time, and the next decision. Use “candidate” or “runner selector passed”
until independent review; the runner never declares its own result accepted.

## Contract and deviations

- Exact issued round file and any dated addendum used.
- Every retry, failure, ambiguity, scope change, or threshold deviation.
- What did not run and why.

## Implementation and release receipt

- Base, implementation, and release commits (full SHAs).
- Implementation commit subject/body verbatim; it is the canonical account of
  what changed and which tests ran.
- Pushed ref and reachability check.
- Detached run-checkout HEAD and clean status.
- Queue manifest path and SHA-256.

## Actual execution receipt

For every training cell, copy the persisted `train_accounting` block or its
fields verbatim. At minimum include:

- actual pipeline and sampler class;
- positive-sampling and replacement semantics;
- weighting requested/effective;
- X residency and dtype;
- precision/autocast mode;
- attempted batches, successful positive-LR updates, all skip/non-finite
  counters, stop reason, LR-horizon and budget verdict;
- model/config/data/graph identities.

Requested configuration is not evidence. Missing actual-path fields make the
claim provisional and must be called out here.

## Scientific outputs and selector

List every registered metric, guard, uncertainty cell, threshold, and render.
Name controls precisely (for example, “uniform bounding-box random floor” is
not an “untrained-model floor”). Separate runner selector status from the
independent review verdict.

## Artifacts and cost

Paste the `roundreport` output tables (input/output hashes, node walls, wall
accounting) verbatim here. Add what the generator cannot know: peak VRAM/RSS,
GPU occupancy across earlier failed attempts, and the honest active-prep vs
stalled split of the issued->runner-start interval. Reconcile the issued
estimate.

## Claims and follow-up

Separate direct observations, inferences, and withdrawn claims. End with the
specific questions the independent reviewer should answer and any later round
that may consume the result only after review.
