# Protocol v2.1 + post-120M staging session — 2026-07-27

Owner-directed session (evening, while R0078's 120M graph build ran to
completion). Two goals: cut the bookkeeping share of round documents, and
stage every next experiment so the GPU never waits on planning.

## Why v2.1

A 36-hour trajectory review of rounds 0050–0082 found the epistemics sound
but the documentation ~80–90% chain-of-custody ceremony:

- reviews re-hashed tens of GB of already-verified inputs per round;
- R0081's review blocked a table because a hand-transcribed SHA-256 was
  missing its final character;
- "partial" was the modal review verdict (July 26: 8 of 14; July 27: 7 of
  10), almost always for process/reporting trivia, never science;
- the 25%-of-expected-GPU prep bound was breached by nearly every sub-0.1
  GPU-h qualification round (R0074: "21×") because fixed ceremony dwarfs
  tiny GPU jobs — adjudicating those breaches was itself overhead;
- the mutable `/data/latent-basemap/maps.json` diverged from immutable
  receipts in three separate rounds (0064, 0069, 0076), blocking registry
  capabilities each time.

## What changed (all pushed)

**workshop `df85fd8` + `2b53a8e`-lineage (reviewer prompt):**

- `rounds/runner.py`: terminal receipt **v2** — `runner_started_utc`,
  `release_checkout` (head/detached/dirty), `queue_manifest_sha256`,
  `gpu_lease_wait_s`, per-node receipts. The two recurring review blocks
  (unreceipted checkout state, unreceipted prep/stall walls) are now
  receipt-derived.
- new `bin/roundreport` (`rounds/report.py`): generates a result's
  mechanical sections from receipts — frontmatter values, terminal receipt,
  node walls, input/output hash tables (inputs ≤1 GiB rehashed; larger
  size-verified with declared-hash lineage; `--rehash-all` for full), wall
  accounting (round-file issuance commit → runner start → terminal), and a
  findings list (missing/mismatched/failed). Validated against R0081: it
  reproduces the exact qualification hash (`ec062f5c…`) that was
  mistranscribed by hand in the original result. 44/44 workshop tests pass.
- `rounds/reviewer_agent.py` prompt: proportionate verification, correct
  (don't litigate) mechanically recoverable reporting defects, never block
  on regenerated mutable views.

**latent-labs (`basemap-100m/`):** README v2.1 amendments section; result
template + AGENT_STARTUP now require `roundreport` output verbatim; prep
bound is `max(25% expected GPU, 10 min)`.

**latent-basemap `8ee8ad4`:** `map_registry.py scan` now also writes a
content-addressed immutable snapshot to
`/data/latent-basemap/registry-history/maps-<utc>-<sha12>.json` when the
inventory changes (idempotent otherwise) and stamps the mutable view as a
view. Rounds/reviews bind snapshots, never `maps.json`.

Explicitly NOT changed: pre-registration, append-only issued rounds,
fail-closed science checks, honest results, independent post-hoc review,
budget caps, single-GPU lease.

## Staged science

Critical path unchanged: R0078 result/review → **R0082** → prepared R0079 →
prepared R0080. The R0082 launch sequence (checkout advance → queue
materialization with all six dependency hashes verified live this session →
preflight → tmux launch) is staged; a completion waiter is armed on R0078's
terminal receipt.

Five DRAFT rounds pre-registered (issuance order and windows in the plan's
2026-07-27-late status):

| draft | question | GPU-h |
| --- | --- | --- |
| 0083 | is the 0.90 graph-recall floor load-bearing for map quality? | ~4.6 |
| 0084 | seed-noise band at 90M (seed-43 replicate of R0075) | ~4.2 |
| 0085 | density v2 (duplicate-controlled anchors) + re-registered floor | ~0.3 |
| 0086 | 150M substrate + search qual (post-R0080 only; per-corpus graph design bound) | ~0.25 |
| 0087 | jina diverse-atlas 25M inventory (CPU-only; re-opens the deliverable) | 0 |

Rationale for 0083 first among drafts: three rounds (0077/0081/0082) and the
escalating 120M search policy all hang off a floor whose connection to map
quality has never been measured, and the 150M policy will be priced by it.

## R0078 at session close

At 21:30Z: 1,084/1,200 shards, zero failed markers, GPU 100%, corpus-
calibrated forecast ~22:25Z — matching the 18-hour checkpoint's projection
(`2026-07-27_120m-scale-session.md`).
