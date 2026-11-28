# Basemap 100M round protocol (v2, slim; v2.1 amendments 2026-07-27)

**Rewritten 2026-07-18 after the owner's process review.** The v1 protocol
(gate authorities, capability handshakes, tooling hash-pinning, per-round
dispatch scripts, owner launch clicks) is retired; it produced 17 rounds and
0.0006 reviewed GPU hours in three days, and every launch failure in rounds
0014–0017 was a defect in the governance layer itself, never in the science.
The v1 text is in git history if you need to reconstruct an old round.

The protocol keeps exactly the safeguards that caught real scientific bugs,
and nothing else:

1. **Pre-registration** — a round file states hypothesis, exact config,
   budget, and acceptance rule *before* the run.
2. **Fail-closed checks in the science code** — pipeline/sampler/residency
   stamps, exact update accounting, canary rate floors, input-pack seals.
   These live in the release checkout and run inside the nodes.
3. **Honest evidence** — a result file that copies *actual* accounting from
   the run receipts, never the requested config.
4. **Independent post-hoc review** — the reviewer watcher reads pushed
   results and writes a review. Review never blocks the next launch; it
   blocks only downstream claims that consume the reviewed result.
5. **Budget caps** — GPU hours per queue and per month, plus a single
   exclusive GPU lease (flock).

## The three files

Same handshake as v1, same naming, same immutability:

- `round-XXXX-YYYY-MM-DD.md` — the pre-registration. Frontmatter: `round_id`,
  `status`, `base_commit`, `gpu_hours` (min/expected/max), acceptance
  thresholds. Body: outcome, scope, job graph. Issued rounds are append-only:
  corrections are dated addendum sections, not rewrites.
- `result-XXXX-YYYY-MM-DD.md` — written after the queue reaches a terminal
  state. Canonical frontmatter uses `created_utc`, `release_commit`, and
  `gpu_hours_reported` (the reviewer accepts `result_date`,
  `release_sha_final`, and `gpu_hours` only as historical aliases for results
  0017/0018). It leads with a short digest, then actual `train_accounting`
  values, artifact paths + hashes, GPU/wall time, and every deviation from the
  round file. A runner may say its selector passed; only a review may call the
  result accepted.
- `review-XXXX-….md` — written by the independent reviewer watcher (or the
  owner), never by the agent that ran the round.

Ownership stays strict: the runner writes the result, never its own review,
and never rewrites an issued round.

## Execution

A round runs as a **queue manifest** (`queue.json` under
`/data/latent-basemap/runs/round-XXXX/queue/`) driven by the slim runner:

```bash
~/code/workshop/bin/roundrun /data/latent-basemap/runs/round-XXXX/queue/queue.json
```

The runner binds the exact queue-manifest bytes; verifies the release checkout
is clean, detached, and at the manifest's `release_sha`; checks all declared
inputs exist at their declared sizes; takes the flock GPU lease; waits (not
fails) if the GPU is occupied; then runs each node in a fresh subprocess of
the release venv with per-node logs and durable attempt/final receipts,
enforcing the queue's cumulative GPU-hours cap. It rechecks the manifest and
checkout before and after every node, rejects unreceipted pre-existing
outputs, and requires every declared output to be nonempty before minting a
completion receipt. It posts best-effort progress to Roundwatch.
`--preflight-only` checks everything and runs nothing.

**Stopping a running round is a documented, signal-free procedure.** A node may
hold a live CUDA context, and the runner deliberately never signals one it
cannot prove GPU-free, so `Ctrl-C`, `ws kill` and `tmux kill-session` kill the
*runner* and leave the node holding the card with no receipt. Never use them on
a running GPU round, and never `kill -9`. Write the cooperative abort flag
instead — `<queue_root>/logs/<node>.abort` — then wait and verify with
`nvidia-smi --query-compute-apps`. Procedure: `AGENT_STARTUP.md`, "Stopping a
running round"; full runbook: `~/code/workshop/rounds/README.md`.

Resume accounting is cumulative across successful and failed attempts. An
in-flight attempt receipt left by an interrupted controller blocks silent
replay until its GPU wall is reconciled; a final receipt written before the
interruption is recognized by its matching attempt identity. New queues use
done/failed receipt v2 and terminal receipt v3. Historical v1 receipts remain
reportable, but they are not silently promoted into resumable v2 evidence.

Release discipline stays: science runs from a clean, detached, pushed commit
in `~/code/latent-basemap-run`. Develop in a worktree, commit, push, advance
the run checkout — that's the whole ceremony.

For a model-producing release, preparation includes one CUDA-hidden CPU smoke
that reaches the actual post-fit accounting and seal code, publishes and
reloads a tiny checkpoint, and calls the downstream panel interface. It must
finish within two minutes and stays outside the queue: its purpose is to catch
late NameErrors, accounting-shape drift, serialization failures, and panel API
drift before hours of GPU training.

**Before any FIRST-AT-SCALE round, run the panel end-to-end at the target rung's
scale on a throwaway map BEFORE the real round** (in addition to enumerating every
scale-conditional guard/limit/admission in the node path — see
`plan-50m-stage-2026-08-15.md`, "Durable fix"). A single ≥8M `score_panel` pass on a
disposable coordinate map exercises the whole panel path — the scale-admission guard,
the reference-key/`kf` validation, the peak-byte preflight, and the actual neighbour
passes — at the scale the round will hit. R0267's 50M panel was the first ≥8M panel
in the slim runner: because the panel was never exercised at scale before the real
round, it tripped the ≥8M scale-performance admission (the *fifth* 2M-tested/50M-first
requirement) and then `score_panel`'s fail-closed reference-key validation (the
*sixth*: a frozen 2M reference cannot be reused at 50M — its data key and `kf` both
differ). Both trips would have surfaced cheaply in a pre-round throwaway-map pass
instead of after a train, so this pass is now a required pre-flight for any rung whose
panel scale has not been run before.

**Standing ladder-construction rule (owner, 2026-08-17): every future substrate ladder
includes the 2M family rung BY CONSTRUCTION — the ladder's nested prefix is rooted on the
sealed 2M family substrate — so frozen-reference purity is gateable at every rung.** R0267's
50M rung tripped this: the R0237 ladder is NOT rooted on R0218's 2M family substrate, so the
50M substrate's first-2M rows (`cdb11377…`) are a different build lineage than R0218's frozen
2M reference (`cb44d0a7…` = R0216-c3) the family purity bands were fit on. With no shared 2M
prefix, frozen-reference purity is not gateable at 50M, so the owner ruled purity
DESCRIPTIVE-only there (scored against an R0237-prefix inline reference, clearly labelled with
the lineage caveat; see `plan-50m-stage-2026-08-15.md` "Amendment — purity is DESCRIPTIVE-only
at 50M"). Rooting every future ladder on the sealed 2M family substrate removes the constraint
by construction.

## Failure classes

- **Setup / pre-CUDA mistakes** (bad flag, wrong path, ref spelling, a bug
  in the runner itself): fix it and re-run **in the same round**. Completed
  nodes skip via done-markers. No addendum needed unless the science, inputs,
  or budget change.
- **Dynamic conditions** (GPU busy, owner pause): the runner waits and
  rechecks. Not an error.
- **Aborts after training starts** (OOM, non-finite loss, perf floor,
  drift): the node leaves a `.failed.json` marker and the runner stops.
  Inspect the log, record what happened, and decide. Relaunching after a
  fixed bug is a dated addendum to the round file plus `--retry-failed` —
  a new round is needed only when the treatment, inputs, thresholds, or
  budget change.

## Budgets and the overhead bound

- ≤ 8 GPU hours per queue; monthly cap lives in the roundwatch ledger.
- **Preparation wall time ≤ max(25% of the round's expected GPU hours,
  10 minutes).** *(Amended 2026-07-27: the fixed 10-minute floor exists
  because sub-0.1-GPU-hour qualification rounds structurally breached a pure
  percentage — the literal discovery/checkout/test/preflight path takes a few
  minutes regardless of GPU size, and adjudicating "21× overages" on
  25-GPU-second rounds was itself bookkeeping waste.)* If you cross the
  bound, simplify to the literal minimum path — do not add machinery,
  audits, or a second canary. Crossing the bound twice on one round means
  stop and flag the owner.
- Time accounting in results: active prep, GPU wall, stalled/waiting —
  reported separately, honestly, **derived from receipts via `roundreport`**
  (see below), never reconstructed from memory.

## What is deliberately forbidden

Do not rebuild what was removed. Concretely, never add: capability or
launch-token handshakes; sha256 verification of interpreters, git, or import
closures; per-round dispatch shell scripts keyed to ledger event IDs;
one-attempt governors that make pre-CUDA errors terminal; owner launch
clicks for in-budget local research; reviews as a precondition for running
an already-registered experiment. If a check does not defend a *scientific*
claim or the *machine*, it does not belong in the launch path.

## v2.1 amendments (2026-07-27) — bookkeeping cost controls

Owner review of rounds 0050–0082 found the epistemics sound but the
documentation ~80–90% chain-of-custody ceremony: reviews re-hashed tens of GB
per round, blocked on hand-transcription typos, and "partial" became the modal
verdict for reporting trivia while the science was fine. These amendments cut
that cost without weakening any check that defends a scientific claim.

### Results are generated, not transcribed

The mechanical sections of a result — frontmatter values, terminal receipt,
node wall table, input/output hash tables, wall accounting — MUST be produced
by `~/code/workshop/bin/roundreport <queue.json>` and pasted verbatim. The
runner agent writes prose (digest, contract deviations, interpretation) around
them. Hand-transcribing a hash or wall number into a result is a protocol
violation. The slim runner's terminal receipt (v3) stamps start/finish
checkout state, start/finish queue-manifest SHA-256, cumulative
prior/invocation GPU wall, whether accounting is complete, GPU lease wait, and
per-node validation receipts, so none of those need reconstruction.

### Review verification is proportionate

A review always verifies, from raw receipts: the selector/decision arithmetic,
`train_accounting` fields behind any training claim, output artifact hashes,
and inputs small enough to rehash cheaply (≤ 1 GiB). For larger inputs,
size-check plus declared-hash lineage suffices **when a prior reviewed round
already verified those bytes at creation**; a full rehash is required only
when the review releases evidence whose downstream consumer directly consumes
those bytes and the lineage is broken or unclear. `roundreport --rehash-all`
does this mechanically — reviewers diff its output against the result instead
of re-deriving tables by hand.

### Reporting defects are corrected, not litigated

A defect that is mechanically recoverable from raw receipts (a transcription
typo, a mislabeled wall interval) is corrected in the review by stating the
canonical receipt value. It does not by itself downgrade the verdict. A review
downgrades to `partial`/`rejected` only when a claim is left unverifiable or
wrong, when GPU/scientific state is misrepresented, or when evidence a
downstream round needs is absent.

### Mutable views never block

Regenerated inventories and dashboards (`/data/latent-basemap/maps.json`, the
map-registry site, roundwatch displays) are **views**. A round binds only its
own immutable snapshot artifacts. Divergence between a view and an immutable
snapshot is a note for the registry maintainer, never a review block.

### What this does not change

Pre-registration, append-only issued rounds, fail-closed science checks,
honest results, independent post-hoc review, budget caps, and the ban on
rebuilding v1 gate/capability machinery all stand unchanged.

## Owner campaign documents

An owner-issued `campaign-YYYY-MM-DD-<slug>.md` file in this directory sets
research priorities for a bounded window (which tracks to run, in what order,
with what budgets and decision rules). Campaign docs are **guidance, not launch
authority**: every experiment they describe still gets a normal preregistered
round with its own selector, budget, and review. When no issued round is
runnable, consult the newest ACTIVE campaign file before reporting idle — it is
the standing owner instruction for what to register next. A campaign never
overrides the protocol above, never weakens a science check, and never
authorizes a claim that an accepted review has blocked.

No active basemap-100m campaign. The program moved to
`../guides/plan-minilm-100m-v2.md` on 2026-08-07 by owner direction. The
prompted-diverse U12 seed family is **paused mid-way with two of three cells**;
everything needed to resume is in
`../logs/process/2026-08-07_diverse-seed-family-resumption.md`.

Most recently completed: `campaign-2026-08-07-u12-diverse-rung.md`
(rounds 0208–0214; W1, W2, W3, X and Y all delivered). Previously:
`campaign-2026-08-06-width-scaling-and-v0-ship.md`
(rounds ≥ 0202). Most recently completed:
`campaign-2026-08-05-width-contrast-and-mixed-gates.md`
(rounds ≥ 0190; the R0188/R0189 seed replays are complete and accepted).
Most recently completed:
`campaign-2026-08-04-composition-controlled-nested-ladder.md`.
Earlier completed: `campaign-2026-08-03-dose-ladder-and-baselines.md`.
Previously completed:
`campaign-2026-08-03-prompted-substrate-pivot.md`,
`campaign-2026-08-02-density-forensics-and-scale.md`,
`campaign-2026-08-01-bisection-and-universality.md`.

## Roundwatch

`roundwatch` (`http://gsv.local:8710`) is a **ledger and dashboard**: round
status, activities, GPU-hour accounting, durable events for the reviewer
watcher. It is never an authority — a runner must function fully with the
service down, and ledger calls are best-effort. `roundwatch status` is the
quickest live overview.

## After each round

Append a dated entry to `~/code/latent-labs/logs/topics/basemap.md` (newest
first): what ran, key numbers, asset paths with `gsv:` prefixes, next step.
Heavier narrative goes in `logs/process/YYYY-MM-DD_<slug>.md`.
