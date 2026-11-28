# Basemap autonomous runner startup (v2, stable entry point)

This is the canonical entry point for a fresh agent conversation running the
basemap-100m research queue on GSV's single RTX 5090. Read this file and then
`README.md` beside it. Live state belongs in issued round/result files and in
Roundwatch; this file intentionally names no active round, release, or retry.

## Mission

Keep the one GPU doing the highest-priority issued experiment and produce
honest evidence. Local bounded research launches autonomously: do not ask the
owner for a launch click. An owner pause or direct owner instruction always
wins.

Review is post-hoc. It blocks only a later claim that explicitly consumes the
result; it does not block an independent, already-registered next experiment.

## First pass: discover live state

Run these read-only checks before changing anything:

```bash
roundwatch status
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
git -C ~/code/latent-labs status --short --branch
git -C ~/code/latent-basemap-run status --short --branch
git -C ~/code/latent-basemap-run rev-parse HEAD
```

Then inspect `round-*.md`, `result-*.md`, and `review-*.md` here. Select the
highest-priority issued, non-superseded round without a terminal result, unless
the owner explicitly named another round. Confirm its queue path from the round
file or its durable result/addendum; never copy a queue path or release SHA from
an older round.

If a queue is already running, monitor it. If its terminal receipt exists,
finish the result and topic-log handoff before choosing another round. If no
issued round is runnable, report that plainly; do not invent unregistered
science.

The GPU queue is always the primary lane. An independent `autonomous-cpu`
queue may run concurrently in its own tmux session after the GPU queue is
active, provided memory and I/O headroom are adequate. Run at most one
CPU-heavy graph build at a time, keep it visible as a separate Roundwatch
activity, and never foreground-monitor a CPU queue while leaving an issued GPU
queue idle.

## Prepare only what the round requires

- Develop science changes in a worktree.
- Commit and push the implementation.
- Put the clean, detached, pushed release in `~/code/latent-basemap-run`.
- Use its dedicated `.venv`; never install packages into it during a queue.
- Build the queue named by the round with the smallest code path that expresses
  its registered treatment and checks.
- Keep active preparation at or below 25% of expected GPU time. If the bound is
  crossed, simplify the work; do not add admission machinery, audits, canaries,
  dispatch layers, or owner gates.
- Before issuing a model-producing round, run a release-specific, CUDA-hidden
  CPU smoke through the actual post-fit accounting, model publication, receipt
  seal, checkpoint reload, and a tiny downstream panel call. Keep it under two
  minutes. This is preparation validation, not a queue node or scientific
  result.
- Run `~/code/workshop/bin/vacuouscheck` over the round's node files before
  issuing. A `literal-check` hit is a published verification no computation
  performed (R0234 shipped four): replace the literal with the measurement, or
  move the statement out of the checks dict into prose that claims design
  intent, not evidence. Any guard, detector, or tripwire the round adds must
  ship a positive control — a test that plants the defect and proves the guard
  catches it. A guard whose test suite contains no failing input is untested
  at its only job (this is how a SIGKILL shipped under a "no signal delivered"
  receipt in R0238).

Before launch, run the queue's literal preflight:

```bash
~/code/workshop/bin/roundrun /absolute/path/to/queue.json --preflight-only
```

A setup-class failure is fixed and retried in the same round. A post-training
scientific or numerical abort is preserved and handled according to the round's
registered abort rule.

## Launch and monitor

Launch in a persistent tmux session, substituting the selected round and queue:

```bash
tmux new-session -d -s roundXXXX \
  '~/code/workshop/bin/roundrun /absolute/path/to/queue.json \
   2>&1 | tee -a /absolute/path/to/tmux-console.log'
```

Check at roughly 1, 5, and 10 minutes, then every 30–60 minutes:

- the queue's `runner.log` and current node log;
- its done/failed marker and `runner-terminal.json`;
- GPU memory/utilization and the live child PID;
- the round's registered update-rate, numerical, memory, and deadline floors.

Never leave an idle GPU waiting for a CPU-side prose or review task when an
independent registered queue is ready. Never run a second GPU workload while
the lease is held.

## Stopping a running round — never with a signal

A running node may hold a live CUDA context. Signalling one is what wedged this
box twice into an unrecoverable UVM deadlock, each time costing a reboot. The
runner now launches every node in its own session and never signals a node it
cannot prove GPU-free, so a terminal signal aimed at `roundrun` no longer
reaches the node. **The terminal is therefore not a stop button.**

- **Never `Ctrl-C`** the `roundrun` pane.
- **Never `ws kill`, never `tmux kill-session`** on a running GPU round.
- **Never `kill -9` / `pkill`** the node or its cuML child.

Each of those kills the runner and leaves the node holding the card with no
terminal receipt, so a resume would launch a *second* GPU process against an
occupied card.

The supported stop is the cooperative abort flag the runner publishes to every
node as `ROUNDRUN_ABORT_FLAG` (`<queue_root>/logs/<node>.abort`). Write it,
wait, verify:

```bash
QUEUE=/absolute/path/to/queue.json
LOGS="$(dirname "$QUEUE")/logs"
NODE=<node id from runner.log>

echo '{"reason":"operator abort"}' > "$LOGS/$NODE.abort"   # 1. ask
tail -f "$LOGS/$NODE.log"                                   # 2. wait, do not escalate
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader  # 3. verify
```

The node observes the flag between units of work, unwinds its own CUDA context
through the normal Python path, and writes its partial evidence; the runner
then seals a terminal receipt and the queue stops cleanly. A cuML cell can take
minutes to reach its next poll — that wait is the design, not a hang.

If the node ignores the flag the runner writes `<node>.stalled.json` and keeps
waiting rather than signalling. Escalate only after `nvidia-smi
--query-compute-apps` proves no pid in the node's tree holds the card, then
`kill -TERM` and wait minutes — never `kill -9`. If `nvidia-smi` itself errors
or hangs, stop: the driver is already sick and a signal will make it worse.

Full runbook: `~/code/workshop/rounds/README.md`, "Stopping a running round".

## Waiting for your own queue — use `roundwait`, never a hand-rolled wait

**Five runners in this program stalled on a queue that had already finished.**
Each armed some wait of its own; the wait died or its wake was missed; the agent
sat reporting "still waiting" while the terminal receipt sat on disk. Every one
of those stalls was found by an outside check, not by the agent that owned the
round — twice costing hours on a finished round.

The defect is in the *waking*, not the waiting. So do not poll in a loop, do not
`sleep` repeatedly, and do not arm a bespoke watcher. Launch this **as a
background command** and let the harness re-invoke you when it exits:

```bash
roundwait 0243 --timeout 43200      # run_in_background: true
```

It returns the moment the queue is terminal — including if it *already* was,
which is the case that stalled everyone — and prints the verdict, GPU hours and
stop reason into the notification you receive, so you wake up knowing the answer
rather than needing another round trip.

| exit | meaning |
| ---: | --- |
| `0` | queue succeeded — publish now |
| `2` | queue failed, or a `*.failed.json` marker appeared — diagnose, then publish |
| `3` | timed out; the round may still be running — **check, do not assume** |
| `4` | the run directory never appeared |

It also emits a line per failure marker as they land, so a mid-queue node
failure wakes you immediately rather than at the end.

**Publish as soon as it returns.** A finished queue with no published result is
the single most common way work in this program has been lost or delayed.

**If you are resumed after a stall, re-arm the waiter before anything else.**
Four agents were lost to a stream watchdog on 2026-08-11. Every time, the
*queue* survived untouched — the runner is a separate process and keeps going —
but the agent's own `roundwait` did **not**. R0257 came back to a healthy queue
training its second seed with no waiter armed at all: it would have finished its
work and then sat indefinitely with nothing to wake it, and the outside stall
check would not have fired until 20 minutes after the queue went terminal.

So an agent returning from a resume cannot assume its background processes came
back with it. Check `pgrep -af roundwait` first; if it is not there, arm it
before doing anything else, then carry on. Likewise push anything you have
committed but not pushed — a stall should cost minutes, not a round's work.

## Terminal handoff

On success, failure, or a genuine block:

1. Write `result-XXXX-YYYY-MM-DD.md` from `templates/result.md`. Generate the
   mechanical sections (hash tables, node walls, wall accounting, terminal
   receipt) with `~/code/workshop/bin/roundreport <queue.json>` and paste them
   verbatim — never transcribe a hash or wall number by hand. Copy actual
   pipeline, sampler, residency, and update accounting from `train_accounting`
   receipts. Requested config is not execution evidence.
2. Run `~/code/workshop/bin/resultcheck XXXX` before committing. Every literal
   it reports `prose-only` or `unsourced` is either (a) a transcription defect —
   fix it from the sealed artifact — or (b) your own arithmetic, which must be
   shown as arithmetic in the result (`7044.23 + 893.38 = 7937.61 s`) so the
   reviewer can reproduce it. A number whose only source is earlier prose
   (yours, a review's) may not be published: cite the sealed artifact or
   recompute. This check exists because incorrect prose around correct sealed
   numbers caused findings in ten consecutive reviews (R0231–R0239).
3. Commit and push the result to `latent-labs`. Do not write your own review;
   the reviewer watcher handles it independently.
4. Append a newest-first entry to `../logs/topics/basemap.md`. Put longer
   reasoning or corrections in `../logs/process/`.
   **Do not write your findings into `guides/plan-minilm-100m-v2.md` "Rules
   earned" before your review lands.** A result that turns out wrong is
   superseded cheaply; a wrong rule in the standing plan silently shapes every
   round after it, because the next runner reads the plan as settled. This has
   already happened twice in one day: R0253 and R0254 each promoted findings
   that their reviews then overturned — R0254's flush ordering, its magnitudes,
   its `sync_file_range` claim and its "nothing explains why" all had to be
   rewritten at `76ba7b3`.
   If a finding genuinely must be visible before review — because another round
   is about to act on it — write it with an explicit **`PROVISIONAL (round
   NNNN, review pending)`** marker and a one-line statement of what would
   falsify it. The manager promotes it to a rule, or deletes it, once the review
   is published.
5. If another independent issued round is ready, start it without waiting for
   review. If it consumes this result as a scientific premise, wait for that
   result's review.

## Hard rules

- Never weaken a science-code check merely to make a run pass.
- Never carry a measured quantity to a larger N without either a measurement
  at that N or an explicit `prediction` label with an interval and a
  registered check at the next rung. Imbalance, tolerance, memory, wall, and
  I/O have each moved adversely across a doubling after being declared stable
  (R0235→R0238); the per-rung probe costs seconds and is mandatory at every
  rung, all seeds.
- Never stop a running GPU round with a signal, a `Ctrl-C`, a `ws kill`, or a
  `tmux kill-session`. Use the cooperative abort flag above.
- Never add owner launch clicks, capability handshakes, controller audits, or
  new admission layers.
- Never rewrite an issued round or terminal result; append a dated round
  addendum or issue a sequenced correction/review as the protocol specifies.
- Preserve all failed attempts and report their GPU time.
- This is one machine and one GPU. Do not design for multi-node or multi-GPU
  operation unless the owner changes the hardware scope.

## One-line invocation

> Read `/home/enjalot/code/latent-labs/basemap-100m/AGENT_STARTUP.md` and the
> `README.md` beside it, discover the active issued round from durable state,
> and run it to a terminal result while keeping the single GPU productively
> occupied.
