# 2026-08-08 — R0224: a SIGKILL on a CUDA context wedged the box, and the guard that followed

**Machine:** GSV
**Rounds:** 0224 (`round-0224-2026-08-08.md`, two dated addenda + one correction)
**Topic entry:** `logs/topics/basemap.md`, 2026-08-08 R0224

## What happened

R0224's first sweep attempt completed nine cells (all three `igd` at 2M/4M/8M)
and then reached `nnd-gd32-igd48-it20` at `N = 16,000,000` in `materialize`
mode. That cell:

- reached **`46.7 GB` host RSS**,
- exhausted **all `7 GB` of swap**,
- was still running at **`36:54`**, against `35.47 s` for the same setting at
  `8M`,
- and had two heavier cells queued behind it.

It was **SIGKILLed**. Because it held a CUDA context, the kill left a UVM
teardown thread uninterruptible; that deadlocked RCU, put **PID 1 (systemd) into
`D` state**, blocked all new SSH logins, and required a **SysRq hard reboot** at
~11:14 EDT.

## Why it happened

The round had an OOM *catch* and no OOM *prediction*. Every safeguard was
reactive: a cell had to be launched, run, and killed before anything was learned
from it. Nothing computed a cell's expected footprint and refused to start it.

Compounding it, the builder does not fail cleanly when it runs out of card.
cuVS nn-descent oversubscribes the device through managed memory, so exceeding
`32 GiB` degrades into UVM host paging rather than raising an OOM — which is
exactly the case a reactive OOM catch cannot handle.

## The fix

Three preventive mechanisms, registered as addendum 2 to the issued round:

1. **Predictive guard.** `predict_footprint()` / `guard_decision()` compute
   expected host RSS and device bytes from `N`, `dim`, `gd`, `igd` and dataset
   mode. Budgets: device `<= 24 GiB` of 32, host RSS `<= 60 GiB` of 123. A cell
   over budget is **never launched** and is recorded as `refused_a_priori` with
   its prediction. The host model separates **anonymous** (swappable) from
   **file-backed** (evictable) bytes and reproduces the measured
   `rss_after_load_bytes = 6,623,383,552` at 2M to within `106,496` bytes.
2. **Live watchdog**, 250 ms, sampling device-wide bytes, child `VmRSS`/
   `RssAnon`, and system swap. Abort is **SIGTERM into a Python exception**, so
   the interpreter unwinds and CUDA tears down normally. SIGKILL survives only
   after two SIGTERMs and a 180 s grace each, and is recorded when used.
3. **Ascend and stop.** Cells run in increasing `N`; once an `igd` fails at some
   `N`, no larger `N` is attempted for it.

## A defect in the fix, caught before it did damage

The first launch of the corrected queue was stopped **during the CPU assembly
node, before any GPU cell ran**. The assembly drove the page cache to `122 GB`,
and under that pressure the kernel evicted `~1.8 GB` of cold anonymous pages
belonging to idle daemons. `MemAvailable` stayed at `122 GiB` and nothing was at
risk — but the registered trigger was an **absolute** `1 GiB` of system swap, so
all fifteen sweep cells would have been aborted on arrival and the round would
have measured nothing.

The trigger became **swap growth over a baseline read immediately before each
child starts**. The safety property is unchanged: the cell that took the box
down drove swap from its baseline to exhaustion. Cost of stopping: ~5 minutes of
assembly, `0` GPU time.

Lesson worth generalising: **a system-wide absolute threshold is the wrong shape
for a per-job guard on a shared box.** Measure the delta the job causes.

## Did it work

Yes, and it also cost something.

- 3 cells refused before launch, 2 skipped by the ascent rule, 10 built.
- Watchdog took **41-175 samples per cell** and **never tripped**.
- **Swap growth `0.000 GiB` in every cell.** Nothing was SIGKILLed; no
  escalation of any kind was recorded.
- `0.09985` GPU-h against a `2.5` cap.

**The cost:** the guard's device model charges the dataset as device-resident.
The round then *measured* that to be false in memmap mode — cuVS only copies the
dataset to the device when handed a resident array. So `12M igd96`, `12M igd128`
and `16M igd48` were refused against predictions of `36.2 / 40.1 / 30.5 GiB`
when the one memmap cell that ran used `12.383 GiB`. Those cells would very
likely have built, and **the wall between 12M and 16M is unmeasured**. The
refusals are measurements of what the guard would start, not of the true limit,
and the result says so.

Fix before the next memmap sweep: charge the dataset to the device only in
`materialize` mode.

## Also learned

A `threading.Thread` subclass must not assign `self._stop` — it shadows
`Thread._stop()` and raises `TypeError: 'Event' object is not callable` on
`join()`. Caught by the new tests, not in production. This is the same class of
defect as R0220's queue dying to shadowing.

## Postscript — the 20.5-minute assembly was the runner's own fault

`result-0224` records the assembly at `20.5 min` against the first attempt's
`12.9 min` and attributes it to being CPU/disk-bound. The real cause was
runner-side contention: **two orphaned `pytest tests/ -q` runs the runner agent
had launched in the background and never reaped were consuming ~15 cores each**
(load average 55 on a box that should have been near-idle) for the whole
duration of the R0224 queue.

They were pure-CPU test processes holding no CUDA context, and were reaped
afterwards; load fell 55 -> 20 and swap dropped from `2,118 MB` to `760 MB` as
the kernel reclaimed. No GPU cell was affected in kind — the sweep's wall
numbers are GPU-bound and internally consistent (exponents `0.93-1.02`,
`r2 >= 0.9956`) — but the `20.5 min` figure should not be read as a property of
the assembly code, and the `~1.8 GB` of pre-existing daemon swap that forced the
watchdog-threshold correction was very likely produced by the same contention.

Operational lesson: **reap background jobs before launching a queue.** A
`--preflight-only` pass should probably also refuse to start when load average
is far above the core count.
