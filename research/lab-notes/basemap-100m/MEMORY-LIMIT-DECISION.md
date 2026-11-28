# Should `f87bc0a` merge? — `memory.high` vs `memory.max`, and the root-scope default

**Machine:** GSV
**Date:** 2026-08-11
**Subject:** `workshop@f87bc0a` — "roundrun: memory.high instead of memory.max, and
root-scope by default", on branch `runner-signal-safety`, not on `main`.
**Assets:** probe scripts `gsv:/tmp/claude-1000/.../scratchpad/memprobe/` (transient);
code under review `gsv:~/code/workshop/rounds/runner.py` at `a453bce`, `2c8b23d`, `f87bc0a`.

**Recommendation: MERGE WITH CHANGES.** Keep `memory.high`. Keep `root-scope`.
Add a throttle detector and a throttle *release* path in the runner, and verify
the limit after placement instead of asserting it before. Details in §6.

This was measured on the host only. No GPU was touched: R0251 held the card for
the whole session.

---

## 1. What the commit claims, and what the measurements say

`f87bc0a` rests on two claims. One is unsupported; the other is true but its
consequence is much worse than the review that motivated it recorded.

| claim in the commit message | measured verdict |
| --- | --- |
| "`memory.max` charges page cache … a `memory.max` breach OOM-kills" | **Half false.** It does charge page cache — but a cache breach does *not* kill. At a limit of `0.25×` the working set, `memory.max` logged `44,969` breach events and `oom_kill = 0`. It reclaims, exactly as `memory.high` does, at within 10% of the same cost. The memmap rationale for the switch does not hold. |
| "`memory.high` throttles and reclaims and the process **survives**" | **True, and that is the problem.** For the anonymous runaway — the only case `memory.max` would actually have killed — survival means an unbounded livelock, not a 3.4× stretch. |

Review-0249's `3.4×` is one point on a curve whose right-hand end is infinity.

---

## 2. The throttle curve — anonymous memory

Workload: touch every page of `W` bytes of anonymous memory in 8 MiB chunks.
Scope: `MemoryHigh=1 GiB` (or `MemoryMax=1 GiB`), `MemorySwapMax=0`,
`MemoryAccounting=yes`. Unlimited baseline in the same shape.

| `W` / limit | unlimited | `memory.high` | stretch | `memory.max` |
| --- | --- | --- | --- | --- |
| 0.5× | 0.139 s | 0.147 s | 1.06× | 0.157 s, completes |
| 0.8× | 0.201 s | 0.188 s | 0.94× | 0.217 s, completes |
| 1.0× | 0.233 s | 0.248 s | 1.06× | **SIGKILL at 0.251 s** |
| 1.2× | 0.281 s | **never completed** | **> 1,070×** | **SIGKILL at 0.252 s** |
| 1.5× | 0.344 s | **never completed** | **> 870×** | **SIGKILL at 0.252 s** |
| 2.0× | 0.440 s | **never completed** | **> 710×** | **SIGKILL at 0.236 s** |

"Never completed" is censored at a 300 s timeout. Rerun with an explicit budget
and progress accounting, same 1 GiB limit, 2 GiB target:

- unlimited: 2 GiB in **0.369 s** (`5.82 GB/s`).
- `memory.high`, 149 s budget: touched **1.099 GiB** — i.e. `25 MiB` past the
  limit in 149 s = **171 KiB/s**, a **34,000× slowdown**, with `76,912` `high`
  events.
- `memory.high`, 314 s budget: touched **1.107 GiB** — only `8 MiB` more in the
  extra 165 s = **51 KiB/s**, with `112,221` `high` events.

The rate is not asymptotic to a constant; it degrades. `memory.high` with
`MemorySwapMax=0` and unreclaimable anonymous memory is not a slowdown, it is a
**non-termination**. The process sits in kernel state `D`, wchan
`mem_cgroup_handle_over_high`.

**The hypothesis under test — "a silent stretch may be worse than a clean kill" —
is confirmed, and understated.** The stretch is not 3.4×; past the limit it is
unbounded.

---

## 3. The page-cache / memmap case — the realistic one

Every node in this program memmaps multi-GiB arrays, and `memory.high` charges
page cache. Workload: 3 sequential strided passes over an 8 GiB file on
`gsv:/data` (NVMe, Samsung 9100 PRO), with a per-file
`posix_fadvise(DONTNEED)` before pass 1 so every configuration starts cold. The
host has 123 GB RAM, so without a cgroup limit the file stays entirely cached
after pass 1 — which is exactly why a limit hurts here.

| limit (÷ 8 GiB working set) | pass 1 (cold) | pass 2 | pass 3 | warm-pass stretch | kills |
| --- | --- | --- | --- | --- | --- |
| unlimited | 1.178 s | 0.017 s | 0.016 s | 1× | — |
| `high` 16 GiB (2.0×) | 1.547 s | 0.017 s | 0.017 s | **1×** | 0 |
| `high` 8 GiB (1.0×) | 1.546 s | 2.614 s | 0.663 s | 39–154× | 0 |
| `high` 4 GiB (0.5×) | 1.733 s | 2.657 s | 2.718 s | 156–160× | 0 |
| `high` 2 GiB (0.25×) | 2.175 s | 3.175 s | 2.869 s | **169–187×** | 0 |
| `max` 16 GiB (2.0×) | 1.214 s | 0.017 s | 0.017 s | 1× | 0 |
| `max` 8 GiB (1.0×) | 1.746 s | 2.480 s | 0.212 s | 12–146× | 0 |
| `max` 4 GiB (0.5×) | 2.224 s | 2.710 s | 2.932 s | 159–172× | 0 |
| `max` 2 GiB (0.25×) | 2.560 s | 2.834 s | 2.877 s | **167–169×** | **0** |

Three things follow.

1. **The memmap penalty is far larger than the `5.5×` review-0248-01 §E.5
   recorded** — up to `187×` on a warm re-read — because the penalty is not a
   property of the limit, it is `RAM-speed / disk-speed` once the cgroup evicts
   what the host would have kept.
2. **`memory.high` is not better than `memory.max` here; it is marginally
   worse** (187× vs 167× at the same 0.25× limit). The switch buys nothing for
   the case that motivated it.
3. **The penalty is entirely avoidable by sizing.** At a limit ≥ 2× the
   working set the cost is zero and the `high` counter stays at 0. The bound
   that hurts is a bound sized against *anonymous* budget while charging *cache*
   — which is the composition problem the commit correctly identifies and then
   solves with the wrong instrument.

---

## 4. Timing-derived checks: 8 of 21 registered parameters, and they fail *wrong*

The canonical registry is `basemap/round0247_registry.py` (`_PARAMETERS`, 21
entries, pinned at `REGISTERED_REGISTRY_SHA256 =
2f61d1ed…ffe020`); on-disk at
`gsv:~/code/latent-basemap-run/basemap/round0247_registry.py`. `truthcos_0247`
is not a registry entry — it is a queue node whose measured
`spacing_over_the_registered_ceiling = 0.9064854928339865` is scored against
registry entry `r0246_max_poll_spacing_s`.

**8 of 21 are timing-derived** (criterion computed from a wall-clock
measurement), plus 3 more whose registered *value* was derived from a timing
measurement but whose criterion is a count — **11 of 21** on the wider reading.

Strictly at risk:

1. `r0246_max_poll_spacing_s` — `2.5109531834854018` s
2. `min_enforcement_polls` — `2.0`, but the binding term is `ceil(stage_wall / spacing_ceiling) + 1`
3. `watchdog_max_observation_gap_s` — `2.5109531834854018` s
4. `watchdog_max_mean_observation_gap_s` — `0.5` s
5. `min_thread_sample_coverage` — `0.50` floor
6. `coverage_gate_min_expected_samples` — `20.0` (gate *applicability*)
7. `min_binding_slope_bytes_per_s` — `11,767,996,416` B/s
8. `slope_control_min_bytes_per_s` — `11,767,996,416` B/s

Wider set: `sampler_poll_chunk_draws`, `watchdog_sample_interval_s`,
`watchdog_max_consecutive_sample_failures`.

I then measured what the throttle actually does to them, by reproducing the
`round0246_guard` shape — a work loop that reads the cooperative abort flag
between units of work, plus a 0.25 s watchdog sampling thread — inside a
`MemoryHigh=1 GiB` scope:

| quantity | unlimited | under throttle | registered ceiling | ratio |
| --- | --- | --- | --- | --- |
| max abort-read gap | 0.0019 s | **95.803 s** | 2.5110 s | **38.15×** |
| max watchdog thread gap | 0.359 s | **95.837 s** | 2.5110 s | **38.17×** |
| mean watchdog gap | 0.359 s | **37.898 s** | 0.5 s | **75.8×** |
| watchdog samples in the window | — | **4 in 151 s** (604 expected) | coverage ≥ 0.50 | **0.0066** |

So `truthcos_0247`'s `0.906` does not drift toward 1.0 — it goes to **38**. And
the corruption is worse than "a number moves": **the watchdog thread stalls with
the work loop.** The allocating thread holds the GIL through
`mem_cgroup_handle_over_high`, so the *whole process* freezes, including the
thread whose entire job is to prove the process is not frozen. Every
watchdog-derived parameter is measuring the throttle, not the workload.

The practical consequence is a **misattributed failure**: the node dies with a
poll-spacing breach — "went blind to the abort flag for 95 s" — when the true
cause is a kernel memory throttle that nothing in the receipt records, because
nothing reads `memory.events`.

---

## 5. A 10 h node under throttle, against the 12.0 GPU-hour cap

The 100M rung's cap is **12.0 h** (`latent-labs/guides/plan-minilm-100m-v2.md`,
owner-raised 2026-08-10 from 9.0). The cap is enforced in
`rounds/runner.py:1226` — **between nodes only**:

```python
if gpu_required and gpu_wall >= cap_s:
    verdict, stop_reason = "budget-exceeded", (...)
    break
```

There is no in-node cap check. So an in-flight node is never cut off by the cap,
at any duration. What bounds a node instead is the soft deadline,
`max(2.0 * p90_wall_s, 900 s)`, then `COOPERATIVE_GRACE_SECONDS = 900`, then
escalation *only if the tree can be proven GPU-free*.

For a 10 h training node (`p90_wall_s = 36,000`):

| | wall | vs the 12.0 h cap |
| --- | --- | --- |
| healthy | 10 h | inside |
| review-0249's 3.4× stretch | 34 h | **2.8× the cap** |
| soft deadline (2× p90) | **20 h** | cap already breached by 8 h before the runner writes the abort flag |
| + cooperative grace | 20.25 h | first moment escalation is even considered |
| escalation outcome | **refused** — a training node cannot be proven GPU-free | node marked `STALLED`, deliberately not signalled |
| measured throttle (§2) | **never completes** | unbounded |

And the abort flag does not help: a node frozen in `mem_cgroup_handle_over_high`
cannot read it (§4 — 95 s between flag reads under a 1 GiB limit; longer as the
penalty grows). So the terminal state under `memory.high` is a node that holds
the flock GPU lease and the card **indefinitely**, that the runner is forbidden
by its own signal-safety rules to kill, and that only a human can clear.

Under `memory.max` the same runaway dies in **0.25 s**, loudly, with
`oom_kill = 1` in `memory.events` — at the cost the commit correctly fears: an
OOM kill of a live CUDA context is what wedged this box twice. **I could not
test that cost** (no GPU available this session), so it stands as the commit
wrote it.

Both failure modes therefore need human intervention. The difference is that the
`memory.max` failure costs a reboot and the `memory.high` failure costs a reboot
*plus* an unbounded number of leased GPU-hours before anyone notices.

---

## 6. The root-scope default: privilege, and the fallback path

All measured, not reasoned.

**Privilege exists and is non-interactive.** `/etc/sudoers.d/enjalot-nopasswd`
grants `enjalot ALL=(ALL) NOPASSWD:ALL`; `sudo -n true` returns 0. A root scope
places correctly:

- node lands in `/system.slice/roundrun-<round>-<node>-<pid>.scope` with
  `memory.high` set and `memory.swap.max = 0`;
- node runs as **uid 1000** with **cwd preserved**;
- **the node's whole `child_environment` survives** the `--setenv` path —
  `ROUNDRUN_ABORT_FLAG`, `ROUNDRUN_SOFT_DEADLINE_S`, `HF_HOME`,
  `CUDA_VISIBLE_DEVICES` all present, despite sudo's `env_reset`. (Worth
  checking, because losing `ROUNDRUN_ABORT_FLAG` would silently void the whole
  cooperative-abort contract. It does not.)
- `Defaults use_pty` does **not** allocate a pty when stdout is a file:
  `isatty() == False`, and node logs contain no `\r\n`.

**Root-scope really is unraisable.** From inside the scope,
`echo max > memory.high` → `Permission denied`. The commit's §E.6 claim holds.

**The escalation path still works under root-scope.** The tree is
`runner → sudo(uid 1000) → node(uid 1000)`, one shared process group, all
signalable by the unprivileged runner; `SIGTERM` reaped it with **0 survivors**.
Root-scope does not break `stop_proven_gpu_free_group`.

**The fallback path, tested with a denying `sudo` shim:**

| case | measured outcome |
| --- | --- |
| `required: true`, sudo denies | `EvidenceError`, node does not run — **fails closed as documented**. But **no receipt is written**: `atomic_write_json` of `<node>.external-memory-limit.json` is after the `raise`, so the refusal leaves no durable artifact. |
| `required` absent, sudo denies | Node runs with `memory.high = max`, `memory.max = max`, `memory.swap.max = max` — **no bound at all** — and the receipt says `applied: false` with `reason: "root-scope requested and sudo -n is unavailable"`. |

So the specific worry — *a receipt claiming a bound that was never enforced* —
**does not materialise on this path.** The receipt is honest about not applying.

Two real defects remain:

- **Unhandled `FileNotFoundError`.** `external_memory_limit_available()` calls
  `subprocess.run(["sudo", "-n", "true"])` without a guard. If `sudo` is absent
  from the runner's `PATH` (as opposed to denying), `run_node` dies with a bare
  `FileNotFoundError: 'sudo'` — **both** designed branches become unreachable:
  no `EvidenceError` message for `required`, and no graceful `applied: false`
  for optional. `shutil.which("systemd-run")` is guarded; `sudo` is not.
- **The receipt is a statement of intent, not a measurement.**
  `external_evidence["applied"] = True` is set *before* the node is launched,
  and nothing ever reads back the node's real cgroup. It happened to be true in
  every case I ran, but the program has no evidence that it was.

---

## 7. The change that makes this mergeable

The decisive measurement is this one. A root-scope node livelocked at
`memory.current = 1.146 GiB` against a 1 GiB `memory.high`, wchan
`mem_cgroup_handle_over_high`, 6,038 `high` events in 45 s. The node itself got
`Permission denied` writing its own limit. Then, from the parent:

```
sudo -n sh -c 'echo max > /sys/fs/cgroup/system.slice/<unit>.scope/memory.high'
```

**The node completed its remaining 1.9 GiB in 0.565 s.**

That is the piece `f87bc0a` is missing. Under root-scope the runner — and only
the runner — can *release* a throttle. It does not have to choose between
killing a CUDA holder and waiting forever. So:

1. **Keep `MemoryHigh`, keep `MemorySwapMax=0`, keep `root-scope` as default.**
   All three are right. Do **not** add a `MemoryMax` ceiling above the `high`
   floor: measured, `MemoryHigh=1 GiB` + `MemoryMax=1.5 GiB` against a 4 GiB
   workload **never reached the ceiling in 180 s** — the throttle prevents the
   process from ever growing into its own kill bound. A ceiling is not a
   timeliness mechanism.

2. **Add a throttle detector to the runner's supervision loop.** Record the
   node's cgroup at launch, and poll `<cgroup>/memory.events` on the existing
   1 s tick. The counters are readable and unambiguous — 0 when healthy (limit
   ≥ 2× working set, §3), tens of thousands within seconds when throttled.

3. **On a nonzero `high` delta, release then abort, in that order:**
   `sudo -n` write `max` to the node's `memory.high` (0.565 s to unfreeze),
   *then* write the cooperative abort flag. Only a released node can read the
   flag and unwind its own CUDA context. This turns the failure into the one
   shape this program already knows how to handle.

4. **Attribute the failure correctly.** Put `throttled: true`,
   `high_events`, `pgscan`/`pgsteal`, and the release timestamp into the node's
   receipt, and have the result state "the kernel throttled this node" rather
   than letting `round0246_guard` report a 38× poll-spacing breach for a cause
   that has nothing to do with poll spacing. Without this, the first production
   throttle will be diagnosed as a safety-guard failure and the guard will be
   loosened to fix it — the worst possible outcome.

5. **Make the receipt a measurement.** After launch, read the node's
   `/proc/<pid>/cgroup` and its `memory.high` / `memory.swap.max`, and record
   the values actually in force. Set `applied: true` from that read-back, not
   from the intention.

6. **Two small fixes:** wrap the `sudo -n` probe in
   `try/except (FileNotFoundError, OSError)` (and/or `shutil.which("sudo")`), so
   a missing `sudo` degrades the way a denying `sudo` already does; and write the
   `external-memory-limit.json` receipt *before* raising `EvidenceError` on a
   `required` limit, so the refusal leaves a durable artifact.

7. **Size the limit against the composition, not the anonymous budget.** §3
   shows the cost is zero at ≥ 2× the *resident working set* including page
   cache, and 160–190× below 0.5×. Any node that streams a 20 GiB memmap needs
   its limit sized above that memmap's hot set, or it will pay disk latency on
   every epoch while the host has 118 GB free.

---

## 8. What I could not measure

- **The OOM-kill-a-CUDA-holder cost.** R0251 held the GPU for this entire
  session; no GPU work was run. The claim that an OOM kill of a live CUDA
  context wedges the box into a UVM deadlock is taken from the commit's history
  (two reboots), not reproduced here. It is the single input that most favours
  `memory.high`, and it remains untested.
- **Whether a real training node's allocation pattern livelocks as hard as the
  synthetic one.** My probe allocates monotonically; a trainer that frees
  between steps has reclaimable anonymous memory and would sit somewhere on the
  curve rather than at its end. The `3.4×` from review-0249 is consistent with
  that regime. But the regime the bound exists to catch — a genuine runaway that
  does not free — is the non-terminating one.
- **Behaviour when the memory controller is not delegated to the target slice.**
  On this box it is enabled everywhere (`cgroup.controllers` includes `memory` at
  every level tested), so I could not produce a scope that is created
  successfully but silently carries no `memory.high`. That is the one path where
  the receipt could genuinely claim an unenforced bound, and item 5 above closes
  it regardless.
