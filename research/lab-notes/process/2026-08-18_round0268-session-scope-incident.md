# 2026-08-18 — R0268 flagship: two GPU-run deaths → root cause = systemd session-scope reaping

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/runs/round-0268/` (queue, logs, salvage, systemd log),
`gsv:~/code/latent-labs/basemap-100m/round-0268-2026-08-17.md` (round file)
**Round:** basemap-100m R0268 (100M ×2 host-int8 flagship, n=3), release R8 `d3ac5c4`

## Summary

The 100M flagship's seed42 train died **twice** to an external `SIGINT` (returncode -2,
`KeyboardInterrupt`), costing 25.6 GPU-h with **zero science/evidence corruption**. Root cause was
**not** a memory/OOM/science fault and **not** a ~24h harness lifetime: it was **systemd
session-scope reaping**. Fixed by relaunching under `systemd-run --user` (a transient service in the
`Linger=yes` `user@1000.service` manager), whose cgroup is independent of any login session.

## Timeline

- **08-17 14:08Z** seed42 attempt-1 launched via a Claude `run_in_background` task. Trained the full
  ×2 dose cleanly (log 13:56:12: horizon 8,327,508 / executed 8,327,508 / **succeeded 8,327,508**,
  AMP-skips 0, nonfinite 0/0). `model.pt` saved + made immutable.
- **08-18 13:57:42Z** attempt-1 SIGINT-killed during the post-training 100M transform (23.83h).
- Salvage proposed → **found infeasible** at receipt-scoping: the train receipt needs in-memory
  telemetry (`fneg_telemetry`, treatment-`closure` verdict + planted-defect controls,
  `memory_watchdog`, `memory` peaks, poll `coverage`, full `train_accounting`) that died with the
  process and is neither in `model.pt` nor the log. Panel `_authenticate_100m_map` requires
  `all(train_checks.values())`. Reconstructing = fabricating evidence → **RETRAIN** (falsification
  line held). A salvage-transform DID confirm the recipe is healthy: seed-1 tripwire PREVIEW
  collapse **1.0139** (≈ the 50M rung's 1.0140), fog **0.204**, PASS — annotated NON-EVIDENCE.
- **14:11Z** retrain relaunched "detached" (`setsid nohup … --retry-failed`), reparented to init
  (ppid=1). **15:59:59Z** it died AGAIN, same SIGINT, at only **1.8h** into training — and the
  ppid=1 parent was killed too. This broke the lifetime theory and forced the root-cause hunt.
- **16:11–16:14Z** root cause found; relaunched under `systemd-run --user`.

## Root cause

Claude Bash-tool processes run in **`session-2.scope`** (`/user.slice/user-1000.slice/session-2.scope`),
and `loginctl` shows **session 2 is `State: closing`**. `setsid`/`nohup` change the session id and
reparent to init but do **not** move the process to a new cgroup — the "detached" roundrun stayed
inside the closing `session-2.scope` and was signal-reaped when logind acted on it. Both deaths
correlate with PAM session/cron churn in the journal (13:58, 16:00). **cgroup membership, not ppid,
is what logind kills** — which is why detachment via setsid/nohup did not help. (Ruled out: user
crontab `*/20` map scripts have no kill code; `gsv_monitor.sh` is read-only sampling;
`workshop-rounds-runner.service` is inactive since 08-09; `external-memory-limit.json` applied=false;
no OOM in dmesg/journal; SIGINT ≠ SIGKILL.)

## Fix (in place)

Relaunch via **`systemd-run --user --unit=round0268-runner --working-directory=<run-checkout>
--setenv=CUDA_VISIBLE_DEVICES=0 --setenv=HF_HOME=/data/hf -p StandardOutput=append:<log> …
roundrun <queue> --retry-failed`**. The user has `Linger=yes`, so `user@1000.service` runs
independently of login sessions; the transient unit's cgroup is
`/user.slice/user-1000.slice/user@1000.service/app.slice/round0268-runner.service` — outside
`session-2.scope`. Survives session churn / cron / SSH logout. Monitor via `systemctl --user
is-active`, the systemd log, node logs, and nvidia-smi (never pgrep).

## Rules added (pre-flight checklist)

1. **Launch long GPU runs under a session-independent cgroup** — `systemd-run --user` (Linger=yes
   user manager), NOT `setsid`/`nohup` (which stay in the launching session's scope). Supersedes the
   earlier "detached/nohup" note. Verify the unit's cgroup is under `user@…service`, not a
   `session-*.scope`.
2. **Never edit a sealed queue INPUT after build.** The round file `round-0268-2026-08-17.md` is a
   size/digest-bound preflight input; appending an execution log to it broke the seal (preflight
   caught 2396→5878 B). Incident/execution records go in a process log + the result file, never the
   sealed round file.

## Salvage artifacts (NON-EVIDENCE)

`gsv:/data/latent-basemap/runs/round-0268/salvage/` — attempt-1's saved model, salvaged coordinates,
tripwire-preview, standalone-transform proof. Operational knowledge only; never panel inputs. The
retrained seed42 produces its own model + receipt + tripwire. See `salvage/README-NON-EVIDENCE.md`.
