"""Embedding Push (plan-embedding-push-20261126.md + Launch Amendments): settings freeze, GPU lease,
ledger, write guard, limits, watchdog, and runtime patches of the Plato / local-surgery helpers.

Earlier campaign modules are imported and never modified; earlier output folders are read-only.
Every writer/lease name the imported helpers use is re-pointed (runtime attribute patch only) at
this campaign's versions, so nothing writes into an earlier folder or books GPU time elsewhere.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

EP_ROOT = Path("/data2/latent-basemap-research/embedding-push-20261126")
TMPDIR = EP_ROOT / "tmp"
TMPDIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMPDIR)
os.environ.setdefault("HF_HOME", "/data/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
CPU_THREADS = 8
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import plato_settings as ps  # noqa: E402
from experiments.plato_20261126.plato_settings import (  # noqa: E402
    SettingsMismatchError,
    _active_other_leases,
    _atomic_write_bytes,
    _basemap_lease_probe_and_hold,
    _canonical_json_bytes,
    _pid_alive,
    _sha256_bytes,
    diff_settings_dicts,
    get_gpu_free_gib,
)

SETTINGS = EP_ROOT / "frozen-settings.json"
LEDGER = EP_ROOT / "ledger.jsonl"
CHANGES = EP_ROOT / "settings-changes.jsonl"
COORD = Path("/home/enjalot/code/latent-labs/coordination/gpu-embedding-push-20261126.json")
START_FILE = EP_ROOT / "start.json"
GPU_CAP_GIB = 26.0
GPU_BUDGET_H = 8.0
CPU_BUDGET_H = 50.0
WALL_LIMIT_H = 11.0
DISK_CAP_GIB = 45.0
HF_CACHE_CAP_GIB = 2.5
LEASE_WAIT_S = 5.0 * 3600  # fail-closed: a longer wait is a hard error, never a bypass
OTHER_CAMPAIGN = ("/home/enjalot/code/latent-basemap/experiments/midlayer_bridge_20261126/",
                  "/data2/latent-basemap-research/midlayer-bridge-20261126/")
READ_ONLY_ROOTS = (
    "/data2/latent-basemap-research/plato-20261126",  # every plato-20261126* folder (prefix match)
    "/data2/latent-basemap-research/ruler-20261109/",
    "/data2/latent-basemap-research/local-surgery-20261123/",
    "/data2/monet/",
    "/data/embeddings/",
    "/data/chunks/",
    "/data2/hunt-lab/",
) + OTHER_CAMPAIGN


def log(tag: str, *args: Any) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), f"[{tag}]", *args, flush=True)


def assert_writable(path: Path | str) -> Path:
    p = Path(path).resolve()
    s = str(p)
    for ro in READ_ONLY_ROOTS:
        if s.startswith(ro) or s + "/" == ro:
            raise RuntimeError(f"HARD STOP: refusing to write under read-only root {ro}: {p}")
    if not (s.startswith(str(EP_ROOT) + "/") or s == str(EP_ROOT)):
        raise RuntimeError(f"HARD STOP: this campaign writes only under {EP_ROOT}: {p}")
    return p


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------
def write_settings(doc: dict[str, Any], reason: str) -> str:
    """Write the freeze (canonical bytes + .sha256 sidecar); print a structured diff against the
    previous freeze (or 'none' for the first); archive every freeze by its hash."""
    EP_ROOT.mkdir(parents=True, exist_ok=True)
    if SETTINGS.exists():
        prev, prev_sha = load_settings(log_it=False)
    else:
        prev, prev_sha = {}, "none"
    diffs = [r for r in diff_settings_dicts(prev, doc) if r["status"] != "unchanged"]
    print(f"[ep_settings] diff vs {prev_sha[:12]}: {len(diffs)} leaf keys", flush=True)
    for row in diffs:
        print(f"  [{row['status']:7s}] {row['key']}: {row['old']!r} -> {row['new']!r}", flush=True)
    raw = _canonical_json_bytes(doc)
    sha = _sha256_bytes(raw)
    if SETTINGS.exists():
        prev_raw = SETTINGS.read_bytes()
        _atomic_write_bytes(EP_ROOT / "settings-archive" / f"frozen-settings.{_sha256_bytes(prev_raw)}.json", prev_raw)
    _atomic_write_bytes(SETTINGS, raw)
    _atomic_write_bytes(EP_ROOT / "frozen-settings.json.sha256", f"{sha}  frozen-settings.json\n".encode())
    _atomic_write_bytes(EP_ROOT / "settings-archive" / f"frozen-settings.{sha}.json", raw)
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "old_sha256": prev_sha, "new_sha256": sha,
           "changes": {r["key"]: [r["old"], r["new"]] for r in diffs} if prev else "initial freeze", "reason": reason}
    with open(CHANGES, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"[ep_settings] wrote {SETTINGS} sha256={sha}", flush=True)
    return sha


def load_settings(log_it: bool = True) -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(SETTINGS)
    if doc.get("campaign") != "embedding-push-20261126":
        raise SettingsMismatchError("frozen-settings.json is not this campaign's")
    if log_it:
        print(f"[ep_settings] running under settings sha256={sha}", flush=True)
    return doc, sha


def settings_by_sha(sha: str) -> dict[str, Any]:
    cur, cur_sha = load_settings(log_it=False)
    if cur_sha == sha:
        return cur
    p = EP_ROOT / "settings-archive" / f"frozen-settings.{sha}.json"
    raw = p.read_bytes()
    if _sha256_bytes(raw) != sha:
        raise SettingsMismatchError(f"archived settings {p} content hash mismatch")
    return json.loads(raw)


def assert_constants(settings: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    ps.assert_settings_constants(settings, expected, context=context)
    print(f"[ep_settings] {context}: {len(expected)} code constants match the freeze: "
          + json.dumps(expected, default=str)[:4000], flush=True)


def write_result(path: Path, payload: dict[str, Any], settings: dict[str, Any], sha: str) -> None:
    assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ps.write_json_result(Path(path), payload, settings, sha)


def read_result(path: Path, sha: str | None = None) -> dict[str, Any]:
    """Load a result JSON and verify it against the freeze it names (current or archived)."""
    doc = json.loads(Path(path).read_text())
    s = doc.get("settings_sha256")
    if s is None:
        raise SettingsMismatchError(f"{path}: no settings_sha256")
    if sha is not None and s != sha:
        raise SettingsMismatchError(f"{path}: ran under {s}, expected {sha}")
    ps.verify_result_settings(doc, settings_by_sha(s), s, context=str(path))
    return doc


def save_npy(path: Path, arr: np.ndarray) -> None:
    assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def save_npz(path: Path, **arrays: Any) -> None:
    assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------------------------
def start_epoch() -> float:
    return float(json.loads(START_FILE.read_text())["start_epoch"])


def check_kernel_journal() -> None:
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(start_epoch()))
    out = subprocess.run(["journalctl", "-k", "--utc", "--since", since, "--no-pager", "-q"],
                         capture_output=True, text=True, timeout=20)
    for line in out.stdout.splitlines():
        low = line.lower()
        if "nvidia_uvm" in low or "soft lockup" in low or "general protection" in low:
            raise RuntimeError(f"HARD STOP: kernel alert: {line}")


def dir_size_gib(p: Path) -> float:
    if not p.exists():
        return 0.0
    out = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True, timeout=300)
    return int(out.stdout.split()[0]) / 1024 ** 3


def check_disk() -> dict[str, float]:
    st = ps.check_disk_headroom(min_data2_gib=150.0, min_data_gib=100.0)
    used = dir_size_gib(EP_ROOT)
    if used > DISK_CAP_GIB:
        raise RuntimeError(f"HARD STOP: campaign directory {used:.2f} GiB > {DISK_CAP_GIB} GiB")
    st["ep_dir_gib"] = round(used, 3)
    return st


def wall_h() -> float:
    return (time.time() - start_epoch()) / 3600.0


def check_wall(limit_h: float = WALL_LIMIT_H) -> float:
    el = wall_h()
    if el > limit_h:
        raise RuntimeError(f"HARD STOP: wall clock {el:.2f} h > {limit_h} h")
    return el


def parse_systemd_duration(s: str) -> float:
    import re
    tot = 0.0
    for val, unit in re.findall(r"([\d.]+)\s*(h|min|ms|us|s)\b", s):
        tot += {"h": 3600.0, "min": 60.0, "s": 1.0, "ms": 1e-3, "us": 1e-6}[unit] * float(val)
    return tot


def cpu_used_h() -> float:
    """CPU core-hours of finished campaign systemd units (journal 'Consumed ... CPU time'),
    plus the running ones (systemctl CPUUsageNSec)."""
    import re
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(start_epoch()))
    out = subprocess.run(["journalctl", "--user", "--utc", "--since", since, "--no-pager", "-q", "-o", "cat"],
                         capture_output=True, text=True, timeout=30)
    tot = 0.0
    for line in out.stdout.splitlines():
        if "ep-" not in line or "Consumed" not in line:
            continue
        m = re.search(r"(ep-[\w.-]+?)\.service.*Consumed (.*?) CPU time", line)
        if m:
            tot += parse_systemd_duration(m.group(2))
    return tot / 3600.0


def check_cpu_budget() -> float:
    used = cpu_used_h()
    if used >= CPU_BUDGET_H:
        raise RuntimeError(f"HARD STOP: CPU core-hours used {used:.2f} >= {CPU_BUDGET_H}")
    return used


def check_hf_cache() -> float:
    tot = 0.0
    for name in ("models--facebook--dinov2-base", "models--openai--clip-vit-large-patch14"):
        tot += dir_size_gib(Path("/data/hf/hub") / name)
    if tot > HF_CACHE_CAP_GIB:
        raise RuntimeError(f"HARD STOP: model cache for this campaign {tot:.2f} GiB > {HF_CACHE_CAP_GIB}")
    return tot


def check_all(context: str = "") -> None:
    check_wall(); check_kernel_journal(); ps.check_kernel_alerts(); check_disk(); check_cpu_budget()


def gpu_used_h() -> float:
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in LEDGER.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("accounting") == "lease":
                tot += float(rec.get("gpu_h", 0.0))
    return tot


def ledger(rec: dict[str, Any]) -> None:
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
    EP_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


# ---------------------------------------------------------------------------------------------
# GPU lease (fail-closed wait; heartbeat while waiting; handshake against a simultaneous claim)
# ---------------------------------------------------------------------------------------------
_LEASE_DEPTH = 0
_WATCHDOG: dict[str, Any] = {}


def _write_coord(current: list[dict[str, Any]], notes: str) -> None:
    doc = {"agent": "embedding-push-20261126", "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "current": current, "pending": [], "requests": [], "responses": [], "notes": notes}
    _atomic_write_bytes(COORD, (json.dumps(doc, indent=2) + "\n").encode())


def _others() -> list[dict[str, Any]]:
    return _active_other_leases(COORD)


def _arm_watchdog(job_id: str, timeout_s: float | None) -> None:
    """Job timeout counted from lease acquisition (lease waits never count): SIGTERM self, then
    SIGKILL 120 s later."""
    if not timeout_s:
        return

    def fire():
        log("watchdog", f"HARD STOP: {job_id} exceeded its timeout {timeout_s:.0f}s after lease acquisition; terminating")
        ledger({"step": f"watchdog:{job_id}", "accounting": "incident", "notes": f"timeout {timeout_s:.0f}s after lease"})
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(120)
        os.kill(os.getpid(), signal.SIGKILL)

    t = threading.Timer(float(timeout_s), fire)
    t.daemon = True
    t.start()
    _WATCHDOG[job_id] = t


@contextlib.contextmanager
def gpu_lease(job_id: str, desc: str = "", vram_gb: int = 20, *, timeout_s: float = LEASE_WAIT_S,
              job_timeout_s: float | None = None, need_free_gib: float | None = None, poll_s: float = 15.0,
              **_ignored: Any) -> Iterator[dict[str, Any]]:
    """Fail-closed lease. Waits while any other coordination file lists a live job, while the
    basemap controller lock is held, or while the card has less free memory than this job needs
    (vram_gb + 1 GiB unless given). Logs a heartbeat line every 5 minutes while waiting. After
    writing its claim it re-reads every other file once more (two agents claiming in the same
    poll back off with jitter). Hard stops: kernel alerts, disk floors, wall clock, GPU budget,
    < 1 GiB free after acquisition. 26 GiB per-process cap. Re-entrant within a process."""
    global _LEASE_DEPTH
    if _LEASE_DEPTH > 0:
        yield {"job_id": job_id, "nested": True}
        return
    check_kernel_journal(); ps.check_kernel_alerts(); check_disk(); check_wall()
    used = gpu_used_h()
    if used >= GPU_BUDGET_H:
        raise RuntimeError(f"HARD STOP: GPU stage-hours used {used:.3f} >= {GPU_BUDGET_H} ({job_id})")
    profile = "saturating" if vram_gb > 20 else ("moderate" if vram_gb >= 6 else "light")
    need = float(need_free_gib if need_free_gib is not None else min(vram_gb + 1.0, 27.0))
    deadline = time.monotonic() + timeout_s
    t_wait = time.monotonic()
    last_hb = 0.0
    basemap_fd = None
    import fcntl
    own_fd = os.open(str(EP_ROOT / "gpu.lock"), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    have_own = False
    while True:
        reason = None
        if not have_own:
            try:
                fcntl.flock(own_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                have_own = True
            except BlockingIOError:
                reason = "another job of this campaign holds the GPU (one GPU job at a time)"
        others = _others() if reason is None else []
        if reason is None and others:
            reason = f"other campaign job(s) active: {[(o.get('agent'), o.get('job_id')) for o in others]}"
        if reason is None:
            free = get_gpu_free_gib()
            if free < need:
                reason = f"GPU free {free:.1f} GiB < needed {need:.1f} GiB"
        if reason is None:
            try:
                basemap_fd = _basemap_lease_probe_and_hold()
            except (BlockingIOError, PermissionError) as exc:
                reason = f"basemap controller lock held: {exc}"
        if reason is None:
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _write_coord([{"job_id": job_id, "desc": desc, "gpu_profile": profile, "vram_gb": int(vram_gb),
                           "pid": os.getpid(), "started": now, "eta": now, "preemptible": False}], f"active: {job_id}")
            time.sleep(3.0)
            late = _others()
            if not late:
                break
            _write_coord([], f"backed off: simultaneous claim by {[(o.get('agent'), o.get('job_id')) for o in late]}")
            if basemap_fd is not None:
                os.close(basemap_fd); basemap_fd = None
            reason = "simultaneous claim; backing off"
            time.sleep(random.uniform(5, 30))
        if time.monotonic() >= deadline:
            raise RuntimeError(f"HARD STOP: GPU lease wait exceeded {timeout_s:.0f}s for {job_id!r} ({reason})")
        if time.monotonic() - last_hb >= 300:
            log("lease", f"waiting for the GPU ({job_id}): {reason}; waited {(time.monotonic() - t_wait) / 60:.1f} min "
                         "(not counted toward the job timeout or the silence rule)")
            last_hb = time.monotonic()
        time.sleep(poll_s)
    waited = time.monotonic() - t_wait
    if waited > 60:
        ledger({"step": f"lease-wait:{job_id}", "accounting": "lease_wait", "wait_h": round(waited / 3600, 4)})
    try:
        free = get_gpu_free_gib()
        if free < 1.0:
            raise RuntimeError(f"HARD STOP: GPU free memory {free:.2f} GiB < 1.0 GiB while allocating ({job_id})")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("HARD STOP: CUDA unavailable inside a GPU lease (no CPU fallback)")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP_GIB * 1024 ** 3 / total))
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except BaseException:
        _write_coord([], f"released (failed start): {job_id}")
        if basemap_fd is not None:
            os.close(basemap_fd)
        os.close(own_fd)
        raise
    log("lease", f"acquired {job_id} after {waited / 60:.1f} min wait; GPU free {free:.1f} GiB")
    _arm_watchdog(job_id, job_timeout_s)
    t0 = time.monotonic()
    _LEASE_DEPTH += 1
    try:
        yield {"job_id": job_id, "gpu_free_gib": free, "waited_s": waited}
    finally:
        _LEASE_DEPTH -= 1
        w = _WATCHDOG.pop(job_id, None)
        if w is not None:
            w.cancel()
        try:
            _write_coord([], f"released: {job_id}")
        finally:
            if basemap_fd is not None:
                os.close(basemap_fd)
            os.close(own_fd)
            peak = float(torch.cuda.max_memory_allocated() / 1024 ** 3)
            torch.cuda.empty_cache()
            ledger({"step": f"lease:{job_id}", "accounting": "lease", "lease_wait_s": round(waited, 1),
                    "gpu_h": round((time.monotonic() - t0) / 3600.0, 6), "peak_vram_gb": round(peak, 3),
                    "notes": "wall time lease held; in-process torch peak (subprocess VRAM not counted)"})


def heartbeat(job_id: str = "") -> None:
    if COORD.exists():
        doc = json.loads(COORD.read_text())
        if doc.get("current"):
            doc["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _atomic_write_bytes(COORD, (json.dumps(doc, indent=2) + "\n").encode())


def gpu_free_guard(context: str) -> None:
    free = get_gpu_free_gib()
    if free < 1.0:
        raise RuntimeError(f"HARD STOP: GPU free memory {free:.2f} GiB < 1.0 GiB ({context})")


# ---------------------------------------------------------------------------------------------
# Runtime patches of earlier helpers (attribute patch only; files unchanged)
# ---------------------------------------------------------------------------------------------
class _LeaseAdapter:
    def __init__(self, tag: str, vram_gb: int = 22):
        self._cm = gpu_lease(f"ep-surg-{tag}", f"surgery {tag}", vram_gb=vram_gb)
        self._cm.__enter__()

    def release(self) -> None:
        self._cm.__exit__(None, None, None)


def patch_earlier() -> None:
    from experiments.plato_20261126 import p1_docking, r2_common, r3_common
    for m in (p1_docking,):
        m.gpu_lease = gpu_lease
        if hasattr(m, "append_ledger"):
            m.append_ledger = lambda *a, **kw: None
        if hasattr(m, "_record_ledger"):
            m._record_ledger = lambda *a, **kw: None
    ps.gpu_lease = gpu_lease
    ps.append_ledger = lambda *a, **kw: None
    for mod in (r2_common, r3_common):
        mod.assert_writable = assert_writable
        mod.write_result = write_result
        mod.ledger = ledger
        mod.gpu_lease = gpu_lease
        mod.check_wall = check_wall
        mod.check_kernel_journal = check_kernel_journal
        mod.check_all = check_all
        if hasattr(mod, "save_npz"):
            mod.save_npz = save_npz
    # local-surgery helpers: lease and ledger names they import
    from experiments.local_surgery_20261123 import common, r2_b3_placement, r3_c3_undersupply, r3_c4_whole_recipe, r4_core, surgery_core
    for m in (common, surgery_core, r2_b3_placement, r3_c3_undersupply, r3_c4_whole_recipe, r4_core):
        if hasattr(m, "lease"):
            m.lease = lambda tag="surg", **kw: _LeaseAdapter(str(tag))
        if hasattr(m, "log_ledger"):
            m.log_ledger = lambda *a, **kw: None


def run_meta() -> dict[str, Any]:
    return {"pid": os.getpid(), "argv": sys.argv, "unit": os.environ.get("EP_UNIT", ""), "host": os.uname().nodename}
