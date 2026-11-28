"""Plato round 7 (plan-plato-round7-20261126.md): settings freeze, GPU lease, ledger, write guard.

Earlier modules are imported, never modified; earlier output folders are read-only. `r5_common` is
imported first (it re-patches rounds 1-4); this module then re-patches every writer/lease of rounds
1-5 (including r5_common's own module globals, which r5_r1 uses through `R.`) to the round-7
versions (runtime attribute patch only), so no earlier helper can write into an earlier round's
folder or book GPU time against an earlier round's ledger.

The round-7 freeze is built by code from round 5's freeze (3559278779a0..., never amended).
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

R7_ROOT = Path("/data2/latent-basemap-research/plato-20261126-r7")
TMPDIR = R7_ROOT / "tmp"
TMPDIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMPDIR)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R5  # noqa: E402  (patches rounds 1-4 to round 5 first)
from experiments.plato_20261126 import plato_settings as ps  # noqa: E402
from experiments.plato_20261126 import r2_common as C2  # noqa: E402
from experiments.plato_20261126 import r3_common as R3  # noqa: E402
from experiments.plato_20261126 import r4_common as R4  # noqa: E402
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

R1_ROOT = C2.R1_ROOT
R3_ROOT = R3.R3_ROOT
R5_ROOT = R5.R5_ROOT
R5_SETTINGS = R5.R5_SETTINGS
R5_FINAL_SHA_PREFIX = "3559278779a0"
R7_SETTINGS = R7_ROOT / "frozen-settings.json"
R7_LEDGER = R7_ROOT / "ledger.jsonl"
R7_CHANGES = R7_ROOT / "settings-changes.jsonl"
R7_COORD = Path("/home/enjalot/code/latent-labs/coordination/gpu-plato-r7-20261126.json")
R7_START_FILE = R7_ROOT / "start.json"
GPU_CAP_GIB = 26.0
GPU_BUDGET_H = 3.0
CPU_BUDGET_H = 30.0
WALL_LIMIT_H = 5.0
DISK_CAP_GIB = 15.0
LEASE_WAIT_S = 1.5 * 3600  # fail-closed: a longer wait is a hard error, never a bypass
READ_ONLY_ROOTS = (
    "/data2/latent-basemap-research/plato-20261126/",
    "/data2/latent-basemap-research/plato-20261126-r2/",
    "/data2/latent-basemap-research/plato-20261126-r3/",
    "/data2/latent-basemap-research/plato-20261126-r4/",
    "/data2/latent-basemap-research/plato-20261126-r5/",
    "/data2/latent-basemap-research/plato-20261126-r6/",
    "/data2/latent-basemap-research/plato-20261126-captions/",
    "/data2/latent-basemap-research/ruler-20261109/",
    "/data2/latent-basemap-research/local-surgery-20261123/",
    "/data2/monet/",
    "/data/embeddings/",
    "/data/chunks/",
    "/data2/hunt-lab/",
)


def log(tag: str, *args: Any) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), f"[{tag}]", *args, flush=True)


def assert_writable(path: Path | str) -> Path:
    p = Path(path).resolve()
    s = str(p) + ("/" if p.is_dir() else "")
    for ro in READ_ONLY_ROOTS:
        if s.startswith(ro) or str(p) + "/" == ro:
            raise RuntimeError(f"HARD STOP: refusing to write under read-only root {ro}: {p}")
    if not str(p).startswith(str(R7_ROOT) + "/") and str(p) != str(R7_ROOT):
        raise RuntimeError(f"HARD STOP: round 7 writes only under {R7_ROOT}: {p}")
    return p


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------
def load_round5_final() -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R5_SETTINGS)
    if not sha.startswith(R5_FINAL_SHA_PREFIX):
        raise SettingsMismatchError(f"round 5 freeze hash {sha} does not start with {R5_FINAL_SHA_PREFIX}")
    return doc, sha


def write_r7_settings(doc: dict[str, Any], reason: str) -> str:
    R7_ROOT.mkdir(parents=True, exist_ok=True)
    if R7_SETTINGS.exists():
        prev, prev_sha = load_r7_settings(log_it=False)
        base_name = f"previous round-7 freeze {prev_sha[:12]}"
    else:
        prev, prev_sha = load_round5_final()
        base_name = f"round 5 freeze {prev_sha[:12]}"
    diffs = [r for r in diff_settings_dicts(prev, doc) if r["status"] != "unchanged"]
    print(f"[r7_settings] diff vs {base_name}: {len(diffs)} leaf keys", flush=True)
    for row in diffs:
        print(f"  [{row['status']:7s}] {row['key']}: {row['old']!r} -> {row['new']!r}", flush=True)
    raw = _canonical_json_bytes(doc)
    sha = _sha256_bytes(raw)
    if R7_SETTINGS.exists():
        prev_raw = R7_SETTINGS.read_bytes()
        _atomic_write_bytes(R7_ROOT / "settings-archive" / f"frozen-settings.{_sha256_bytes(prev_raw)}.json", prev_raw)
    _atomic_write_bytes(R7_SETTINGS, raw)
    _atomic_write_bytes(R7_ROOT / "frozen-settings.json.sha256", f"{sha}  frozen-settings.json\n".encode())
    _atomic_write_bytes(R7_ROOT / "settings-archive" / f"frozen-settings.{sha}.json", raw)
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "old_sha256": prev_sha, "new_sha256": sha,
           "base": base_name, "changes": {r["key"]: [r["old"], r["new"]] for r in diffs}, "reason": reason}
    with open(R7_CHANGES, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"[r7_settings] wrote {R7_SETTINGS} sha256={sha}", flush=True)
    return sha


def load_r7_settings(log_it: bool = True) -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R7_SETTINGS)
    if not str(doc.get("r7", {}).get("round5_settings_sha256", "")).startswith(R5_FINAL_SHA_PREFIX):
        raise SettingsMismatchError("round-7 freeze does not descend from round 5's freeze")
    if log_it:
        print(f"[r7_settings] running under round-7 settings sha256={sha}", flush=True)
    return doc, sha


def load_settings_by_sha(sha: str) -> dict[str, Any]:
    cur, cur_sha = load_r7_settings(log_it=False)
    if cur_sha == sha:
        return cur
    p = R7_ROOT / "settings-archive" / f"frozen-settings.{sha}.json"
    raw = p.read_bytes()
    if _sha256_bytes(raw) != sha:
        raise SettingsMismatchError(f"archived settings {p} content hash mismatch")
    return json.loads(raw)


def assert_constants(settings: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    ps.assert_settings_constants(settings, expected, context=context)
    print(f"[r7_settings] {context}: {len(expected)} code constants match the freeze", flush=True)


def write_result(path: Path, payload: dict[str, Any], settings: dict[str, Any], sha: str) -> None:
    assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ps.write_json_result(Path(path), payload, settings, sha)


def save_npz(path: Path, **arrays: Any) -> None:
    assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def save_npy(path: Path, arr: np.ndarray) -> None:
    assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------------------------
def start_utc() -> float:
    if not R7_START_FILE.exists():
        raise RuntimeError("round-7 start file missing")
    return float(json.loads(R7_START_FILE.read_text())["start_epoch"])


def check_kernel_journal() -> None:
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(start_utc()))
    out = subprocess.run(["journalctl", "-k", "--utc", "--since", since, "--no-pager", "-q"],
                         capture_output=True, text=True, timeout=20)
    for line in out.stdout.splitlines():
        low = line.lower()
        if "nvidia_uvm" in low or "soft lockup" in low or "general protection" in low:
            raise RuntimeError(f"HARD STOP: kernel alert: {line}")


def dir_size_gib(p: Path) -> float:
    if not p.exists():
        return 0.0
    out = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True, timeout=120)
    return int(out.stdout.split()[0]) / 1024 ** 3


def check_disk() -> dict[str, float]:
    st = ps.check_disk_headroom(min_data2_gib=150.0, min_data_gib=100.0)
    used = dir_size_gib(R7_ROOT)
    if used > DISK_CAP_GIB:
        raise RuntimeError(f"HARD STOP: round-7 directory {used:.2f} GiB > {DISK_CAP_GIB} GiB")
    st["r7_dir_gib"] = round(used, 3)
    return st


def check_wall(limit_h: float = WALL_LIMIT_H) -> float:
    el = (time.time() - start_utc()) / 3600.0
    if el > limit_h:
        raise RuntimeError(f"HARD STOP: wall clock {el:.2f} h > {limit_h} h")
    return el


def cpu_used_h() -> float:
    """CPU core-hours of finished round-7 systemd units (journal 'Consumed ... CPU time')."""
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(start_utc()))
    out = subprocess.run(["journalctl", "--user", "--utc", "--since", since, "--no-pager", "-q", "-o", "cat"],
                         capture_output=True, text=True, timeout=30)
    import re
    tot = 0.0
    for line in out.stdout.splitlines():
        if "r7-" not in line or "Consumed" not in line:
            continue
        m = re.search(r"Consumed (.*?) CPU time", line)
        if not m:
            continue
        tot += parse_systemd_duration(m.group(1))
    return tot / 3600.0


def parse_systemd_duration(s: str) -> float:
    import re
    tot = 0.0
    for val, unit in re.findall(r"([\d.]+)\s*(h|min|ms|us|s)\b", s):
        v = float(val)
        tot += {"h": 3600.0, "min": 60.0, "s": 1.0, "ms": 1e-3, "us": 1e-6}[unit] * v
    return tot


def check_cpu_budget() -> float:
    used = cpu_used_h()
    if used >= CPU_BUDGET_H:
        raise RuntimeError(f"HARD STOP: round-7 CPU core-hours used {used:.2f} >= {CPU_BUDGET_H}")
    return used


def check_all(context: str = "") -> None:
    check_wall(); check_kernel_journal(); ps.check_kernel_alerts(); check_disk(); check_cpu_budget()


def gpu_used_h() -> float:
    if not R7_LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in R7_LEDGER.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("accounting") == "lease":
                tot += float(rec.get("gpu_h", 0.0))
    return tot


def ledger(rec: dict[str, Any]) -> None:
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
    R7_ROOT.mkdir(parents=True, exist_ok=True)
    with open(R7_LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


_LEASE_DEPTH = 0


def _write_coord(current: list[dict[str, Any]], notes: str) -> None:
    doc = {"agent": "plato-r7-20261126", "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "current": current, "pending": [], "requests": [], "responses": [], "notes": notes}
    _atomic_write_bytes(R7_COORD, (json.dumps(doc, indent=2) + "\n").encode())


@contextlib.contextmanager
def gpu_lease(job_id: str, desc: str, vram_gb: int = 20, *, timeout_s: float = LEASE_WAIT_S,
              poll_s: float = 10.0, **_ignored: Any) -> Iterator[dict[str, Any]]:
    """Round 5's fail-closed lease with round 7's ledger, coordination file and 3.0 h budget.
    Waits (fail-closed, timeout = hard error) on every other coordination file and the basemap
    controller lock; checks kernel alerts, disk floors, wall clock; >= 1 GiB free GPU memory;
    26 GiB per-process cap. Re-entrant within a process."""
    global _LEASE_DEPTH
    if _LEASE_DEPTH > 0:
        yield {"job_id": job_id, "nested": True}
        return
    check_kernel_journal()
    ps.check_kernel_alerts()
    check_disk()
    check_wall()
    used = gpu_used_h()
    if used >= GPU_BUDGET_H:
        raise RuntimeError(f"HARD STOP: round-7 GPU stage-hours used {used:.3f} >= {GPU_BUDGET_H} ({job_id})")
    profile = "saturating" if vram_gb > 20 else ("moderate" if vram_gb >= 6 else "light")
    deadline = time.monotonic() + timeout_s
    basemap_fd = None
    t_wait = time.monotonic()
    while True:
        others = _active_other_leases(R7_COORD)
        if R7_COORD.exists():
            try:
                own = json.loads(R7_COORD.read_text())
                for j in own.get("current") or []:
                    if int(j.get("pid", -1)) != os.getpid() and _pid_alive(j.get("pid")):
                        others.append({"file": R7_COORD.name, "agent": "plato-r7(other pid)", **j})
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        other_vram = sum(int(j.get("vram_gb", 0)) for j in others)
        conflict = bool((profile == "saturating" and others)
                        or any(j.get("gpu_profile") == "saturating" for j in others)
                        or other_vram + vram_gb > 30)
        if not conflict:
            try:
                basemap_fd = _basemap_lease_probe_and_hold()
            except (BlockingIOError, PermissionError) as exc:
                conflict = True
                others = others + [{"agent": "basemap-run-controller", "err": str(exc)}]
        if not conflict:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPU lease timeout after {timeout_s:.0f}s for {job_id!r}; active: {others}")
        time.sleep(poll_s)
    waited = time.monotonic() - t_wait
    try:
        free = get_gpu_free_gib()
        if free < 1.0:
            raise RuntimeError(f"HARD STOP: GPU free memory {free:.2f} GiB < 1.0 GiB while allocating ({job_id})")
    except BaseException:
        if basemap_fd is not None:
            os.close(basemap_fd)
        raise
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_coord([{"job_id": job_id, "desc": desc, "gpu_profile": profile, "vram_gb": int(vram_gb),
                   "pid": os.getpid(), "started": now, "eta": now, "preemptible": True}], f"active: {job_id}")
    t0 = time.monotonic()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("HARD STOP: CUDA unavailable inside a GPU lease (no CPU fallback)")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP_GIB * 1024 ** 3 / total))
    torch.cuda.reset_peak_memory_stats()
    _LEASE_DEPTH += 1
    try:
        yield {"job_id": job_id, "gpu_free_gib": free, "waited_s": waited}
    finally:
        _LEASE_DEPTH -= 1
        try:
            _write_coord([], f"released: {job_id}")
        finally:
            if basemap_fd is not None:
                os.close(basemap_fd)
            peak = float(torch.cuda.max_memory_allocated() / 1024 ** 3)
            torch.cuda.empty_cache()
            ledger({"step": f"lease:{job_id}", "accounting": "lease", "lease_wait_s": round(waited, 1),
                    "gpu_h": round((time.monotonic() - t0) / 3600.0, 6), "peak_vram_gb": round(peak, 3),
                    "notes": "wall time lease held; in-process torch peak (subprocess VRAM not counted)"})


def heartbeat(job_id: str = "") -> None:
    if R7_COORD.exists():
        doc = json.loads(R7_COORD.read_text())
        doc["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _atomic_write_bytes(R7_COORD, (json.dumps(doc, indent=2) + "\n").encode())


def gpu_free_guard(context: str) -> None:
    free = get_gpu_free_gib()
    if free < 1.0:
        raise RuntimeError(f"HARD STOP: GPU free memory {free:.2f} GiB < 1.0 GiB ({context})")


def _patch_earlier_writers() -> None:
    """Route every round-1..5 helper that writes or leases to round 7's versions."""
    for mod in (C2, R3, R4, R5):
        mod.assert_writable = assert_writable
        mod.write_result = write_result
        mod.ledger = ledger
        mod.gpu_lease = gpu_lease
        mod.gpu_free_guard = gpu_free_guard
        mod.check_wall = check_wall
        mod.check_kernel_journal = check_kernel_journal
        mod.check_all = check_all
        if hasattr(mod, "save_npz"):
            mod.save_npz = save_npz
    R5.save_npy = save_npy
    R5.heartbeat = heartbeat
    R5.log = log
    R4.log = log
    C2.redirect_round1_leases()
    from experiments.plato_20261126 import p1_docking, p2_scale_horizon, p5_pre_linear_ceiling
    for m in (p1_docking, p2_scale_horizon, p5_pre_linear_ceiling):
        if hasattr(m, "gpu_lease"):
            m.gpu_lease = gpu_lease
        if hasattr(m, "append_ledger"):
            m.append_ledger = lambda *a, **kw: None
    ps.gpu_lease = gpu_lease
    for name in ("r4_l1", "r4_q2", "r3_u3", "r3_v1", "r3_map19", "r5_r1"):
        m = sys.modules.get(f"experiments.plato_20261126.{name}")
        if m is not None and hasattr(m, "OUT"):
            m.OUT = R7_ROOT / "imported" / name  # guarded; never an earlier round


_patch_earlier_writers()


def repatch_imported() -> None:
    _patch_earlier_writers()
