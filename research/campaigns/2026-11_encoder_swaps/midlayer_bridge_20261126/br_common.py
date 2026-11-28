"""Mid-Layer Bridge (plan-midlayer-bridge-20261126.md): settings freeze, write guard, GPU lease,
ledger, resource checks, watchdog. Every script imports this module first.

Rules implemented here (plan + launch amendments A1-A5):
- frozen-settings.json + .sha256 sidecar; `load_settings()` asserts the sidecar and logs the hash;
  `assert_constants()` hard-stops on any mismatch with a script's expected constants.
- writes only under OUT_ROOT (plus the pages folder and the coordination file); every earlier
  campaign folder and shared data root is refused by `assert_writable`.
- GPU lease: own coordination file; fail-closed wait on every other agent's live claim, on any
  foreign CUDA process holding memory, and on the basemap controller lock; heartbeat lines while
  waiting (not counted toward a job's timeout); per-process 26 GiB cap; >= 1 GiB free or hard stop.
- watchdog: a job's timeout (3x forecast) starts when the lease is granted.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

CAMPAIGN = "midlayer-bridge-20261126"
OUT_ROOT = Path("/data2/latent-basemap-research/midlayer-bridge-20261126")
CODE_ROOT = Path("/home/enjalot/code/latent-basemap/experiments/midlayer_bridge_20261126")
PAGES_ROOT = Path("/home/enjalot/code/latent-labs/research/campaigns/midlayer-bridge-20261126")
LOGS_ROOT = Path("/home/enjalot/code/latent-labs/logs")
COORD_DIR = Path("/home/enjalot/code/latent-labs/coordination")
COORD = COORD_DIR / "gpu-midlayer-bridge-20261126.json"
SETTINGS = OUT_ROOT / "frozen-settings.json"
SETTINGS_SHA = OUT_ROOT / "frozen-settings.json.sha256"
LEDGER = OUT_ROOT / "ledger.jsonl"
START = OUT_ROOT / "start.json"
TMP = OUT_ROOT / "tmp"
BASEMAP_LEASE_PATH = Path("/data/latent-basemap/.gpu_lease")

READ_ONLY_PREFIXES = (
    "/data2/latent-basemap-research/plato-20261126",  # matches every plato-20261126* folder
    "/data2/latent-basemap-research/embedding-push-20261126",
    "/data2/latent-basemap-research/ruler-20261109",
    "/data2/latent-basemap-research/local-surgery-20261123",
    "/data2/monet",
    "/data/embeddings",
    "/data/chunks",
    "/data2/hunt-lab",
    "/home/enjalot/code/latent-hunt-lab",
    "/home/enjalot/code/latent-basemap/experiments/embedding_push_20261126",
    "/home/enjalot/code/latent-basemap/experiments/plato_20261126",
    "/home/enjalot/.agent/moonshine",
)
WRITE_ROOTS = (str(OUT_ROOT), str(PAGES_ROOT), str(COORD), str(LOGS_ROOT), str(CODE_ROOT))


def log(tag: str, *args: Any) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] [{tag}]", *args, flush=True)


def assert_writable(path: Path | str) -> Path:
    p = Path(path).resolve() if Path(path).exists() else Path(os.path.abspath(path))
    s = str(p)
    for ro in READ_ONLY_PREFIXES:
        if s.startswith(ro):
            raise RuntimeError(f"HARD STOP: refusing to write read-only path {s}")
    if not any(s == w or s.startswith(w.rstrip("/") + "/") for w in WRITE_ROOTS):
        raise RuntimeError(f"HARD STOP: write outside the campaign roots: {s}")
    for bad in ("/tmp/", "/dev/shm/"):
        if s.startswith(bad):
            raise RuntimeError(f"HARD STOP: write to {bad}")
    return p


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    assert_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def canonical_bytes(doc: dict[str, Any]) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True, default=_json_default) + "\n").encode()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha256(p: Path | str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


# ------------------------------------------------------------------ settings
def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = d
    return out


def settings_diff(old: dict[str, Any] | None, new: dict[str, Any]) -> list[str]:
    fo = _flatten(old or {})
    fn = _flatten(new)
    lines = []
    for k in sorted(set(fo) | set(fn)):
        if k not in fo:
            lines.append(f"+ {k} = {json.dumps(fn[k], default=_json_default)[:300]}")
        elif k not in fn:
            lines.append(f"- {k} = {json.dumps(fo[k], default=_json_default)[:300]}")
        elif json.dumps(fo[k], sort_keys=True, default=_json_default) != json.dumps(fn[k], sort_keys=True, default=_json_default):
            lines.append(f"~ {k}: {json.dumps(fo[k], default=_json_default)[:200]} -> {json.dumps(fn[k], default=_json_default)[:200]}")
    return lines


def write_settings(doc: dict[str, Any], reason: str) -> str:
    """Write (or amend) the freeze. Prints and records the diff; archives every version."""
    old = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else None
    if old is not None:
        verify_settings_file()
    b = canonical_bytes(doc)
    sha = sha256_bytes(b)
    diff = settings_diff(old, doc)
    print(f"settings diff ({len(diff)} lines) reason: {reason}", flush=True)
    for line in diff:
        print("  " + line, flush=True)
    _atomic_write_bytes(SETTINGS_SHA.parent / "settings-archive" / f"frozen-settings.{sha}.json", b)
    _atomic_write_bytes(SETTINGS, b)
    _atomic_write_bytes(SETTINGS_SHA, f"{sha}  frozen-settings.json\n".encode())
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sha256": sha,
           "previous_sha256": None if old is None else sha256_bytes(canonical_bytes(old)), "reason": reason, "diff": diff}
    p = OUT_ROOT / "settings-changes.jsonl"
    assert_writable(p)
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return sha


def verify_settings_file() -> str:
    if not SETTINGS.exists() or not SETTINGS_SHA.exists():
        raise RuntimeError("HARD STOP: frozen-settings.json or its .sha256 sidecar is missing")
    b = SETTINGS.read_bytes()
    sha = sha256_bytes(b)
    want = SETTINGS_SHA.read_text().split()[0]
    if sha != want:
        raise RuntimeError(f"HARD STOP: settings hash mismatch: file {sha} != sidecar {want}")
    return sha


def load_settings(tag: str = "settings") -> tuple[dict[str, Any], str]:
    sha = verify_settings_file()
    doc = json.loads(SETTINGS.read_text())
    log(tag, f"frozen-settings.json sha256 {sha}")
    return doc, sha


def get_path(doc: dict[str, Any], dotted: str) -> Any:
    cur: Any = doc
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(dotted)
        cur = cur[part]
    return cur


def assert_constants(doc: dict[str, Any], expected: dict[str, Any], tag: str) -> None:
    bad = []
    for k, v in expected.items():
        try:
            got = get_path(doc, k)
        except KeyError:
            bad.append(f"{k}: missing")
            continue
        if json.dumps(got, sort_keys=True, default=_json_default) != json.dumps(v, sort_keys=True, default=_json_default):
            bad.append(f"{k}: frozen {got!r} != script {v!r}")
    if bad:
        raise RuntimeError(f"HARD STOP: settings mismatch in {tag}: " + "; ".join(bad))
    log(tag, f"asserted {len(expected)} constants against the freeze: " + json.dumps(expected, default=_json_default)[:4000])


def write_result(path: Path | str, payload: dict[str, Any], sha: str) -> None:
    p = Path(path)
    out = dict(payload)
    out["settings_sha256"] = sha
    out["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _atomic_write_bytes(p, (json.dumps(out, indent=1, default=_json_default) + "\n").encode())


def read_result(path: Path | str, sha: str | None = None) -> dict[str, Any]:
    d = json.loads(Path(path).read_text())
    if sha is not None and d.get("settings_sha256") != sha:
        raise RuntimeError(f"HARD STOP: result {path} written under settings {d.get('settings_sha256')} != current {sha}")
    return d


def save_npy(path: Path | str, arr: np.ndarray) -> None:
    p = assert_writable(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial.npy")
    np.save(tmp, arr)
    os.replace(tmp, p)


def save_npz(path: Path | str, **arrays: Any) -> None:
    p = assert_writable(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name[:-4] + ".partial.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, p)


# ------------------------------------------------------------------ resources / hard stops
def start_epoch() -> float:
    return float(json.loads(START.read_text())["start_epoch"])


def start_utc() -> str:
    return str(json.loads(START.read_text())["start_utc"])


KERNEL_RE = re.compile(r"nvidia_uvm|soft lockup|general protection", re.IGNORECASE)


def kernel_alert_lines() -> list[str]:
    try:
        out = subprocess.run(["journalctl", "-k", "--no-pager", "-o", "short-iso", "--since", start_utc().replace("T", " ").replace("Z", "")],
                             capture_output=True, text=True, timeout=60, env={**os.environ, "TZ": "UTC"}).stdout
    except Exception as exc:  # fail closed: an unreadable journal is a hard stop
        raise RuntimeError(f"HARD STOP: cannot read the kernel journal: {exc}")
    return [ln for ln in out.splitlines() if KERNEL_RE.search(ln)]


def check_kernel() -> None:
    bad = kernel_alert_lines()
    if bad:
        raise RuntimeError("HARD STOP: kernel alert lines: " + " | ".join(bad[:5]))


def free_gib(p: str) -> float:
    return shutil.disk_usage(p).free / 2 ** 30


def dir_size_gib(p: Path) -> float:
    tot = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                tot += os.lstat(os.path.join(root, f)).st_size
            except FileNotFoundError:
                pass
    return tot / 2 ** 30


def _limits() -> dict[str, Any]:
    return json.loads(SETTINGS.read_text())["limits"] if SETTINGS.exists() else {
        "min_data2_free_gib": 150.0, "min_data_free_gib": 100.0, "disk_new_gib_max": 35.0, "wall_clock_hours_max": 10.0,
        "gpu_stage_hours_max": 5.0, "cpu_core_hours_max": 30.0}


def check_disk() -> dict[str, float]:
    L = _limits()
    d2, d1 = free_gib("/data2"), free_gib("/data")
    used = dir_size_gib(OUT_ROOT)
    if d2 < float(L["min_data2_free_gib"]) or d1 < float(L["min_data_free_gib"]):
        raise RuntimeError(f"HARD STOP: disk floor breach /data2 {d2:.1f} GiB, /data {d1:.1f} GiB")
    if used > float(L["disk_new_gib_max"]):
        raise RuntimeError(f"HARD STOP: campaign folder {used:.2f} GiB > {L['disk_new_gib_max']} GiB")
    return {"data2_free_gib": d2, "data_free_gib": d1, "campaign_gib": used}


def wall_h() -> float:
    return (time.time() - start_epoch()) / 3600.0


def check_wall() -> float:
    h = wall_h()
    if h >= float(_limits()["wall_clock_hours_max"]):
        raise RuntimeError(f"HARD STOP: wall clock {h:.2f} h reached the limit")
    return h


def ledger(rec: dict[str, Any]) -> None:
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
    assert_writable(LEDGER)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec, default=_json_default) + "\n")


def gpu_used_h() -> float:
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for ln in LEDGER.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("accounting") == "lease":
                tot += float(r.get("gpu_h", 0.0))
    return tot


def lease_wait_h() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(float(json.loads(ln).get("lease_wait_s", 0.0)) for ln in LEDGER.read_text().splitlines() if ln.strip()) / 3600.0


def check_gpu_budget() -> float:
    u = gpu_used_h()
    if u >= float(_limits()["gpu_stage_hours_max"]):
        raise RuntimeError(f"HARD STOP: GPU stage-hours {u:.3f} reached the limit")
    return u


def check_all(tag: str) -> None:
    check_kernel()
    check_disk()
    check_wall()
    check_gpu_budget()


# ------------------------------------------------------------------ GPU lease
def _parse_iso(ts: str) -> float:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return 0.0


def _pid_alive(pid: Any) -> bool:
    try:
        p = int(pid)
        return p > 0 and Path(f"/proc/{p}").exists()
    except Exception:
        return False


STALE_S = 45 * 60


def other_claims() -> list[dict[str, Any]]:
    """Live GPU claims in every other coordination file (README rule 4 staleness)."""
    out = []
    now = time.time()
    for p in sorted(COORD_DIR.glob("gpu-*.json")):
        if p.resolve() == COORD.resolve():
            continue
        try:
            doc = json.loads(p.read_text())
        except Exception:
            continue
        cur = doc.get("current") or []
        if not cur:
            continue
        age = now - _parse_iso(str(doc.get("updated", "")))
        if age > STALE_S and not any(_pid_alive(j.get("pid")) for j in cur):
            continue
        for j in cur:
            out.append({"file": p.name, "agent": doc.get("agent", p.stem), "job_id": j.get("job_id"), "pid": j.get("pid"),
                        "started": j.get("started"), "vram_gb": j.get("vram_gb")})
    return out


def foreign_gpu_processes() -> list[dict[str, Any]]:
    """CUDA compute processes not belonging to this process (fail closed if nvidia-smi fails)."""
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"HARD STOP: nvidia-smi failed: {r.stderr.strip()}")
    out = []
    for ln in r.stdout.strip().splitlines():
        if not ln.strip():
            continue
        pid_s, mem_s = [x.strip() for x in ln.split(",")]
        try:
            pid, mem = int(pid_s), float(mem_s)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        # resident services (e.g. the superwords recall server, ~512 MiB) are not GPU jobs
        if mem < float(_limits().get("foreign_proc_min_mib", 1024)):
            continue
        out.append({"pid": pid, "used_mib": mem})
    return out


def gpu_free_gib() -> float:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"HARD STOP: nvidia-smi failed: {r.stderr.strip()}")
    return float(r.stdout.strip().splitlines()[0]) / 1024.0


def _basemap_probe_and_hold() -> int | None:
    """Same fail-closed interop with the basemap run controller's lock as the Plato rounds."""
    path = BASEMAP_LEASE_PATH
    if not path.exists():
        return None
    parent_fd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        fcntl.flock(parent_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(parent_fd, fcntl.LOCK_UN)
    finally:
        os.close(parent_fd)
    fd = os.open(str(path), os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        lk = struct.pack("hhqqi", fcntl.F_RDLCK, os.SEEK_SET, 0, 0, 0)
        fcntl.fcntl(fd, fcntl.F_OFD_SETLK, lk)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _write_coord(current: list[dict[str, Any]], notes: str) -> None:
    doc = {"agent": CAMPAIGN, "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "current": current,
           "pending": [], "requests": [], "responses": [], "notes": notes}
    _atomic_write_bytes(COORD, (json.dumps(doc, indent=2) + "\n").encode())


_LEASE_DEPTH = 0
_HB_STOP = threading.Event()


def _coord_heartbeat_loop(job_id: str) -> None:
    while not _HB_STOP.wait(600):
        try:
            doc = json.loads(COORD.read_text())
            doc["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _atomic_write_bytes(COORD, (json.dumps(doc, indent=2) + "\n").encode())
        except Exception as exc:
            log("lease", f"heartbeat write failed: {exc}")


def _watchdog(limit_s: float, job_id: str, stop: threading.Event) -> None:
    if stop.wait(limit_s):
        return
    log("watchdog", f"HARD STOP: job {job_id} exceeded its timeout of {limit_s:.0f}s (3x forecast, counted from the lease grant)")
    try:
        _write_coord([], f"released by watchdog: {job_id}")
    finally:
        os._exit(124)


@contextlib.contextmanager
def gpu_lease(job_id: str, desc: str, *, forecast_h: float, vram_gb: int = 24, wait_cap_h: float | None = None,
              poll_s: float = 20.0) -> Iterator[dict[str, Any]]:
    """Fail-closed exclusive GPU lease (one GPU job at a time for this campaign; waits on every other
    live claim and on foreign CUDA processes). Waiting time is logged and booked separately."""
    global _LEASE_DEPTH
    if _LEASE_DEPTH > 0:
        yield {"job_id": job_id, "nested": True}
        return
    L = _limits()
    wait_cap_h = float(L.get("lease_wait_cap_h", 8.0)) if wait_cap_h is None else wait_cap_h
    check_all(job_id)
    profile = "saturating" if vram_gb > 20 else ("moderate" if vram_gb >= 6 else "light")
    t_wait0 = time.monotonic()
    last_hb = 0.0
    basemap_fd = None
    while True:
        reasons: list[str] = []
        claims = other_claims()
        if claims:
            reasons.append(f"claims {claims}")
        own = json.loads(COORD.read_text()) if COORD.exists() else {}
        for j in own.get("current") or []:
            if int(j.get("pid", -1)) != os.getpid() and _pid_alive(j.get("pid")):
                reasons.append(f"own file lists live pid {j.get('pid')} ({j.get('job_id')})")
        procs = foreign_gpu_processes()
        if procs:
            reasons.append(f"foreign CUDA processes {procs}")
        if not reasons:
            try:
                basemap_fd = _basemap_probe_and_hold()
            except (BlockingIOError, PermissionError, OSError) as exc:
                reasons.append(f"basemap controller lock held ({exc})")
        if not reasons:
            # claim, then re-check after a short pause (narrow the race with another agent's claim)
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _write_coord([{"job_id": job_id, "desc": desc, "gpu_profile": profile, "vram_gb": int(vram_gb), "pid": os.getpid(),
                           "started": now, "eta": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + forecast_h * 3600)),
                           "preemptible": False}], f"active: {job_id}")
            time.sleep(3.0)
            claims2 = other_claims()
            procs2 = foreign_gpu_processes()
            if not claims2 and not procs2:
                break
            _write_coord([], f"backed off (race): {job_id}")
            if basemap_fd is not None:
                os.close(basemap_fd)
                basemap_fd = None
            reasons.append(f"race: claims {claims2} procs {procs2}")
        waited = time.monotonic() - t_wait0
        if waited - last_hb >= 300 or last_hb == 0.0:
            log("lease-wait", f"heartbeat: waiting {waited / 60:.1f} min for the GPU ({job_id}); " + "; ".join(reasons)[:600])
            last_hb = waited if waited > 0 else 1e-9
        if waited > wait_cap_h * 3600:
            raise RuntimeError(f"GPU lease wait exceeded {wait_cap_h} h for {job_id} (fail-closed; nothing ran)")
        check_kernel()
        check_disk()
        check_wall()
        time.sleep(poll_s)
    waited = time.monotonic() - t_wait0
    log("lease", f"granted {job_id} after {waited / 60:.2f} min wait")
    try:
        free = gpu_free_gib()
        if free < float(L.get("min_gpu_free_gib", 1.0)):
            raise RuntimeError(f"HARD STOP: GPU free memory {free:.2f} GiB < 1 GiB while allocating ({job_id})")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("HARD STOP: CUDA unavailable inside the lease (no CPU fallback)")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(L.get("vram_cap_gib", 26)) * 2 ** 30 / total))
        torch.cuda.reset_peak_memory_stats()
    except BaseException:
        _write_coord([], f"released (error at grant): {job_id}")
        if basemap_fd is not None:
            os.close(basemap_fd)
        raise
    stop = threading.Event()
    wd = threading.Thread(target=_watchdog, args=(3.0 * forecast_h * 3600, job_id, stop), daemon=True)
    wd.start()
    _HB_STOP.clear()
    hb = threading.Thread(target=_coord_heartbeat_loop, args=(job_id,), daemon=True)
    hb.start()
    t0 = time.monotonic()
    _LEASE_DEPTH += 1
    try:
        yield {"job_id": job_id, "gpu_free_gib": free, "lease_wait_s": waited}
    finally:
        _LEASE_DEPTH -= 1
        stop.set()
        _HB_STOP.set()
        peak = 0.0
        try:
            import torch
            peak = float(torch.cuda.max_memory_allocated() / 2 ** 30)
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            _write_coord([], f"released: {job_id}")
        finally:
            if basemap_fd is not None:
                os.close(basemap_fd)
            ledger({"step": f"lease:{job_id}", "accounting": "lease", "gpu_h": round((time.monotonic() - t0) / 3600.0, 6),
                    "lease_wait_s": round(waited, 1), "peak_vram_gib": round(peak, 3), "forecast_h": forecast_h,
                    "notes": "wall time the lease was held; in-process torch peak"})


def gpu_guard(tag: str) -> None:
    free = gpu_free_gib()
    if free < float(_limits().get("min_gpu_free_gib", 1.0)):
        raise RuntimeError(f"HARD STOP: GPU free memory {free:.2f} GiB < 1 GiB ({tag})")


def setup_env() -> None:
    os.environ.setdefault("HF_HOME", "/data/hf")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TMPDIR"] = str(TMP)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import tempfile
    tempfile.tempdir = str(TMP)
