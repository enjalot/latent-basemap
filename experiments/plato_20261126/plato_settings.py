"""Programmatic settings freeze, SHA-256 verification, atomic JSON output, ledger, and GPU lease
for the Plato Campaign (`plato_20261126`).

Rules from `plan-plato-campaign-20261126.md`:
  - `frozen-settings.json` + `.sha256` sidecar are generated programmatically; diffs printed on change.
  - Every result JSON injects `settings_sha256`, `settings_used`, and `timestamp_utc` via atomic write.
  - `plato_tables.py` refuses to build tables on any hash or parameter mismatch (hard stop).
  - GPU jobs acquire `gpu_lease(...)` following `latent-labs/coordination/README.md`, checking other
    active leases, kernel alerts, >= 1 GiB GPU free, /data2 >= 150 GiB, and /data >= 100 GiB.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

OUT_ROOT = Path("/data2/latent-basemap-research/plato-20261126")
SETTINGS_PATH = OUT_ROOT / "frozen-settings.json"
LEDGER_PATH = OUT_ROOT / "ledger.jsonl"
COORD_PATH = Path("/home/enjalot/code/latent-labs/coordination/gpu-plato-20261126.json")

MIN_DATA2_FREE_GIB = 150.0
MIN_DATA_FREE_GIB = 100.0
MIN_GPU_FREE_GIB = 1.0
GPU_VRAM_CAP_GIB = 26
TOTAL_GPU_VRAM_LIMIT_GIB = 30
STALE_LEASE_SECONDS = 45 * 60


class SettingsMismatchError(RuntimeError):
    """Hard stop raised on any frozen-settings SHA-256 or parameter mismatch."""


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _canonical_json_bytes(doc: dict[str, Any]) -> bytes:
    text = json.dumps(doc, indent=2, sort_keys=True, default=_json_default) + "\n"
    return text.encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def diff_settings_dicts(old: dict[str, Any], new: dict[str, Any]) -> list[dict[str, Any]]:
    """Return sorted leaf-key diff rows between two settings dictionaries."""
    f_old = _flatten_dict(old)
    f_new = _flatten_dict(new)
    rows: list[dict[str, Any]] = []
    for k in sorted(set(f_old.keys()) | set(f_new.keys())):
        in_old = k in f_old
        in_new = k in f_new
        ov = f_old.get(k)
        nv = f_new.get(k)
        if not in_old and in_new:
            status = "added"
        elif in_old and not in_new:
            status = "removed"
        elif ov != nv:
            status = "changed"
        else:
            status = "unchanged"
        rows.append({"key": k, "old": ov, "new": nv, "status": status})
    return rows


def build_default_settings() -> dict[str, Any]:
    """Build the canonical frozen settings dictionary for the revised Plato Campaign."""
    return {
        "campaign": "plato-20261126",
        "version": "plato-v2-post-review-20261126",
        "seed": 42,
        "stochastic_seeds": [42, 43, 44],
        "limits": {
            "gpu_stage_hours_max": 8.0,
            "cpu_core_hours_max": 45.0,
            "cpu_max_threads": 12,
            "vram_cap_gib": GPU_VRAM_CAP_GIB,
            "min_gpu_free_gib": MIN_GPU_FREE_GIB,
            "disk_new_gib_max": 20.0,
            "min_data2_free_gib": MIN_DATA2_FREE_GIB,
            "min_data_free_gib": MIN_DATA_FREE_GIB,
            "wall_clock_hours_max": 10.0,
        },
        "assets": {
            "monet_random_2m_dino": "/data2/monet/random-2m/dino-substrate.f32.npy",
            "monet_random_2m_clip": "/data2/monet/random-2m/clip-substrate.f32.npy",
            "monet_random_2m_siglip2": "/data2/monet/siglip-random-2m/substrate.f32.npy",
            "monet_pool_20m_dino": "/data2/monet/pool-20m/dino1536.f16.npy",
            "monet_pool_20m_clip": "/data2/monet/pool-20m/clip512.f32.npy",
            "monet_pool_20m_ids": "/data2/monet/pool-20m/id.npy",
            "monet_pca768_model": "/data2/monet/random-dino-6m/pca768-model.npz",
            "monet_m1_dir": "/data2/latent-basemap-research/ruler-20261109/m/hunt-monet",
            "surgery_frozen_settings": "/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-final.json",
            "neomme_pairs_parquet": "/data2/monet/neomme-pairs-250k/pairs.parquet",
            "neomme_500k_dir": "/data2/monet/neomme-pairs-500k",
            "fw500_chunks_dir": "/data/chunks/fineweb-edu-sample-10BT-chunked-500/train",
            "fw500_jina_dir": "/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-v5-nano/train",
            "fw500_qwen3_dir": "/data/embeddings/fineweb-edu-sample-10BT-chunked-500-qwen3-0.6b/train",
            "fw120_chunks_parquet": "/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/data-00000-of-00099.parquet",
            "qwen3_embed_script": "/home/enjalot/code/latent-sae/experiments/embed_chunks_qwen3.py",
        },
        "stats": {
            "p0_n_perm": 1000,
            "p0_alpha": 0.01,
            "sweep_n_perm": 200,
            "sweep_alpha": 0.05,
            "cka_max_n": 100000,
            "query_n_boot": 1000,
            "bootstrap_alpha": 0.05,
        },
        "p0": {
            "fw_reembed_head_count": 64,
            "fw_reembed_tail_count": 64,
            "fw_reembed_cos_min": 0.999,
            "fw_qwen3_max_seq": 512,
            "fw_qwen3_trunc_sample_n": 50000,
            "n_queries": 4096,
            "n_val": 16384,
            "anchor_budgets": [1000, 5000, 25000, 100000],
            "fw_ref_n": 1000000,
            "monet2m_ref_n": 1850000,
            "monet19m_ref_n": 19200000,
            "native_topk": 2000,
            "pilot_centroid_sample_n": 50000,
            "pilot_anchor_n": 25000,
            "ceiling_ks": [15, 100, 400],
            "proportional_k_frac": 0.001,
        },
        "p1": {
            "primary_anchor_n": 25000,
            "anchor_sweep": [1000, 5000, 25000, 100000],
            "pca_ranks": [32, 64, 96, 128, 256, 384, 512],
            "ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0],
            "whitened_eps": 0.001,
            "eval_ks": [15, 100, 400, 2000],
            "stage2_top_arms": 3,
            "direct_to_pos_width": 1024,
            "direct_to_pos_layers": 3,
            "direct_to_pos_epochs": 40,
            "direct_to_pos_batch_size": 1024,
            "direct_to_pos_lr": 0.001,
            "direct_to_pos_anchors": [25000, 100000],
            "surgery_fit_all_margin": 0.033,
            "rule1_max_b400_gap_pts": 1.0,
            "rule2_max_pca256_extra_loss_pts": 3.0,
            "rule3_min_existing_centroid_share": 0.50,
            "rule3_min_arriving_b15_lift_pts": 5.0,
            "rule3_max_native_a_drop_pts": 0.5,
        },
        "p2": {
            "n_grid_monet19m": [1000, 10000, 100000, 1000000, 4000000, 19300000],
            "n_grid_monet2m": [1000, 10000, 100000, 1000000, 2000000],
            "n_grid_fw": [1000, 10000, 100000, 500000, 1500000],
            "n_grid_crossmodal": [1000, 10000, 50000, 250000],
            "proportional_k_frac": 0.001,
            "proportional_k_min": 10,
            "fixed_ks": [10, 15, 100],
            "room_ks": [64, 150, 512, 1800, 8192],
            "room_seeds": [42, 43],
            "shared_sample_n": 4096,
            "spectral_knn": 15,
            "spectral_eigs": 64,
            "rule_ari_ratio_min": 0.60,
            "rule_ami_ratio_min": 0.70,
            "rule_excess_contain6_min": 0.75,
        },
        "p3a": {
            "n_chunks_120tok": 200000,
            "n_fit": 100000,
            "n_val": 16000,
            "n_test": 84000,
            "n_queries": 4096,
            "rule_min_lift_pts": 1.0,
        },
        "p3b": {
            "room_ks": [512, 1800],
            "hubness_k": 15,
        },
        "p3c": {
            "n_languages": 20,
            "fw2_chunks_per_lang": 50000,
            "knn_k": 15,
        },
        "p5_pre": {
            "n_fit": 100000,
            "n_val": 16000,
            "eval_ns": [10000, 100000],
            "eval_ks": [15, 100],
            "gate_min_opp_modality_share_k15_at_100k": 0.10,
        },
    }


def write_frozen_settings(
    settings: dict[str, Any] | None = None,
    path: Path = SETTINGS_PATH,
) -> tuple[dict[str, Any], str]:
    """Write canonical `frozen-settings.json` + `.sha256` sidecar atomically.

    If a previous settings file exists at `path`, prints a leaf-key diff to stdout.
    Returns `(settings_dict, sha256_hex)`.
    """
    path = Path(path)
    doc = copy.deepcopy(settings) if settings is not None else build_default_settings()

    if path.exists():
        try:
            prev_doc = json.loads(path.read_text(encoding="utf-8"))
            diffs = [r for r in diff_settings_dicts(prev_doc, doc) if r["status"] != "unchanged"]
            if diffs:
                print(f"[plato_settings] Diff vs previous {path}:", flush=True)
                for row in diffs:
                    print(
                        f"  [{row['status']:7s}] {row['key']}: {row['old']!r} -> {row['new']!r}",
                        flush=True,
                    )
            else:
                print(f"[plato_settings] No changes vs existing {path}", flush=True)
        except Exception as exc:
            print(f"[plato_settings] Warning: could not diff previous {path}: {exc}", flush=True)

    raw = _canonical_json_bytes(doc)
    digest = _sha256_bytes(raw)
    _atomic_write_bytes(path, raw)
    sidecar = path.parent / f"{path.name}.sha256"
    _atomic_write_bytes(sidecar, f"{digest}  {path.name}\n".encode("utf-8"))
    return doc, digest


def load_frozen_settings(path: Path = SETTINGS_PATH) -> tuple[dict[str, Any], str]:
    """Load `frozen-settings.json` and strictly verify its `.sha256` sidecar."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Frozen settings file missing: {path}")
    sidecar = path.parent / f"{path.name}.sha256"
    if not sidecar.exists():
        raise SettingsMismatchError(f"Missing SHA-256 sidecar for {path}: expected {sidecar}")

    raw = path.read_bytes()
    actual_sha = _sha256_bytes(raw)
    sidecar_text = sidecar.read_text(encoding="utf-8").strip()
    if not sidecar_text:
        raise SettingsMismatchError(f"Empty SHA-256 sidecar: {sidecar}")
    expected_sha = sidecar_text.split()[0]
    if actual_sha != expected_sha:
        raise SettingsMismatchError(
            f"SHA-256 sidecar mismatch for {path}: sidecar={expected_sha} actual={actual_sha}"
        )
    doc = json.loads(raw.decode("utf-8"))
    return doc, actual_sha


def verify_result_settings(
    payload: dict[str, Any],
    expected_settings: dict[str, Any],
    expected_sha256: str,
    context: str = "",
) -> None:
    """Strictly verify a result JSON payload's `settings_sha256` and `settings_used`."""
    ctx = f" [{context}]" if context else ""
    for req in ("settings_sha256", "settings_used"):
        if req not in payload:
            raise SettingsMismatchError(f"Missing required key {req!r} in result JSON{ctx}")

    got_sha = payload["settings_sha256"]
    if got_sha != expected_sha256:
        raise SettingsMismatchError(
            f"settings_sha256 mismatch{ctx}: result={got_sha} != frozen={expected_sha256}"
        )

    used = payload["settings_used"]
    if not isinstance(used, dict):
        raise SettingsMismatchError(f"settings_used is not a dict{ctx}")

    diffs = [r for r in diff_settings_dicts(expected_settings, used) if r["status"] != "unchanged"]
    if diffs:
        summary = "; ".join(f"{r['key']} ({r['status']}: frozen={r['old']!r} vs got={r['new']!r})" for r in diffs[:10])
        raise SettingsMismatchError(f"settings_used differs from frozen settings{ctx}: {summary}")


def write_json_result(
    path: Path,
    payload: dict[str, Any],
    settings: dict[str, Any],
    settings_sha256: str,
) -> None:
    """Inject `settings_sha256`, `settings_used`, and `timestamp_utc`, and atomically write JSON."""
    path = Path(path)
    out = dict(payload)
    out["settings_sha256"] = str(settings_sha256)
    out["settings_used"] = settings
    out["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    data = (json.dumps(out, indent=2, default=_json_default) + "\n").encode("utf-8")
    _atomic_write_bytes(path, data)


def free_gib(path: str | Path) -> float:
    return shutil.disk_usage(str(path)).free / (1024 ** 3)


def check_disk_headroom(
    min_data2_gib: float = MIN_DATA2_FREE_GIB,
    min_data_gib: float = MIN_DATA_FREE_GIB,
) -> dict[str, float]:
    """Verify /data2 and /data meet minimum free GiB thresholds; raise RuntimeError on violation."""
    stats: dict[str, float] = {}
    if Path("/data2").exists():
        d2 = free_gib("/data2")
        stats["data2_free_gib"] = round(d2, 2)
        if d2 < min_data2_gib:
            raise RuntimeError(f"HARD STOP: /data2 free {d2:.1f} GiB < {min_data2_gib:.1f} GiB")
    if Path("/data").exists():
        d1 = free_gib("/data")
        stats["data_free_gib"] = round(d1, 2)
        if d1 < min_data_gib:
            raise RuntimeError(f"HARD STOP: /data free {d1:.1f} GiB < {min_data_gib:.1f} GiB")
    return stats


def check_kernel_alerts() -> None:
    """Fail immediately if kernel log contains nvidia_uvm, soft lockup, or general protection."""
    lines: list[str] = []
    try:
        out = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            lines = out.stdout.splitlines()[-500:]
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired):
        pass
    if not lines:
        try:
            out = subprocess.run(
                ["journalctl", "-k", "--since", "15 minutes ago", "--no-pager"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if out.returncode == 0:
                lines = out.stdout.splitlines()[-500:]
        except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired):
            pass
    for line in lines:
        low = line.lower()
        if "nvidia_uvm" in low or "soft lockup" in low or "general protection" in low:
            raise RuntimeError(f"HARD STOP: kernel alert detected: {line}")


def get_gpu_free_gib() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    free_mib = float(out.stdout.strip().splitlines()[0].strip())
    return free_mib / 1024.0


def append_ledger(
    step: str,
    gpu_h: float,
    cpu_core_h: float,
    peak_vram_gb: float,
    disk_gib: float,
    notes: str = "",
    ledger_path: Path = LEDGER_PATH,
) -> None:
    """Append one accounting record to `ledger.jsonl`."""
    rec: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "step": str(step),
        "gpu_h": round(float(gpu_h), 5),
        "cpu_core_h": round(float(cpu_core_h), 5),
        "peak_vram_gb": round(float(peak_vram_gb), 3),
        "disk_gib": round(float(disk_gib), 4),
        "notes": str(notes),
    }
    if Path("/data2").exists():
        rec["data2_free_gib"] = round(free_gib("/data2"), 2)
    if Path("/data").exists():
        rec["data_free_gib"] = round(free_gib("/data"), 2)
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=_json_default) + "\n")
        f.flush()


def _parse_iso_utc(ts: str) -> float:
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


def _active_other_leases(coord_path: Path) -> list[dict[str, Any]]:
    """Inspect all sibling `gpu-*.json` files and return non-stale active jobs."""
    coord_dir = coord_path.parent
    if not coord_dir.exists():
        return []
    now = time.time()
    active: list[dict[str, Any]] = []
    for p in sorted(coord_dir.glob("gpu-*.json")):
        if p.resolve() == coord_path.resolve():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        current = doc.get("current") or []
        if not current:
            continue
        updated_ts = _parse_iso_utc(str(doc.get("updated", "")))
        age_s = now - updated_ts if updated_ts > 0 else float("inf")
        pids_alive = any(_pid_alive(job.get("pid")) for job in current)
        if age_s > STALE_LEASE_SECONDS and not pids_alive:
            continue
        for job in current:
            active.append({"file": p.name, "agent": doc.get("agent", p.stem), **job})
    return active


def _write_coord_state(
    coord_path: Path,
    current: list[dict[str, Any]],
    notes: str = "",
) -> None:
    doc = {
        "agent": "plato-20261126",
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "current": current,
        "pending": [],
        "requests": [],
        "responses": [],
        "notes": notes,
    }
    _atomic_write_bytes(coord_path, (json.dumps(doc, indent=2) + "\n").encode("utf-8"))


@contextlib.contextmanager
def gpu_lease(
    job_id: str,
    desc: str,
    vram_gb: int = 24,
    *,
    coord_path: Path = COORD_PATH,
    timeout_s: float = 1800.0,
    poll_s: float = 10.0,
    min_gpu_free_gib: float = MIN_GPU_FREE_GIB,
    min_data2_gib: float = MIN_DATA2_FREE_GIB,
    min_data_gib: float = MIN_DATA_FREE_GIB,
    skip_gpu_check: bool = False,
) -> Iterator[dict[str, Any]]:
    """Exclusive GPU lease context manager following `coordination/README.md`.

    Checks kernel alerts, disk headroom (/data2 >= 150 GiB, /data >= 100 GiB),
    other active leases (fail-closed wait up to `timeout_s`), and GPU free VRAM >= 1 GiB.
    Always clears `current` in `coord_path` on exit.
    """
    coord_path = Path(coord_path)
    check_kernel_alerts()
    check_disk_headroom(min_data2_gib=min_data2_gib, min_data_gib=min_data_gib)

    gpu_profile = "saturating" if vram_gb > 20 else ("moderate" if vram_gb >= 6 else "light")
    deadline = time.monotonic() + float(timeout_s)
    while True:
        others = _active_other_leases(coord_path)
        other_vram = sum(int(j.get("vram_gb", 0)) for j in others)
        other_sat = any(j.get("gpu_profile") == "saturating" for j in others)
        conflict = bool(
            (gpu_profile == "saturating" and others)
            or other_sat
            or (other_vram + int(vram_gb) > TOTAL_GPU_VRAM_LIMIT_GIB)
        )
        if not conflict:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"GPU lease timeout after {timeout_s:.0f}s for {job_id!r}; active leases: {others}"
            )
        time.sleep(min(poll_s, max(0.05, deadline - time.monotonic())))

    free_gpu = None
    if not skip_gpu_check:
        free_gpu = get_gpu_free_gib()
        if free_gpu < min_gpu_free_gib:
            raise RuntimeError(
                f"HARD STOP: GPU free memory {free_gpu:.2f} GiB < {min_gpu_free_gib:.2f} GiB ({job_id})"
            )

    now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entry = {
        "job_id": str(job_id),
        "desc": str(desc),
        "gpu_profile": gpu_profile,
        "vram_gb": int(vram_gb),
        "pid": os.getpid(),
        "started": now_utc,
        "eta": now_utc,
        "preemptible": True,
    }
    _write_coord_state(coord_path, [entry], notes=f"active: {job_id}")

    # Enforce PyTorch 26 GiB allocator cap if torch is loaded and CUDA is available.
    if not skip_gpu_check:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            total_bytes = torch_mod.cuda.get_device_properties(0).total_memory
            frac = min(1.0, (GPU_VRAM_CAP_GIB * (1024 ** 3)) / max(total_bytes, 1))
            torch_mod.cuda.set_per_process_memory_fraction(frac)

    try:
        yield {"job_id": job_id, "coord_path": str(coord_path), "gpu_free_gib": free_gpu}
    finally:
        try:
            _write_coord_state(coord_path, [], notes=f"released: {job_id}")
        finally:
            if not skip_gpu_check:
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()


if __name__ == "__main__":
    doc, sha = write_frozen_settings()
    print(f"Wrote {SETTINGS_PATH} (sha256={sha})")
