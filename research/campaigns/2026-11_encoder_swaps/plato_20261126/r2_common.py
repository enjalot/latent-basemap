"""Plato round 2 (plan-plato-round2-20261126.md): shared settings freeze, GPU lease, ledger,
data roles and loaders.

Round 1's modules are imported and never modified. Round 1's output folder is read-only:
everything this module writes goes under R2_ROOT. The lease below is round 1's `gpu_lease`
logic (fail-closed wait on sibling coordination files and on the basemap controller lock,
kernel-alert and disk checks, >= 1 GiB free GPU memory, 26 GiB per-process cap) pointed at
round 2's own ledger and coordination file, with round 2's 6.0 GPU stage-hour budget.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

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

R1_ROOT = Path("/data2/latent-basemap-research/plato-20261126")
R1_SETTINGS = R1_ROOT / "frozen-settings.json"
R1_FINAL_SHA_PREFIX = "e72d529c"
R2_ROOT = Path("/data2/latent-basemap-research/plato-20261126-r2")
R2_SETTINGS = R2_ROOT / "frozen-settings.json"
R2_LEDGER = R2_ROOT / "ledger.jsonl"
R2_CHANGES = R2_ROOT / "settings-changes.jsonl"
R2_COORD = Path("/home/enjalot/code/latent-labs/coordination/gpu-plato-r2-20261126.json")
R2_START_FILE = R2_ROOT / "start.json"
GPU_CAP_GIB = 26.0
READ_ONLY_ROOTS = (
    "/data2/latent-basemap-research/plato-20261126/",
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
    """Hard stop if a write target lies under a read-only root or outside R2_ROOT."""
    p = Path(path).resolve()
    s = str(p)
    for ro in READ_ONLY_ROOTS:
        if s.startswith(ro) or s + "/" == ro:
            raise RuntimeError(f"HARD STOP: refusing to write under read-only root {ro}: {s}")
    if not s.startswith(str(R2_ROOT)):
        raise RuntimeError(f"HARD STOP: round 2 writes only under {R2_ROOT}: {s}")
    return p


# ---------------------------------------------------------------------------------------------
# Settings: built by code from round 1's final freeze, diff printed, every change logged.
# ---------------------------------------------------------------------------------------------
def load_round1_final() -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R1_SETTINGS)
    if not sha.startswith(R1_FINAL_SHA_PREFIX):
        raise SettingsMismatchError(f"round 1 final freeze hash {sha} does not start with {R1_FINAL_SHA_PREFIX}")
    return doc, sha


def r2_block(r1_sha: str) -> dict[str, Any]:
    """Every round-2 constant. Changing any value requires `write_r2_settings` (diff + log)."""
    return {
        "round1_final_settings_sha256": r1_sha,
        "plan": "/home/enjalot/code/latent-labs/guides/plan-plato-round2-20261126.md",
        "out_root": str(R2_ROOT),
        "t1": {
            "pairs": [
                ["qwen3_to_jina", "qwen3", "jina", "fw"],
                ["nomic_to_jina", "nomic", "jina", "fw"],
                ["jina_to_qwen3", "jina", "qwen3", "fw"],
                ["clip_to_siglip2", "clip", "siglip2", "m2"],
                ["siglip2_to_clip", "siglip2", "clip", "m2"],
                ["siglip2_to_dino", "siglip2", "dino", "m2"],
                ["clip_to_dino", "clip", "dino", "m2"],
            ],
            "gallery_only_n": 100000,
            "manifest_seed": 2026112620,
            "budgets": ["25000", "100000", "full"],
            "rule_budget": "100000",
            "loss_choice_pairs": ["qwen3_to_jina", "siglip2_to_dino"],
            "loss_choice_budget": "100000",
            "losses": ["cos", "nce", "cos+nce", "centroid"],
            "loss_choice_metric": "mean over the two pairs of (best-checkpoint val_nn15 minus step-0 val_nn15), seed-mean",
            "centroid_taus": [0.01, 0.02, 0.05],
            "centroid_tau_seed": 42,
            "nce_tau": 0.05,
            "cos_nce_weights": [1.0, 1.0],
            "width": 2048,
            "n_blocks": 3,
            "lr": 0.0002,
            "weight_decay": 0.0,
            "batch_size": 1024,
            "amp_dtype": "bfloat16",
            "max_steps": 12000,
            "max_epochs": {"25000": 200, "100000": 60, "full": 8},
            "eval_every": 250,
            "patience_evals": 8,
            "val_k": 15,
            "seeds": [42, 43, 44],
            "control_seed": 42,
            "control_budgets": ["100000", "full"],
            "ks": [15, 100, 400],
            "ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0],
            "whitened_eps": 0.001,
            "random_rot_seed": 12345,
            "shuffle_seed": 54321,
            "rule_t1_min_gain_pts": 3.0,
            "rule_t1_max_own400_loss_pts": 1.0,
            "rule_t2_min_gain_pts": 3.0,
            "rule_reading": "seed-mean per-query diff, paired query bootstrap CI must clear zero; conservative: worst seed must also meet the threshold",
            "target_maps": {
                "jina": "p1/frozen_jina1m_map",
                "qwen3": "p1/native_qwen3_map_s42",
                "nomic": "p1/native_nomic_map_s42",
                "siglip2": "p1/native_siglip2_map_s42",
                "clip": "p1/native_clip_map_s42",
                "dino": "m1_level18_on_monet2m",
            },
        },
        "t3": {
            "room_ks": [150, 512, 1800, 8192],
            "weights": [0.3, 0.5, 0.7],
            "weighting": "row z = [sqrt(w) a, sqrt(1-w) b], so z.z' = w a.a' + (1-w) b.b' and |z| = 1",
            "pairs": [
                ["monet2m_dino_clip", "dino", "clip"],
                ["monet2m_dino_siglip2", "dino", "siglip2"],
                ["monet2m_clip_siglip2", "clip", "siglip2"],
                ["fineweb15m_jina_qwen3", "jina", "qwen3"],
            ],
            "triangle_ks": [512, 1800],
            "triangle_encoders": ["dino", "clip", "siglip2"],
            "joint_seed": 42,
            "own_seeds": [42, 43],
            "emeans_epochs": 10,
            "emeans_path": "in_memory_gpu (same code path as round 1's own rooms; the 10 GiB switch is lifted for joint rows, capped at 26 GiB)",
            "n_queries": 4096,
            "query_seed": 42,
            "nn_k": 15,
            "window": 6,
            "rule_a1_max_six_regret": 0.10,
            "rule_a1_max_in_regret": 0.20,
            "random_partition_seed": 777,
            "confirm19m_pair": "monet2m_dino_clip",
            "confirm19m_rule": "largest passing K with its smallest-max-regret w; if none passes, K=150 and the w with the smallest max six-room regret over both encoders",
        },
        "t4": {
            "room_ks": [16384, 32768, 65536],
            "seeds": [42, 43],
            "pair": "fineweb15m_jina_qwen3",
            "rule_ami_ratio_min": 0.70,
            "rule_excess_contain6_min": 0.75,
        },
        "t5": {
            "fit_n": 100000,
            "eval_ns": [10000, 100000],
            "eval_ks": [15, 100],
            "src": "qwen3_captions",
            "tgt": "dino_pca768",
            "gate_opp_mod_share_k15_at_100k": 0.05,
            "extra_loss": "nce",
            "map_seeds": [42, 43, 44],
        },
    }


def build_r2_settings_from_round1() -> tuple[dict[str, Any], dict[str, Any], str]:
    r1, r1_sha = load_round1_final()
    doc = copy.deepcopy(r1)
    doc["version"] = "plato-r2-20261126"
    doc["limits"]["gpu_stage_hours_max"] = 6.0
    doc["limits"]["cpu_core_hours_max"] = 40.0
    doc["limits"]["disk_new_gib_max"] = 25.0
    doc["limits"]["wall_clock_hours_max"] = 8.0
    doc["r2"] = r2_block(r1_sha)
    return doc, r1, r1_sha


def write_r2_settings(doc: dict[str, Any], reason: str) -> str:
    """Write the round-2 freeze, print the diff against the previous round-2 freeze (or round 1's
    final freeze for the first write), archive the superseded file by hash, log the change."""
    R2_ROOT.mkdir(parents=True, exist_ok=True)
    if R2_SETTINGS.exists():
        prev, prev_sha = load_r2_settings(log_it=False)
        base_name = f"previous round-2 freeze {prev_sha[:12]}"
    else:
        prev, prev_sha = load_round1_final()
        base_name = f"round 1 final freeze {prev_sha[:12]}"
    diffs = [r for r in diff_settings_dicts(prev, doc) if r["status"] != "unchanged"]
    print(f"[r2_settings] diff vs {base_name}: {len(diffs)} leaf keys", flush=True)
    for row in diffs:
        print(f"  [{row['status']:7s}] {row['key']}: {row['old']!r} -> {row['new']!r}", flush=True)
    raw = _canonical_json_bytes(doc)
    sha = _sha256_bytes(raw)
    if R2_SETTINGS.exists():
        prev_raw = R2_SETTINGS.read_bytes()
        _atomic_write_bytes(R2_ROOT / "settings-archive" / f"frozen-settings.{_sha256_bytes(prev_raw)}.json", prev_raw)
    _atomic_write_bytes(R2_SETTINGS, raw)
    _atomic_write_bytes(R2_ROOT / "frozen-settings.json.sha256", f"{sha}  frozen-settings.json\n".encode())
    _atomic_write_bytes(R2_ROOT / "settings-archive" / f"frozen-settings.{sha}.json", raw)
    rec = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "old_sha256": prev_sha,
        "new_sha256": sha,
        "base": base_name,
        "changes": {r["key"]: [r["old"], r["new"]] for r in diffs},
        "reason": reason,
    }
    with open(R2_CHANGES, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"[r2_settings] wrote {R2_SETTINGS} sha256={sha}", flush=True)
    return sha


def load_r2_settings(log_it: bool = True) -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R2_SETTINGS)
    if not str(doc.get("r2", {}).get("round1_final_settings_sha256", "")).startswith(R1_FINAL_SHA_PREFIX):
        raise SettingsMismatchError("round-2 freeze does not descend from round 1's final freeze")
    if log_it:
        print(f"[r2_settings] running under round-2 settings sha256={sha}", flush=True)
    return doc, sha


def load_settings_by_sha(sha: str) -> dict[str, Any]:
    cur, cur_sha = load_r2_settings(log_it=False)
    if cur_sha == sha:
        return cur
    p = R2_ROOT / "settings-archive" / f"frozen-settings.{sha}.json"
    raw = p.read_bytes()
    if _sha256_bytes(raw) != sha:
        raise SettingsMismatchError(f"archived settings {p} content hash mismatch")
    return json.loads(raw)


def assert_constants(settings: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    """Hard stop unless every dotted key matches the freeze (round 1's checker)."""
    ps.assert_settings_constants(settings, expected, context=context)
    print(f"[r2_settings] {context}: {len(expected)} code constants match the freeze", flush=True)


def write_result(path: Path, payload: dict[str, Any], settings: dict[str, Any], sha: str) -> None:
    assert_writable(path)
    ps.write_json_result(Path(path), payload, settings, sha)


# ---------------------------------------------------------------------------------------------
# Limits: kernel alerts, disk floors, wall clock, GPU budget; ledger rows.
# ---------------------------------------------------------------------------------------------
def start_utc() -> float:
    if not R2_START_FILE.exists():
        raise RuntimeError("round-2 start file missing")
    return float(json.loads(R2_START_FILE.read_text())["start_epoch"])


def check_kernel_journal() -> None:
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(start_utc()))
    out = subprocess.run(["journalctl", "-k", "--utc", "--since", since, "--no-pager", "-q"],
                         capture_output=True, text=True, timeout=20)
    for line in out.stdout.splitlines():
        low = line.lower()
        if "nvidia_uvm" in low or "soft lockup" in low or "general protection" in low:
            raise RuntimeError(f"HARD STOP: kernel alert: {line}")


def check_disk() -> dict[str, float]:
    st = ps.check_disk_headroom()
    used = dir_size_gib(R2_ROOT)
    if used > 25.0:
        raise RuntimeError(f"HARD STOP: round-2 directory {used:.2f} GiB > 25 GiB")
    st["r2_dir_gib"] = round(used, 3)
    return st


def dir_size_gib(p: Path) -> float:
    if not p.exists():
        return 0.0
    out = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True, timeout=120)
    return int(out.stdout.split()[0]) / 1024 ** 3


def check_wall(limit_h: float = 8.0) -> float:
    el = (time.time() - start_utc()) / 3600.0
    if el > limit_h:
        raise RuntimeError(f"HARD STOP: wall clock {el:.2f} h > {limit_h} h")
    return el


def gpu_used_h() -> float:
    if not R2_LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in R2_LEDGER.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("accounting") == "lease":
                tot += float(rec.get("gpu_h", 0.0))
    return tot


def ledger(rec: dict[str, Any]) -> None:
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
    R2_ROOT.mkdir(parents=True, exist_ok=True)
    with open(R2_LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


_LEASE_DEPTH = 0


def _write_coord(current: list[dict[str, Any]], notes: str) -> None:
    doc = {
        "agent": "plato-r2-20261126",
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "current": current,
        "pending": [],
        "requests": [],
        "responses": [],
        "notes": notes,
    }
    _atomic_write_bytes(R2_COORD, (json.dumps(doc, indent=2) + "\n").encode())


@contextlib.contextmanager
def gpu_lease(job_id: str, desc: str, vram_gb: int = 24, *, timeout_s: float = 1800.0,
              poll_s: float = 10.0, **_ignored: Any) -> Iterator[dict[str, Any]]:
    """Round 1's fail-closed lease, with round 2's ledger, coordination file and 6.0 h budget.
    Re-entrant within a process (nested calls are no-ops). Extra kwargs from round-1 call sites
    (e.g. `gpu_budget_h`) are ignored: round 2's own budget applies."""
    global _LEASE_DEPTH
    if _LEASE_DEPTH > 0:
        yield {"job_id": job_id, "nested": True}
        return
    check_kernel_journal()
    ps.check_kernel_alerts()
    check_disk()
    check_wall()
    used = gpu_used_h()
    if used >= 6.0:
        raise RuntimeError(f"HARD STOP: round-2 GPU stage-hours used {used:.3f} >= 6.0 ({job_id})")
    profile = "saturating" if vram_gb > 20 else ("moderate" if vram_gb >= 6 else "light")
    deadline = time.monotonic() + timeout_s
    basemap_fd = None
    while True:
        others = _active_other_leases(R2_COORD)
        if R2_COORD.exists():
            try:
                own = json.loads(R2_COORD.read_text())
                for j in own.get("current") or []:
                    if int(j.get("pid", -1)) != os.getpid() and _pid_alive(j.get("pid")):
                        others.append({"file": R2_COORD.name, "agent": "plato-r2(other pid)", **j})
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
        yield {"job_id": job_id, "gpu_free_gib": free}
    finally:
        _LEASE_DEPTH -= 1
        try:
            _write_coord([], f"released: {job_id}")
        finally:
            if basemap_fd is not None:
                os.close(basemap_fd)
            peak = float(torch.cuda.max_memory_allocated() / 1024 ** 3)
            torch.cuda.empty_cache()
            ledger({"step": f"lease:{job_id}", "accounting": "lease",
                    "gpu_h": round((time.monotonic() - t0) / 3600.0, 6), "peak_vram_gb": round(peak, 3),
                    "notes": "wall time lease held; in-process torch peak (subprocess VRAM not counted)"})


def gpu_free_guard(context: str) -> None:
    """Call between allocations inside a lease: stop if under 1 GiB of GPU memory is free."""
    free = get_gpu_free_gib()
    if free < 1.0:
        raise RuntimeError(f"HARD STOP: GPU free memory {free:.2f} GiB < 1.0 GiB ({context})")


def redirect_round1_leases() -> None:
    """Point round-1 modules' lease/ledger names at round 2 (runtime attribute patch only;
    their files are not modified), so nothing writes round 1's ledger or coordination file."""
    from experiments.plato_20261126 import p1_docking, p2_scale_horizon, p5_pre_linear_ceiling
    for m in (p1_docking, p2_scale_horizon, p5_pre_linear_ceiling):
        if hasattr(m, "gpu_lease"):
            m.gpu_lease = gpu_lease
        if hasattr(m, "append_ledger"):
            m.append_ledger = lambda *a, **k: None
        if hasattr(m, "_record_ledger"):
            m._record_ledger = lambda *a, **k: None
    ps.gpu_lease = gpu_lease
    ps.append_ledger = lambda *a, **k: None


# ---------------------------------------------------------------------------------------------
# Data roles (round 1 splits; round 2's gallery-only / pairs-pool manifest)
# ---------------------------------------------------------------------------------------------
def build_or_load_t1_manifest(kind: str, settings: dict[str, Any]) -> dict[str, np.ndarray]:
    """Positions into round 1's `ref` array: 100,000 gallery-only rows (never trained on) and the
    pairs pool (everything else), plus a frozen random order of the pairs pool for nested budgets."""
    cfg = settings["r2"]["t1"]
    p = R2_ROOT / "manifests" / f"t1_{kind}.npz"
    splits = dict(np.load(R1_ROOT / "p0" / ("splits_fw500.npz" if kind == "fw" else "splits_monet2m.npz")))
    n_ref = len(splits["ref"])
    if not p.exists():
        rng = np.random.default_rng(int(cfg["manifest_seed"]) + (0 if kind == "fw" else 1))
        perm = rng.permutation(n_ref)
        gallery = np.sort(perm[: int(cfg["gallery_only_n"])])
        pairs_order = perm[int(cfg["gallery_only_n"]):].astype(np.int64)  # random order => nested budgets
        assert_writable(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, gallery_only=gallery.astype(np.int64), pairs_order=pairs_order, n_ref=np.int64(n_ref))
    m = dict(np.load(p))
    assert int(m["n_ref"]) == n_ref
    g, po = m["gallery_only"], m["pairs_order"]
    assert len(np.intersect1d(g, po)) == 0, "gallery-only and pairs pool overlap"
    assert len(g) + len(po) == n_ref and len(np.unique(po)) == len(po)
    # queries and validation are disjoint from the reference pool (round 1 splits)
    assert len(np.intersect1d(splits["query"], splits["ref"])) == 0
    assert len(np.intersect1d(splits["val"], splits["ref"])) == 0
    assert len(np.intersect1d(splits["val"], splits["query"])) == 0
    return {"gallery_only": g, "pairs_order": po, "splits": splits}


def budget_positions(manifest: dict[str, np.ndarray], budget: str) -> np.ndarray:
    po = manifest["pairs_order"]
    n = len(po) if budget == "full" else int(budget)
    assert n <= len(po)
    pos = po[:n]
    assert len(np.intersect1d(pos, manifest["gallery_only"])) == 0, "training pairs touch gallery-only rows"
    return pos


def load_fw_encoders(settings: dict[str, Any], encs: tuple[str, ...]) -> dict[str, dict[str, np.ndarray]]:
    from experiments.plato_20261126.p0_audit import gather_fw500_vectors, list_fw500_aligned_shards
    from experiments.plato_20261126.plato_metrics import l2_normalize
    shards = list_fw500_aligned_shards(settings)
    splits = dict(np.load(R1_ROOT / "p0" / "splits_fw500.npz"))
    out: dict[str, dict[str, np.ndarray]] = {}
    for e in encs:
        out[e] = {}
        for role in ("anchor_100k", "val", "query", "ref"):
            if e == "nomic":
                f = R1_ROOT / "p1" / "nomic_fw500" / f"nomic_{role}.f16.npy"
                if not f.exists():
                    raise FileNotFoundError(f"round 1 Nomic cache missing (no re-embedding in round 2): {f}")
                out[e][role] = l2_normalize(np.asarray(np.load(f), np.float32))
            else:
                out[e][role] = gather_fw500_vectors(shards, splits[role], e)
    return out


def load_m2_encoders(settings: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    from experiments.plato_20261126.p1_docking import _load_monet2m_data
    splits = dict(np.load(R1_ROOT / "p0" / "splits_monet2m.npz"))
    return _load_monet2m_data(settings, splits)


def load_native_nn(kind: str, enc: str) -> np.ndarray:
    name = f"fw1m_{enc}_top2000.i32.npy" if kind == "fw" else f"monet2m_{enc}_top2000.i32.npy"
    return np.load(R1_ROOT / "p0" / "native_nn" / name)


def load_target_map(settings: dict[str, Any], enc: str) -> dict[str, np.ndarray]:
    """Round 1's frozen maps (read-only)."""
    from experiments.plato_20261126.plato_metrics import l2_normalize
    spec = settings["r2"]["t1"]["target_maps"][enc]
    if spec == "m1_level18_on_monet2m":
        m1 = Path(settings["assets"]["monet_m1_dir"])
        d = R1_ROOT / "p1" / "frozen_m1_on_monet2m"
        return {
            "c_fine": l2_normalize(np.load(m1 / "levels" / "18" / "centroids.npy")),
            "w_fine": np.load(m1 / "map" / "world-18.npy").astype(np.float64),
            "c_coarse": l2_normalize(np.load(m1 / "levels" / "15" / "centroids.npy")),
            "w_coarse": np.load(m1 / "map" / "top-15.npy").astype(np.float64),
            "pos_ref": np.load(d / "pos_ref.f32.npy"),
            "pos_q": np.load(d / "pos_query.f32.npy"),
            "pos_anc": np.load(d / "pos_anchor_100k.f32.npy"),
            "pos_val": np.load(d / "pos_val.f32.npy"),
        }
    d = R1_ROOT / spec
    out = {}
    for f in ("c_coarse", "w_coarse", "c_fine", "w_fine"):
        out[f] = np.load(d / f"{f}.npy")
    for f in ("pos_ref", "pos_q", "pos_anc", "pos_val"):
        out[f] = np.load(d / f"{f}.f32.npy")
    return out


def cpu_ledger_for_unit(unit: str, step: str) -> None:
    out = subprocess.run(["systemctl", "--user", "show", unit, "-p", "CPUUsageNSec", "-p", "MemoryPeak"],
                         capture_output=True, text=True)
    vals = dict(l.split("=", 1) for l in out.stdout.strip().splitlines() if "=" in l)
    ns = vals.get("CPUUsageNSec", "0")
    ns = int(ns) if ns.isdigit() else 0
    ledger({"step": step, "accounting": "cpu_unit", "cpu_core_h": round(ns / 3.6e12, 5),
            "notes": f"systemd unit {unit}; MemoryPeak={vals.get('MemoryPeak')}"})
