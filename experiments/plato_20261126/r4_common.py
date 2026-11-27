"""Plato round 4 (plan-plato-round4-20261126.md): settings freeze, GPU lease, ledger, write guard.

Rounds 1-3 modules are imported and never modified; their output folders are read-only. Everything
written here goes under R4_ROOT. `r3_common` is imported for its helpers; it patches round 2's
writers to round 3's versions at import, and this module then re-patches every writer/lease in
rounds 1-3 to the round-4 versions (runtime attribute patch only), so no earlier helper can write
into an earlier round's folder or book GPU time against an earlier round's ledger.
"""
from __future__ import annotations

import contextlib
import copy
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
from experiments.plato_20261126 import r2_common as C2  # noqa: E402
from experiments.plato_20261126 import r3_common as R3  # noqa: E402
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
R2_ROOT = C2.R2_ROOT
R3_ROOT = R3.R3_ROOT
R3_SETTINGS = R3.R3_SETTINGS
R3_FINAL_SHA_PREFIX = "a0c0344660a9"
R4_ROOT = Path("/data2/latent-basemap-research/plato-20261126-r4")
R4_SETTINGS = R4_ROOT / "frozen-settings.json"
R4_LEDGER = R4_ROOT / "ledger.jsonl"
R4_CHANGES = R4_ROOT / "settings-changes.jsonl"
R4_COORD = Path("/home/enjalot/code/latent-labs/coordination/gpu-plato-r4-20261126.json")
R4_START_FILE = R4_ROOT / "start.json"
GPU_CAP_GIB = 26.0
GPU_BUDGET_H = 5.0
CPU_BUDGET_H = 40.0
WALL_LIMIT_H = 6.0
DISK_CAP_GIB = 25.0
MAP19 = R3.MAP19
READ_ONLY_ROOTS = (
    "/data2/latent-basemap-research/plato-20261126/",
    "/data2/latent-basemap-research/plato-20261126-r2/",
    "/data2/latent-basemap-research/plato-20261126-r3/",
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
    if not str(p).startswith(str(R4_ROOT)):
        raise RuntimeError(f"HARD STOP: round 4 writes only under {R4_ROOT}: {p}")
    return p


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------
def load_round3_final() -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R3_SETTINGS)
    if not sha.startswith(R3_FINAL_SHA_PREFIX):
        raise SettingsMismatchError(f"round 3 final freeze hash {sha} does not start with {R3_FINAL_SHA_PREFIX}")
    return doc, sha


def r4_block(r3_sha: str) -> dict[str, Any]:
    """Every round-4 constant. Changing any value requires `write_r4_settings` (diff + log)."""
    return {
        "round3_final_settings_sha256": r3_sha,
        "plan": "/home/enjalot/code/latent-labs/guides/plan-plato-round4-20261126.md",
        "out_root": str(R4_ROOT),
        "l1": {
            "pairs": [
                ["qwen3_onto_jina", "jina", "qwen3", "fw"],
                ["nomic_onto_jina", "jina", "nomic", "fw"],
                ["clip_onto_siglip2", "siglip2", "clip", "m2"],
                ["siglip2_onto_dino", "dino", "siglip2", "m2"],
                ["clip_onto_dino", "dino", "clip", "m2"],
            ],
            "levels_fine_to_coarse": ["keep-fine", "keep-coarse", "keep-rooms"],
            "keep_fine": "round 3 U3 `transfer` (r3.u3.membership, r3.u3.empty_centroids), rerun",
            "keep_coarse": "A's coarse centroids keep members (each reference row's nearest A coarse centroid in A's vectors) and 3D positions; vector = normalised mean of members' B vectors; empty coarse centroids dropped. B's own fine centroids: round 1's native-map e-means (_plato_gpu_emeans, 5 epochs, seed+1000 as round 1's fine level) on B's reference vectors, count = A's fine count; chained among the transferred coarse centroids by round 1's chain rule (top-15 coarse parents by cosine in B, chain_step rfrac 0.45, K 15); rows placed by the map's rule (top-15 fine, micro_source10)",
            "keep_rooms": "A's rooms at the 150 level (round 3's 3D cut: r3.u3.room_cut) are kept: a row's room is the room of its A position. Inside each room, B's coarse and fine centroids are fitted on the room's reference rows (round 1's e-means, 5 epochs; counts = round(A's count x room's share of reference rows), floors below), the coarse centroids are laid out by round 1's top-level recipe (cuML UMAP 3D, n_neighbors 15, min_dist 0.1, cosine, spectral init, seed), fine centroids chained (top-15 coarse parents of the same room, chain_step 0.45, K 15), the room's rows (reference and query rows whose A position is in the room) placed among the room's fine centroids by the map's rule, and the room's layout scaled isotropically and translated so its rows' median distance to their mean equals the room's radius on A and their mean equals the room's center on A (placement is similarity-equivariant; checked)",
            "keep_rooms_k": 150,
            "keep_rooms_coarse_floor": 16,
            "keep_rooms_coarse_floor_reason": "UMAP n_neighbors 15 and K 15 chain parents need at least 16 coarse centroids in a room; rooms hitting the floor are counted in the results",
            "keep_rooms_fine_floor_factor": 2,
            "keep_rooms_fine_floor_reason": "round 1's map builder keeps k_fine >= 2 k_coarse",
            "keep_rooms_query_rule": "primary: query rows keep their A room like every other row (all rows are re-embedded in an upgrade); sensitivity: queries placed among the union of all rooms' fine centroids by the map's rule",
            "seeds": [42, 43, 44],
            "emeans_epochs": 5,
            "fine_seed_offset": 1000,
            "umap": {"n_components": 3, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "init": "spectral"},
            "chain_rfrac": 0.45,
            "chain_K": 15,
            "control": "each keep-* arm with its kept membership (fine, coarse or room labels) permuted across reference rows (and, for keep-rooms, query rows) with shuffle_seed; one control per arm, the arm's first seed",
            "shuffle_seed": 8128,
            "room_ks": [150, 2000],
            "ks": [15, 100, 400],
            "native_seeds": [42, 43, 44],
            "native_denominator": "max over the three native-B seeds (round 3's)",
            "rule_l1_min_ratio": 0.90,
            "rule_l1_min_room_kept_150": 0.80,
            "rule_l1_max_median_move_radii": 1.0,
            "rule_l1_reading": "a level passes for a pair if its arm meets every line on every seed (round 3's U3 lines, measured exactly as round 3); keep-rooms' stability clause is applied as measured but is not informative (membership kept by construction)",
            "border_k": 15,
            "border_rule": "query is 'inside' when all of its 15 true B-nearest reference rows share one 150-room room (rooms = A-room labels of those rows); otherwise 'spanning'",
        },
        "q1": {
            "min_rows_for_step2": 5000,
            "search": "this machine only; no downloads; MONET metadata/manifests/pool url shards and any other candidate on /data, /data2, /archive, /home",
            "fallback": "room names (round 3 V2) by name length (words) and by room size (members), both translators, three seeds",
            "name_len_bins": [[1, 2], [3, 3], [4, 4], [5, 6], [7, 100]],
            "room_size_quantiles": 4,
        },
        "q2": {
            "vote_k": 50,
            "vote_weight": "cosine similarity of the map row to the translated caption vector (fp16 GEMM, fp32 accumulation); a room's score = sum of its rows' weights among the 50 nearest map rows (all 19.3M rows, exact)",
            "dist_method": "rank rooms by distance from the landing point (map's own placement) to room centers (mean raw 3D position of the room's rows)",
            "tops": [1, 3, 5],
            "levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
            "union": "union of the top-n rooms of the two methods (list length up to 2n; mean length reported)",
            "primary_method": "votes",
            "primary_method_reason": "pre-registered before results: the plan lists votes first; the rule is decided on one method so a second method is not a second chance",
            "full_caption_translators": ["plain (V1)", "augmented (V2)"],
            "full_caption_reading": "the rule must be met by both translators on full captions, every seed (conservative: the plan's parenthetical may bind to prefixes only)",
            "prefix_words": [5, 10],
            "rule_q2_top3_e150_min": 0.85,
            "rule_q2_top3_l2_min": 0.65,
            "controls": ["shuffled-pair translator (V1's ctrl, full captions)", "three largest rooms by mass"],
            "baseline": "ridge (V1's ridge-place start, full captions)",
        },
    }


def build_r4_settings_from_round3() -> tuple[dict[str, Any], dict[str, Any], str]:
    r3, r3_sha = load_round3_final()
    doc = copy.deepcopy(r3)
    doc["version"] = "plato-r4-20261126"
    doc["limits"]["gpu_stage_hours_max"] = GPU_BUDGET_H
    doc["limits"]["cpu_core_hours_max"] = CPU_BUDGET_H
    doc["limits"]["disk_new_gib_max"] = DISK_CAP_GIB
    doc["limits"]["wall_clock_hours_max"] = WALL_LIMIT_H
    doc["r4"] = r4_block(r3_sha)
    return doc, r3, r3_sha


def write_r4_settings(doc: dict[str, Any], reason: str) -> str:
    R4_ROOT.mkdir(parents=True, exist_ok=True)
    if R4_SETTINGS.exists():
        prev, prev_sha = load_r4_settings(log_it=False)
        base_name = f"previous round-4 freeze {prev_sha[:12]}"
    else:
        prev, prev_sha = load_round3_final()
        base_name = f"round 3 final freeze {prev_sha[:12]}"
    diffs = [r for r in diff_settings_dicts(prev, doc) if r["status"] != "unchanged"]
    print(f"[r4_settings] diff vs {base_name}: {len(diffs)} leaf keys", flush=True)
    for row in diffs:
        print(f"  [{row['status']:7s}] {row['key']}: {row['old']!r} -> {row['new']!r}", flush=True)
    raw = _canonical_json_bytes(doc)
    sha = _sha256_bytes(raw)
    if R4_SETTINGS.exists():
        prev_raw = R4_SETTINGS.read_bytes()
        _atomic_write_bytes(R4_ROOT / "settings-archive" / f"frozen-settings.{_sha256_bytes(prev_raw)}.json", prev_raw)
    _atomic_write_bytes(R4_SETTINGS, raw)
    _atomic_write_bytes(R4_ROOT / "frozen-settings.json.sha256", f"{sha}  frozen-settings.json\n".encode())
    _atomic_write_bytes(R4_ROOT / "settings-archive" / f"frozen-settings.{sha}.json", raw)
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "old_sha256": prev_sha, "new_sha256": sha,
           "base": base_name, "changes": {r["key"]: [r["old"], r["new"]] for r in diffs}, "reason": reason}
    with open(R4_CHANGES, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"[r4_settings] wrote {R4_SETTINGS} sha256={sha}", flush=True)
    return sha


def load_r4_settings(log_it: bool = True) -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R4_SETTINGS)
    if not str(doc.get("r4", {}).get("round3_final_settings_sha256", "")).startswith(R3_FINAL_SHA_PREFIX):
        raise SettingsMismatchError("round-4 freeze does not descend from round 3's final freeze")
    if log_it:
        print(f"[r4_settings] running under round-4 settings sha256={sha}", flush=True)
    return doc, sha


def load_settings_by_sha(sha: str) -> dict[str, Any]:
    cur, cur_sha = load_r4_settings(log_it=False)
    if cur_sha == sha:
        return cur
    p = R4_ROOT / "settings-archive" / f"frozen-settings.{sha}.json"
    raw = p.read_bytes()
    if _sha256_bytes(raw) != sha:
        raise SettingsMismatchError(f"archived settings {p} content hash mismatch")
    return json.loads(raw)


def assert_constants(settings: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    ps.assert_settings_constants(settings, expected, context=context)
    print(f"[r4_settings] {context}: {len(expected)} code constants match the freeze", flush=True)


def write_result(path: Path, payload: dict[str, Any], settings: dict[str, Any], sha: str) -> None:
    assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ps.write_json_result(Path(path), payload, settings, sha)


def save_npz(path: Path, **arrays: Any) -> None:
    assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


# ---------------------------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------------------------
def start_utc() -> float:
    if not R4_START_FILE.exists():
        raise RuntimeError("round-4 start file missing")
    return float(json.loads(R4_START_FILE.read_text())["start_epoch"])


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
    used = dir_size_gib(R4_ROOT)
    if used > DISK_CAP_GIB:
        raise RuntimeError(f"HARD STOP: round-4 directory {used:.2f} GiB > {DISK_CAP_GIB} GiB")
    st["r4_dir_gib"] = round(used, 3)
    return st


def check_wall(limit_h: float = WALL_LIMIT_H) -> float:
    el = (time.time() - start_utc()) / 3600.0
    if el > limit_h:
        raise RuntimeError(f"HARD STOP: wall clock {el:.2f} h > {limit_h} h")
    return el


def check_all(context: str = "") -> None:
    check_wall(); check_kernel_journal(); ps.check_kernel_alerts(); check_disk()


def gpu_used_h() -> float:
    if not R4_LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in R4_LEDGER.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("accounting") == "lease":
                tot += float(rec.get("gpu_h", 0.0))
    return tot


def ledger(rec: dict[str, Any]) -> None:
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
    R4_ROOT.mkdir(parents=True, exist_ok=True)
    with open(R4_LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


_LEASE_DEPTH = 0


def _write_coord(current: list[dict[str, Any]], notes: str) -> None:
    doc = {"agent": "plato-r4-20261126", "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "current": current, "pending": [], "requests": [], "responses": [], "notes": notes}
    _atomic_write_bytes(R4_COORD, (json.dumps(doc, indent=2) + "\n").encode())


@contextlib.contextmanager
def gpu_lease(job_id: str, desc: str, vram_gb: int = 24, *, timeout_s: float = 1800.0,
              poll_s: float = 10.0, **_ignored: Any) -> Iterator[dict[str, Any]]:
    """Round 3's fail-closed lease with round 4's ledger, coordination file and 5.0 h budget.
    Waits (fail-closed, timeout = hard error) on sibling coordination files and the basemap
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
        raise RuntimeError(f"HARD STOP: round-4 GPU stage-hours used {used:.3f} >= {GPU_BUDGET_H} ({job_id})")
    profile = "saturating" if vram_gb > 20 else ("moderate" if vram_gb >= 6 else "light")
    deadline = time.monotonic() + timeout_s
    basemap_fd = None
    while True:
        others = _active_other_leases(R4_COORD)
        if R4_COORD.exists():
            try:
                own = json.loads(R4_COORD.read_text())
                for j in own.get("current") or []:
                    if int(j.get("pid", -1)) != os.getpid() and _pid_alive(j.get("pid")):
                        others.append({"file": R4_COORD.name, "agent": "plato-r4(other pid)", **j})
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
    free = get_gpu_free_gib()
    if free < 1.0:
        raise RuntimeError(f"HARD STOP: GPU free memory {free:.2f} GiB < 1.0 GiB ({context})")


def cpu_ledger_for_unit(unit: str, step: str) -> None:
    out = subprocess.run(["systemctl", "--user", "show", unit, "-p", "CPUUsageNSec", "-p", "MemoryPeak"],
                         capture_output=True, text=True)
    vals = dict(l.split("=", 1) for l in out.stdout.strip().splitlines() if "=" in l)
    ns = vals.get("CPUUsageNSec", "0")
    ns = int(ns) if ns.isdigit() else 0
    ledger({"step": step, "accounting": "cpu_unit", "cpu_core_h": round(ns / 3.6e12, 5),
            "notes": f"systemd unit {unit}; MemoryPeak={vals.get('MemoryPeak')}"})


def _patch_earlier_writers() -> None:
    """Route every round-1/2/3 helper that writes or leases to round 4's versions."""
    for mod in (C2, R3):
        mod.assert_writable = assert_writable
        mod.write_result = write_result
        mod.ledger = ledger
        mod.gpu_lease = gpu_lease
        mod.gpu_free_guard = gpu_free_guard
        mod.check_wall = check_wall
        mod.check_kernel_journal = check_kernel_journal
        mod.cpu_ledger_for_unit = cpu_ledger_for_unit
    R3.save_npz = save_npz
    R3.check_all = check_all
    C2.redirect_round1_leases()  # round-1 modules -> C2.gpu_lease (now round 4's), ledgers disabled
    from experiments.plato_20261126 import p1_docking, p2_scale_horizon, p5_pre_linear_ceiling
    for m in (p1_docking, p2_scale_horizon, p5_pre_linear_ceiling):
        if hasattr(m, "gpu_lease"):
            m.gpu_lease = gpu_lease
        if hasattr(m, "append_ledger"):
            m.append_ledger = lambda *a, **kw: None
    ps.gpu_lease = gpu_lease


_patch_earlier_writers()
