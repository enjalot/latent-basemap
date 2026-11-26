"""Plato round 3 (plan-plato-round3-20261126.md): settings freeze, GPU lease, ledger, write guard.

Round 1 and round 2 modules are imported and never modified. Their output folders are read-only.
Everything written here goes under R3_ROOT. The round-2 module `r2_common` is imported for its
loaders and translator helpers; its writing functions (`assert_writable`, `write_result`,
`ledger`, `gpu_lease`) are replaced at import time by the round-3 versions (runtime attribute
patch only), so no round-2 or round-1 helper can write into an earlier round's folder.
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
R2_SETTINGS = C2.R2_SETTINGS
R2_FINAL_SHA_PREFIX = "a3be3c4c"
R3_ROOT = Path("/data2/latent-basemap-research/plato-20261126-r3")
R3_SETTINGS = R3_ROOT / "frozen-settings.json"
R3_LEDGER = R3_ROOT / "ledger.jsonl"
R3_CHANGES = R3_ROOT / "settings-changes.jsonl"
R3_COORD = Path("/home/enjalot/code/latent-labs/coordination/gpu-plato-r3-20261126.json")
R3_START_FILE = R3_ROOT / "start.json"
GPU_CAP_GIB = 26.0
GPU_BUDGET_H = 6.0
WALL_LIMIT_H = 7.0
DISK_CAP_GIB = 25.0
MAP19 = Path("/data2/latent-basemap-research/ruler-20261109/m/hunt-monet")
WORLD = Path("/data2/hunt-lab/cluster/world-monet-v1-e3dbal")
READ_ONLY_ROOTS = (
    "/data2/latent-basemap-research/plato-20261126/",
    "/data2/latent-basemap-research/plato-20261126-r2/",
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
    if not str(p).startswith(str(R3_ROOT)):
        raise RuntimeError(f"HARD STOP: round 3 writes only under {R3_ROOT}: {p}")
    return p


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------
def load_round2_final() -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R2_SETTINGS)
    if not sha.startswith(R2_FINAL_SHA_PREFIX):
        raise SettingsMismatchError(f"round 2 final freeze hash {sha} does not start with {R2_FINAL_SHA_PREFIX}")
    return doc, sha


def r3_block(r2_sha: str) -> dict[str, Any]:
    """Every round-3 constant. Changing any value requires `write_r3_settings` (diff + log)."""
    return {
        "round2_final_settings_sha256": r2_sha,
        "plan": "/home/enjalot/code/latent-labs/guides/plan-plato-round3-20261126.md",
        "out_root": str(R3_ROOT),
        "translator_recipe": "round 2 T5: r2.t1 architecture/lr/batch/eval/patience, loss r2.t1.chosen_loss, budget key '100000', ridge start fit_ridge_rescaled(p5_pre.ridge_alphas)",
        "stall_rule": "a seed whose best checkpoint is step 0 is a stall: reported, and rerun once with seed + 1000 (cause recorded)",
        "v1": {
            "map_dir": str(MAP19),
            "fine_level": "18",
            "room_levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
            "room_of_position": "room label of the nearest map row in the map's raw 3D frame (map/raw.f32.npy); the oracle (an image's own vector re-placed) lands on its own row by construction",
            "room_of_position_alt_k": 15,
            "six_room_n_neighbors": 5,
            "room_center": "mean raw 3D position of the room's member rows",
            "room_radius": "median raw 3D distance of the room's member rows to the room center",
            "retrieve_k": 15,
            "retrieve_rule": "majority room label of the top-15 gallery rows by cosine (tie: the label of the best-ranked tied row); position for distances = top-1 row's raw position",
            "full_gallery": "all 19,334,153 map rows, pca768.f16.npy, fp16 matmul with fp32 accumulation on the GPU",
            "restricted_gallery": "the 100,000 held-out images (p5_pre test_idx)",
            "siglip_cache": "plato-20261126/cache/monet250k_siglip2_stripped_test100k_{img,txt}.f16.npy (round 1, raw SigLIP 2 vectors, test_idx order)",
            "controls": ["ctrl-shuffled-translator", "ctrl-random-image"],
            "random_image_seed": 99173,
            "rule_v1_l2_six_min": 0.50,
            "rule_v1_e150_six_min": 0.80,
            "rule_v1_reading": "translate-place six-room share, each of three translator seeds (worst seed decides)",
            "rule_v2_max_gap_pts": 5.0,
            "rule_v2_reading": "translate-place minus translate-retrieve (full gallery) >= -5 points on all four measures (room and six-room at both levels), every seed",
            "oracle_max_abs_pos_diff": 1e-3,
        },
        "v2": {
            "trunc_words": [3, 5, 10, 20],
            "first_sentence_regex": r"^(.+?[.!?])(\s|$)",
            "aug_prob": 0.5,
            "aug_min_words": 3,
            "aug_max_words": 20,
            "aug_prefixes_per_caption": 2,
            "aug_seed": 31337,
            "aug_val_probe": "round 2's frozen val probe (full validation captions), unchanged",
            "qwen3_contract_rows": 128,
            "qwen3_contract_min_cos": 0.995,
            "qwen3_batch": 128,
            "room_names": "proto-aux/names/world-monet-v1-e3dbal/sub/<c>/names.json clusters[j].name (top.json carries only tag labels; the Haiku names live in proto-aux)",
            "world_l2_labels": "/data2/hunt-lab/cluster/work/e3w/dbal/l2.i32.npy",
            "names_shuffle_seed": 4242,
            "pairs_budgets": [25000, 50000, 100000, 200000],
            "pairs_heldout": "p5_pre test_idx[:10000]",
            "pairs_pool": "all 250K rows minus test_idx[:10000] minus val_idx, in one random order (seed below); budgets are nested prefixes",
            "pairs_order_seed": 2026112640,
            "rule_v3_five_word_e150_six_min": 0.60,
        },
        "u3": {
            "pairs": [
                ["qwen3_onto_jina", "jina", "qwen3", "fw"],
                ["nomic_onto_jina", "jina", "nomic", "fw"],
                ["clip_onto_siglip2", "siglip2", "clip", "m2"],
                ["siglip2_onto_dino", "dino", "siglip2", "m2"],
                ["clip_onto_dino", "dino", "clip", "m2"],
            ],
            "membership": "each reference row's nearest fine centroid of map A in A's vectors (top-1)",
            "empty_centroids": "fine centroids with no reference member are dropped from the transferred set (no B vector exists)",
            "refit_epochs": [1, 3, 10],
            "refit_seeds": [42, 43, 44],
            "refit_unused_threshold": 0.0,
            "refit_unused_threshold_reason": "revival would move a centroid to new content while it keeps its 3D position; disabled so centroid identity is kept",
            "shuffle_seed": 8128,
            "room_ks": [150, 2000],
            "room_cut": "mass-weighted 3D k-means (sklearn, n_init 2, seed 0) on A's fine-centroid world positions, mass = reference members; room of a position = nearest room center",
            "ks": [15, 100, 400],
            "native_seeds": [42, 43, 44],
            "native_denominator": "max over the three native-B seeds (conservative)",
            "rule_u3_min_ratio": 0.90,
            "rule_u3_min_room_kept_150": 0.80,
            "rule_u3_max_median_move_radii": 1.0,
            "rule_u3_reading": "some transfer arm (no refit, or a refit epoch count) meets all lines for every refit seed",
        },
        "u4": {
            "pairs": [
                ["qwen3_to_jina", "qwen3", "jina", "fw"],
                ["jina_to_qwen3", "jina", "qwen3", "fw"],
                ["clip_to_siglip2", "clip", "siglip2", "m2"],
                ["siglip2_to_clip", "siglip2", "clip", "m2"],
            ],
            "native_rebuild_maps": {"qwen3": "p1/native_qwen3_map_s42", "jina": "p1/frozen_jina1m_map",
                                    "siglip2": "p1/native_siglip2_map_s42", "clip": "p1/native_clip_map_s42"},
            "rule": "round 2 U1 unchanged (r2.t2.rule_u1_min_ratio, r2.t2.rule_u1_max_native_drop_pts), random half (r2.t2.random_arrive_frac, r2.t2.manifest_seed), full-pool translator refit on non-arriving pairs-pool rows, three seeds, worst seed decides",
        },
        "x1": {
            "pairs": ["qwen3_to_jina", "siglip2_to_dino"],
            "cap_factor": 8,
            "max_steps": 96000,
            "max_epochs_full": 64,
            "seed": 42,
        },
    }


def build_r3_settings_from_round2() -> tuple[dict[str, Any], dict[str, Any], str]:
    r2, r2_sha = load_round2_final()
    doc = copy.deepcopy(r2)
    doc["version"] = "plato-r3-20261126"
    doc["limits"]["gpu_stage_hours_max"] = GPU_BUDGET_H
    doc["limits"]["cpu_core_hours_max"] = 40.0
    doc["limits"]["disk_new_gib_max"] = DISK_CAP_GIB
    doc["limits"]["wall_clock_hours_max"] = WALL_LIMIT_H
    doc["r3"] = r3_block(r2_sha)
    return doc, r2, r2_sha


def write_r3_settings(doc: dict[str, Any], reason: str) -> str:
    R3_ROOT.mkdir(parents=True, exist_ok=True)
    if R3_SETTINGS.exists():
        prev, prev_sha = load_r3_settings(log_it=False)
        base_name = f"previous round-3 freeze {prev_sha[:12]}"
    else:
        prev, prev_sha = load_round2_final()
        base_name = f"round 2 final freeze {prev_sha[:12]}"
    diffs = [r for r in diff_settings_dicts(prev, doc) if r["status"] != "unchanged"]
    print(f"[r3_settings] diff vs {base_name}: {len(diffs)} leaf keys", flush=True)
    for row in diffs:
        print(f"  [{row['status']:7s}] {row['key']}: {row['old']!r} -> {row['new']!r}", flush=True)
    raw = _canonical_json_bytes(doc)
    sha = _sha256_bytes(raw)
    if R3_SETTINGS.exists():
        prev_raw = R3_SETTINGS.read_bytes()
        _atomic_write_bytes(R3_ROOT / "settings-archive" / f"frozen-settings.{_sha256_bytes(prev_raw)}.json", prev_raw)
    _atomic_write_bytes(R3_SETTINGS, raw)
    _atomic_write_bytes(R3_ROOT / "frozen-settings.json.sha256", f"{sha}  frozen-settings.json\n".encode())
    _atomic_write_bytes(R3_ROOT / "settings-archive" / f"frozen-settings.{sha}.json", raw)
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "old_sha256": prev_sha, "new_sha256": sha,
           "base": base_name, "changes": {r["key"]: [r["old"], r["new"]] for r in diffs}, "reason": reason}
    with open(R3_CHANGES, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"[r3_settings] wrote {R3_SETTINGS} sha256={sha}", flush=True)
    return sha


def load_r3_settings(log_it: bool = True) -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R3_SETTINGS)
    if not str(doc.get("r3", {}).get("round2_final_settings_sha256", "")).startswith(R2_FINAL_SHA_PREFIX):
        raise SettingsMismatchError("round-3 freeze does not descend from round 2's final freeze")
    if log_it:
        print(f"[r3_settings] running under round-3 settings sha256={sha}", flush=True)
    return doc, sha


def load_settings_by_sha(sha: str) -> dict[str, Any]:
    cur, cur_sha = load_r3_settings(log_it=False)
    if cur_sha == sha:
        return cur
    p = R3_ROOT / "settings-archive" / f"frozen-settings.{sha}.json"
    raw = p.read_bytes()
    if _sha256_bytes(raw) != sha:
        raise SettingsMismatchError(f"archived settings {p} content hash mismatch")
    return json.loads(raw)


def assert_constants(settings: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    ps.assert_settings_constants(settings, expected, context=context)
    print(f"[r3_settings] {context}: {len(expected)} code constants match the freeze", flush=True)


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
    if not R3_START_FILE.exists():
        raise RuntimeError("round-3 start file missing")
    return float(json.loads(R3_START_FILE.read_text())["start_epoch"])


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
    used = dir_size_gib(R3_ROOT)
    if used > DISK_CAP_GIB:
        raise RuntimeError(f"HARD STOP: round-3 directory {used:.2f} GiB > {DISK_CAP_GIB} GiB")
    st["r3_dir_gib"] = round(used, 3)
    return st


def check_wall(limit_h: float = WALL_LIMIT_H) -> float:
    el = (time.time() - start_utc()) / 3600.0
    if el > limit_h:
        raise RuntimeError(f"HARD STOP: wall clock {el:.2f} h > {limit_h} h")
    return el


def check_all(context: str = "") -> None:
    check_wall(); check_kernel_journal(); ps.check_kernel_alerts(); check_disk()


def gpu_used_h() -> float:
    if not R3_LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in R3_LEDGER.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("accounting") == "lease":
                tot += float(rec.get("gpu_h", 0.0))
    return tot


def ledger(rec: dict[str, Any]) -> None:
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
    R3_ROOT.mkdir(parents=True, exist_ok=True)
    with open(R3_LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


_LEASE_DEPTH = 0


def _write_coord(current: list[dict[str, Any]], notes: str) -> None:
    doc = {"agent": "plato-r3-20261126", "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "current": current, "pending": [], "requests": [], "responses": [], "notes": notes}
    _atomic_write_bytes(R3_COORD, (json.dumps(doc, indent=2) + "\n").encode())


@contextlib.contextmanager
def gpu_lease(job_id: str, desc: str, vram_gb: int = 24, *, timeout_s: float = 1800.0,
              poll_s: float = 10.0, **_ignored: Any) -> Iterator[dict[str, Any]]:
    """Round 1/2's fail-closed lease with round 3's ledger, coordination file and 6.0 h budget.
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
        raise RuntimeError(f"HARD STOP: round-3 GPU stage-hours used {used:.3f} >= {GPU_BUDGET_H} ({job_id})")
    profile = "saturating" if vram_gb > 20 else ("moderate" if vram_gb >= 6 else "light")
    deadline = time.monotonic() + timeout_s
    basemap_fd = None
    while True:
        others = _active_other_leases(R3_COORD)
        if R3_COORD.exists():
            try:
                own = json.loads(R3_COORD.read_text())
                for j in own.get("current") or []:
                    if int(j.get("pid", -1)) != os.getpid() and _pid_alive(j.get("pid")):
                        others.append({"file": R3_COORD.name, "agent": "plato-r3(other pid)", **j})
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


def _patch_round2_writers() -> None:
    """Route every round-2 helper that writes or leases to round 3's versions."""
    C2.assert_writable = assert_writable
    C2.write_result = write_result
    C2.ledger = ledger
    C2.gpu_lease = gpu_lease
    C2.gpu_free_guard = gpu_free_guard
    C2.check_wall = check_wall
    C2.check_kernel_journal = check_kernel_journal
    C2.cpu_ledger_for_unit = cpu_ledger_for_unit
    C2.redirect_round1_leases()  # round-1 modules -> C2.gpu_lease (now round 3's), ledgers disabled
    from experiments.plato_20261126 import p1_docking, p2_scale_horizon, p5_pre_linear_ceiling
    for m in (p1_docking, p2_scale_horizon, p5_pre_linear_ceiling):
        if hasattr(m, "gpu_lease"):
            m.gpu_lease = gpu_lease
    ps.gpu_lease = gpu_lease


_patch_round2_writers()
