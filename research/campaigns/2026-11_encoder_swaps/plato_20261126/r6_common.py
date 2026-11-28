"""Plato round 6 (plan-plato-round6-alttext-20261126.md): settings freeze, GPU lease, ledger, write guard.

Rounds 1-4 modules are imported and never modified; their output folders are read-only. Round 5
runs concurrently in the same code directory: its modules are NOT imported. `r4_common` is imported
first (it re-patches rounds 1-3 to round 4's writers); this module then re-patches every
writer/lease in rounds 1-4 to the round-6 versions (runtime attribute patch only), so no earlier
helper can write into an earlier round's folder or book GPU time against an earlier round's ledger.

The round-6 freeze is built by code from round 4's final freeze (80ec9fd55513...), the latest
earlier freeze this round depends on (round 3's translators and V1 scoring are inside it, and
round 4's top-three room list `r4.q2`).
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

R6_ROOT = Path("/data2/latent-basemap-research/plato-20261126-r6")
TMPDIR = R6_ROOT / "tmp"
TMPDIR.mkdir(parents=True, exist_ok=True)
# temporary files of every helper (numpy, torch, sklearn, subprocesses) go under the round's folder
os.environ["TMPDIR"] = str(TMPDIR)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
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
R2_ROOT = C2.R2_ROOT
R3_ROOT = R3.R3_ROOT
R4_ROOT = R4.R4_ROOT
R4_SETTINGS = R4.R4_SETTINGS
R4_FINAL_SHA_PREFIX = "80ec9fd55513"
R6_SETTINGS = R6_ROOT / "frozen-settings.json"
R6_LEDGER = R6_ROOT / "ledger.jsonl"
R6_CHANGES = R6_ROOT / "settings-changes.jsonl"
R6_COORD = Path("/home/enjalot/code/latent-labs/coordination/gpu-plato-r6-20261126.json")
R6_START_FILE = R6_ROOT / "start.json"
CAPTIONS = Path("/data2/latent-basemap-research/plato-20261126-captions/caption_original_250k.parquet")
PAIRS = Path("/data2/monet/neomme-pairs-250k/pairs.parquet")
GPU_CAP_GIB = 26.0
GPU_BUDGET_H = 1.5
CPU_BUDGET_H = 15.0
WALL_LIMIT_H = 4.0
DISK_CAP_GIB = 8.0
CPU_THREADS = 8
LEASE_WAIT_S = 3.0 * 3600  # fail-closed: waiting longer than this is a hard error, never a bypass
MAP19 = R3.MAP19
READ_ONLY_ROOTS = (
    "/data2/latent-basemap-research/plato-20261126/",
    "/data2/latent-basemap-research/plato-20261126-r2/",
    "/data2/latent-basemap-research/plato-20261126-r3/",
    "/data2/latent-basemap-research/plato-20261126-r4/",
    "/data2/latent-basemap-research/plato-20261126-r5/",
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
    if not str(p).startswith(str(R6_ROOT)):
        raise RuntimeError(f"HARD STOP: round 6 writes only under {R6_ROOT}: {p}")
    return p


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------
def load_round4_final() -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R4_SETTINGS)
    if not sha.startswith(R4_FINAL_SHA_PREFIX):
        raise SettingsMismatchError(f"round 4 final freeze hash {sha} does not start with {R4_FINAL_SHA_PREFIX}")
    return doc, sha


def r6_block(r4_sha: str) -> dict[str, Any]:
    """Every round-6 constant. Changing any value requires `write_r6_settings` (diff + log)."""
    return {
        "round4_final_settings_sha256": r4_sha,
        "plan": "/home/enjalot/code/latent-labs/guides/plan-plato-round6-alttext-20261126.md",
        "out_root": str(R6_ROOT),
        "h1": {
            "captions_parquet": str(CAPTIONS),
            "captions_sha256": file_sha256(CAPTIONS),
            "pairs_parquet": str(PAIRS),
            "normalise": "' '.join(s.split()) (whitespace only); a row has text iff the normalised string is non-empty; nothing else is changed",
            "expected_has_text": {"fit": 83189, "val": 13280, "heldout": 83100},
            "split": "round 1's P5-pre split (p5_pre/monet250k_split.npz): fit 100K, validation 16K, held-out 100K; scored rows = held-out rows with original text",
            "florence_text": "round 1's cached Qwen3 embedding of the stripped Florence-2 caption (monet250k_captions_stripped_qwen3.f16.npy); display text = strip_florence_prefix(caption)[:3000] as round 3",
            "qwen3_contract": "round 3 V2's Qwen3Embedder (round 1's document contract: bf16, left padding, max_seq_length 512, normalised, no prompt); checked on 128 held-out Florence captions against round 1's cache",
            "qwen3_contract_rows": 128,
            "qwen3_contract_min_cos": 0.995,
            "qwen3_batch": 128,
            "siglip_model": "google/siglip2-so400m-patch16-256",
            "siglip_text_contract": "round 1's (p5_pre): text.lower(), padding max_length, truncation, max_length 64, bf16, get_text_features, L2-normalised; checked on 128 held-out Florence captions against round 1's cache",
            "siglip_contract_min_cos": 0.995,
            "siglip_batch": 256,
            "arms_text_to_map": {
                "florence-plain": "round 3 V1 translators (v1/ckpt/cap2dino_cos_s{seed}.pt), unchanged",
                "florence-aug": "round 3 V2 truncation-augmented translators (v2/ckpt/cap2dino_cos_aug_s{seed}.pt), unchanged",
                "orig-trained": "round 2 T5 / round 3 V1 recipe (r2.t1, cos loss, ridge start fitted on the same training pairs, budget '100000') on the fit rows that have an original caption; early-stopped on the validation rows that have one (ValProbe on their image vectors)",
                "mixed-trained": "same recipe on every fit row's Florence caption plus every fit row's original caption where it has one (one pair per text); ridge start fitted on the same mixed pairs (alpha chosen on the mixed validation pairs); early stopping on the mean of two probes: validation Florence (16K) and validation original (rows with one)",
                "ridge-orig": "round 1's ridge-rescaled linear arm fitted on the fit rows' original captions (alpha on validation original captions), baseline",
                "ridge-florence": "round 3 V1's ridge start (saved inside v1/ckpt/cap2dino_cos_s42.pt), baseline on Florence text",
                "ctrl-shuffled-orig": "control: orig-trained recipe with image targets permuted (r2.t1.shuffle_seed), seed r2.t1.control_seed",
                "ctrl-shuffled-r3": "control: round 3 V1's shuffled-pair translator (v1/ckpt/cap2dino_cos_shuffled_s42.pt) applied to the text",
                "ctrl-random-image": "control: each scored row gets a random other scored row's image place (oracle placement permuted with random_image_seed over the 83,100 scored rows)",
            },
            "seeds": [42, 43, 44],
            "budget_key": "100000",
            "stall_rule": "round 3's (best checkpoint = step 0 -> rerun once with seed + 1000, reported)",
            "random_image_seed": 99173,
            "placement": "map's own rule: exact top-15 fine centroids by cosine (torch fp32 on GPU, TF32 off) then place_rows_ms10 with threads=8 (round 1 wrapper uses 12; thread count does not change the result, checked by the oracle re-placement)",
            "room_of_position": "room of the nearest map row in the raw 3D frame (round 3 V1)",
            "levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
            "six_room_n_neighbors": 5,
            "vote_k": 50,
            "vote_tops": [1, 3],
            "vote_method": "round 4 Q2 votes: summed cosine of the 50 nearest map rows (all 19.3M, exact, round 3's gallery code)",
            "restricted_gallery": "the 100,000 held-out images (round 3 V1's restricted gallery), queries = the 83,100 scored rows; room of a query = majority room of its 15 nearest gallery images (round 3), top-3 by votes of its 50 nearest gallery images",
            "retrieve_k": 15,
            "sources": "the parquet's `source` value as is",
            "length_bins_words": [[1, 4], [5, 10], [11, 25], [26, 1000000]],
            "length_basis": "word count of the normalised original caption (whitespace split); the same row strata are used for every arm and both texts",
            "n_boot": 1000,
            "rule_h1": {
                "measure": "e150_six (150-room level, right room or its five nearest; room of the landing point = nearest map row)",
                "line_pct": 60.0,
                "eligible_arms": ["florence-plain", "florence-aug", "orig-trained", "mixed-trained"],
                "reading": "met iff the best eligible arm's WORST seed reaches the line on original captions. Eligible arms are the trained translators placed by the map's rule (three seeds each); ridge is the linear baseline and siglip-retrieve a restricted-gallery reference, neither eligible (conservative: fewer chances). The baseline the plan names is the florence-trained transfer, reported first",
            },
            "rule_h2": {
                "measure": "e150_six on original captions",
                "line_pts": 5.0,
                "candidates": ["orig-trained", "mixed-trained"],
                "comparators": ["florence-plain", "florence-aug"],
                "reading": "met iff for some candidate: (candidate's worst seed) minus (the best seed of the better florence-trained translator) >= 5 points AND the paired caption-bootstrap 95% CI of that difference is clear of zero (lower bound > 0). Conservative: worst candidate seed vs best comparator seed",
                "ci_seed": 11,
            },
            "mixed_cost": {"line_pts": 1.0, "reading": "mixed-trained minus florence-plain on Florence text, e150_six, seed means; also worst mixed seed vs best plain seed; a drop of more than 1 point is a cost (measurement)"},
            "examples": {"n": 40, "seed": 20261126, "display_max_chars": 300,
                         "display_rule": "text shown as stored (original: whitespace-normalised; Florence: stripped as round 3); longer than display_max_chars is cut with a visible '[...]'; '|' escaped for markdown",
                         "landed_columns": ["florence-plain s42 on original", "orig-trained s42 on original", "florence-plain s42 on Florence"]},
        },
    }


def build_r6_settings_from_round4() -> tuple[dict[str, Any], dict[str, Any], str]:
    r4, r4_sha = load_round4_final()
    doc = copy.deepcopy(r4)
    doc["version"] = "plato-r6-20261126"
    doc["limits"]["gpu_stage_hours_max"] = GPU_BUDGET_H
    doc["limits"]["cpu_core_hours_max"] = CPU_BUDGET_H
    doc["limits"]["disk_new_gib_max"] = DISK_CAP_GIB
    doc["limits"]["wall_clock_hours_max"] = WALL_LIMIT_H
    doc["limits"]["cpu_max_threads"] = CPU_THREADS
    doc["r6"] = r6_block(r4_sha)
    return doc, r4, r4_sha


def write_r6_settings(doc: dict[str, Any], reason: str) -> str:
    R6_ROOT.mkdir(parents=True, exist_ok=True)
    if R6_SETTINGS.exists():
        prev, prev_sha = load_r6_settings(log_it=False)
        base_name = f"previous round-6 freeze {prev_sha[:12]}"
    else:
        prev, prev_sha = load_round4_final()
        base_name = f"round 4 final freeze {prev_sha[:12]}"
    diffs = [r for r in diff_settings_dicts(prev, doc) if r["status"] != "unchanged"]
    print(f"[r6_settings] diff vs {base_name}: {len(diffs)} leaf keys", flush=True)
    for row in diffs:
        print(f"  [{row['status']:7s}] {row['key']}: {row['old']!r} -> {row['new']!r}", flush=True)
    raw = _canonical_json_bytes(doc)
    sha = _sha256_bytes(raw)
    if R6_SETTINGS.exists():
        prev_raw = R6_SETTINGS.read_bytes()
        _atomic_write_bytes(R6_ROOT / "settings-archive" / f"frozen-settings.{_sha256_bytes(prev_raw)}.json", prev_raw)
    _atomic_write_bytes(R6_SETTINGS, raw)
    _atomic_write_bytes(R6_ROOT / "frozen-settings.json.sha256", f"{sha}  frozen-settings.json\n".encode())
    _atomic_write_bytes(R6_ROOT / "settings-archive" / f"frozen-settings.{sha}.json", raw)
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "old_sha256": prev_sha, "new_sha256": sha,
           "base": base_name, "changes": {r["key"]: [r["old"], r["new"]] for r in diffs}, "reason": reason}
    with open(R6_CHANGES, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"[r6_settings] wrote {R6_SETTINGS} sha256={sha}", flush=True)
    return sha


def load_r6_settings(log_it: bool = True) -> tuple[dict[str, Any], str]:
    doc, sha = ps.load_frozen_settings(R6_SETTINGS)
    if not str(doc.get("r6", {}).get("round4_final_settings_sha256", "")).startswith(R4_FINAL_SHA_PREFIX):
        raise SettingsMismatchError("round-6 freeze does not descend from round 4's final freeze")
    if log_it:
        print(f"[r6_settings] running under round-6 settings sha256={sha}", flush=True)
    return doc, sha


def assert_constants(settings: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    ps.assert_settings_constants(settings, expected, context=context)
    print(f"[r6_settings] {context}: {len(expected)} code constants match the freeze", flush=True)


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
    if not R6_START_FILE.exists():
        raise RuntimeError("round-6 start file missing")
    return float(json.loads(R6_START_FILE.read_text())["start_epoch"])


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
    used = dir_size_gib(R6_ROOT)
    if used > DISK_CAP_GIB:
        raise RuntimeError(f"HARD STOP: round-6 directory {used:.2f} GiB > {DISK_CAP_GIB} GiB")
    st["r6_dir_gib"] = round(used, 3)
    return st


def check_wall(limit_h: float = WALL_LIMIT_H) -> float:
    el = (time.time() - start_utc()) / 3600.0
    if el > limit_h:
        raise RuntimeError(f"HARD STOP: wall clock {el:.2f} h > {limit_h} h")
    return el


def check_cpu_budget() -> float:
    tot = 0.0
    if R6_LEDGER.exists():
        for line in R6_LEDGER.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("accounting") == "cpu_unit":
                    tot += float(rec.get("cpu_core_h", 0.0))
    if tot > CPU_BUDGET_H:
        raise RuntimeError(f"HARD STOP: CPU core-hours {tot:.2f} > {CPU_BUDGET_H}")
    return tot


def check_all(context: str = "") -> None:
    check_wall(); check_kernel_journal(); ps.check_kernel_alerts(); check_disk(); check_cpu_budget()


def gpu_used_h() -> float:
    if not R6_LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in R6_LEDGER.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("accounting") == "lease":
                tot += float(rec.get("gpu_h", 0.0))
    return tot


def ledger(rec: dict[str, Any]) -> None:
    rec = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
    R6_ROOT.mkdir(parents=True, exist_ok=True)
    with open(R6_LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


_LEASE_DEPTH = 0


def _write_coord(current: list[dict[str, Any]], notes: str, pending: list | None = None) -> None:
    doc = {"agent": "plato-r6-20261126", "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "current": current, "pending": pending or [], "requests": [], "responses": [], "notes": notes}
    _atomic_write_bytes(R6_COORD, (json.dumps(doc, indent=2) + "\n").encode())


@contextlib.contextmanager
def gpu_lease(job_id: str, desc: str, vram_gb: int = 20, *, timeout_s: float = LEASE_WAIT_S,
              poll_s: float = 15.0, **_ignored: Any) -> Iterator[dict[str, Any]]:
    """Round 4's fail-closed lease with round 6's ledger, coordination file and 1.5 h budget.
    Waits (fail-closed; timeout = hard error) on every sibling coordination file (round 5's
    included) and the basemap controller lock; checks kernel alerts, disk floors, wall clock;
    >= 1 GiB free GPU memory; 26 GiB per-process cap. Re-entrant within a process."""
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
        raise RuntimeError(f"HARD STOP: round-6 GPU stage-hours used {used:.3f} >= {GPU_BUDGET_H} ({job_id})")
    profile = "saturating" if vram_gb > 20 else ("moderate" if vram_gb >= 6 else "light")
    deadline = time.monotonic() + timeout_s
    basemap_fd = None
    waited = 0.0
    t_wait = time.monotonic()
    _write_coord([], f"waiting for the GPU: {job_id}",
                 pending=[{"job_id": job_id, "desc": desc, "gpu_profile": profile, "vram_gb": int(vram_gb),
                           "est_hours": 0.5, "earliest_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "priority": "normal"}])
    last_note = 0.0
    while True:
        others = _active_other_leases(R6_COORD)
        if R6_COORD.exists():
            try:
                own = json.loads(R6_COORD.read_text())
                for j in own.get("current") or []:
                    if int(j.get("pid", -1)) != os.getpid() and _pid_alive(j.get("pid")):
                        others.append({"file": R6_COORD.name, "agent": "plato-r6(other pid)", **j})
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        other_vram = sum(int(j.get("vram_gb", 0)) for j in others)
        # one GPU job at a time: any active job elsewhere is a conflict (stricter than the README)
        conflict = bool(others) or other_vram + vram_gb > 30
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
        if time.monotonic() - last_note > 600:
            log("lease", f"waiting for the GPU ({(time.monotonic() - t_wait) / 60:.0f} min): "
                         + "; ".join(f"{j.get('agent')}:{j.get('job_id', j.get('err'))}" for j in others))
            last_note = time.monotonic()
            check_wall()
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
    ledger({"step": f"lease-wait:{job_id}", "accounting": "wait", "wait_h": round(waited / 3600.0, 4)})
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
                    "notes": "wall time lease held; in-process torch peak"})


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
    """Route every round-1/2/3/4 helper that writes or leases to round 6's versions."""
    for mod in (C2, R3, R4):
        mod.assert_writable = assert_writable
        mod.write_result = write_result
        mod.ledger = ledger
        mod.gpu_lease = gpu_lease
        mod.gpu_free_guard = gpu_free_guard
        mod.check_wall = check_wall
        mod.check_kernel_journal = check_kernel_journal
        mod.cpu_ledger_for_unit = cpu_ledger_for_unit
        mod.check_all = check_all
    R3.save_npz = save_npz
    R4.save_npz = save_npz
    C2.redirect_round1_leases()
    from experiments.plato_20261126 import p1_docking, p2_scale_horizon, p5_pre_linear_ceiling
    for m in (p1_docking, p2_scale_horizon, p5_pre_linear_ceiling):
        if hasattr(m, "gpu_lease"):
            m.gpu_lease = gpu_lease
        if hasattr(m, "append_ledger"):
            m.append_ledger = lambda *a, **kw: None
    ps.gpu_lease = gpu_lease


_patch_earlier_writers()
