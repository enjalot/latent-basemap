"""Card014 arm trainer (per card014-weakened-scale.md). Identical recipe to card013 EXCEPT the radii are
sqrt(card013 radii) => existing Hook C kernel becomes d²/(r_i·r_j)^.5. Two arms only (baseline reused from
card013). NO core/sampler edit. Records loaded-module paths+hashes + git HEAD (pin at c0cd715). Output to
card014-train (never overwrites 013). Usage: run_card014_arm.py <actual_half|shuffled_half> <STEPS>
"""
import os, sys, time, json, hashlib, subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); from _paths import ensure_paths; ensure_paths()

SB = Path("/data/latent-basemap/sandbox")
CHAMPION = SB / "dino-arrival-t0/champion-bs16k/model.pt"
SUBD = Path("/data/latent-basemap/substrates/card010-adaptive")
SUB = SUBD / "substrate.f16.npy"; EDGES = SUBD / "edges-fixed15.npz"; INIT = SUBD / "init-card010.pt"
RADII = SB / "card014-radii"; OUTD = SB / "card014-train"; OC = SB / "overseer-codex"
SEED = 42; LR = 0.001; SNAPS = (20000, 30000, 40000, 60000); PINNED_COMMIT = "c0cd715"


def _sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
def _arr_sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _state_sha(model):
    h = hashlib.sha256()
    for k in sorted(model.state_dict()):
        h.update(k.encode()); h.update(model.state_dict()[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    arm = sys.argv[1]; steps = int(sys.argv[2]); assert arm in ("actual_half", "shuffled_half")
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    import basemap.pumap.parametric_umap.core as _core
    import basemap.pumap.parametric_umap.datasets.edge_list_dataset as _eld
    import torch
    OUTD.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert _sha(EDGES) == "d214a839b07113df", f"fixed15 edges sha mismatch: {_sha(EDGES)}"
    init_obj = torch.load(str(INIT), map_location="cpu", weights_only=False)
    init_state = init_obj["model_state"]; init_sha = init_obj["init_state_sha256"]
    assert init_sha == "589895f037d406ae", f"shared init sha mismatch: {init_sha}"
    rf = "r_actual_half.npy" if arm == "actual_half" else "r_shuffled_half.npy"
    radii = np.load(RADII / rf).astype(np.float32); radii_sha = _arr_sha(radii)
    assert radii.shape[0] == 300000 and np.isfinite(radii).all() and (radii > 0).all(), "radii invalid"
    githead = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    loaded = {"core": {"path": _core.__file__, "sha": _sha(_core.__file__)},
              "edge_list_dataset": {"path": _eld.__file__, "sha": _sha(_eld.__file__)},
              "run_card014_arm": {"path": __file__, "sha": _sha(__file__)}, "git_head": githead,
              "pinned_commit_prefix": PINNED_COMMIT, "at_pinned": githead.startswith(PINNED_COMMIT)}
    torch.manual_seed(SEED); np.random.seed(SEED)
    if dev == "cuda": torch.cuda.manual_seed_all(SEED); torch.cuda.reset_peak_memory_stats()

    pumap = ParametricUMAP.load(str(CHAMPION), device=dev); pumap.model = None
    pumap.learning_rate = LR; pumap.lr_schedule = "constant"; pumap.batch_size = 16384; pumap.warmup_steps = 0
    pumap.n_epochs = 10000; pumap._max_train_steps = steps; pumap.rankneg_window = 75000
    for a, v in (("anchor_ids_path", ""), ("anchor_hold_weight", 0.0), ("replay_bank_path", ""),
                 ("replay_weight", 0.0), ("deriv_bank_path", ""), ("deriv_weight", 0.0)):
        if hasattr(pumap, a): setattr(pumap, a, v)
    pumap._card013_radii = radii   # SAME Hook C attr; sqrt radii => half-strength

    X = np.asarray(np.load(SUB, mmap_mode="r"), np.float32); n = X.shape[0]
    SNAPDIR = OUTD / arm; SNAPDIR.mkdir(exist_ok=True)
    admission = {"schema": "card014-admission-2026-09-12", "arm": arm, "written_before_steps": True,
                 "shared_init_sha256": init_sha, "edges_sha": _sha(EDGES), "substrate_sha": _sha(SUB),
                 "lr": LR, "lr_schedule": "constant", "batch_size": 16384, "seed": SEED, "steps": steps,
                 "rankneg_window": 75000, "radii_file": str(RADII / rf), "radii_sha": radii_sha,
                 "radii_source": "sqrt(card013 " + ("r_actual" if arm == "actual_half" else "r_shuffled") + ")",
                 "kernel": "d2/(r_i*r_j)^0.5 (half-strength, detached)", "snapshots": list(SNAPS),
                 "loaded_modules": loaded, "n_rows": int(n)}
    (OUTD / f"admission-{arm}.json").write_text(json.dumps(admission, indent=1))

    t0 = time.time()
    pumap.fit(X, precomputed_edges_path=str(EDGES), random_state=SEED, verbose=False,
              warm_start_state=init_state, snapshot_steps=SNAPS, snapshot_dir=str(SNAPDIR))
    wall = time.time() - t0
    ts = dict(getattr(pumap, "_train_stats", {}) or {})
    exec_steps = int(ts.get("executed_iters", 0)); assert exec_steps == steps, f"{exec_steps} != {steps}"
    assert abs(ts.get("lr_used_min", 0) - LR) < 1e-12 and abs(ts.get("lr_used_max", 0) - LR) < 1e-12, "LR not constant .001"
    assert getattr(pumap, "warm_start_sha256", None) == init_sha, "warm-start != shared init"
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None
    coords = np.asarray(pumap.transform(X, batch_size=8192), np.float32)
    np.save(OUTD / f"coords-{arm}.npy", coords); pumap.save(str(OUTD / f"model-{arm}.pt"))
    man = {"schema": "card014-arm-2026-09-12", "arm": arm, "n": int(n), "executed_steps": exec_steps,
           "shared_init_sha256": init_sha, "trained_sha256": _state_sha(pumap.model),
           "lr_used_min": ts.get("lr_used_min"), "lr_used_max": ts.get("lr_used_max"),
           "radii_sha": radii_sha, "kernel": admission["kernel"], "snapshots": list(SNAPS),
           "loaded_modules": loaded, "train_wall_s": round(wall, 1),
           "it_per_s": round(exec_steps / wall, 2) if wall > 0 else None, "peak_vram_gb": peak,
           "stop_reason": ts.get("stop_reason"), "train_stats": ts}
    (OUTD / f"manifest-{arm}.json").write_text(json.dumps(man, indent=1))
    print(f"[card014 {arm}] steps={exec_steps} {wall:.0f}s vram={peak}GB kernel={admission['kernel']} git={githead[:10]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
