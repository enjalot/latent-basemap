"""Card-004 update step (matched anchored/unanchored). A card-004 copy of p_evolbench_lambda's mechanism with ONE
change: the anchor block is gated on w>0, so the SAME code path serves both arms — anchored (w>0: sparse anchor set)
and unanchored (w=0: no anchor_ids_path, avoiding core.py:1667's ids+weight<=0 guard). Everything else identical
(warm-start S0, FINAL graph, seed, budget, LR), and the hold sampler uses a dedicated hold_gen (core.py:1748) so
the edge/negative stream is IDENTICAL across arms — a clean single variable. GPU.

Env: EVOLBENCH_LAMBDA_HEAD (S0 model.pt) EVOLBENCH_LAMBDA_EDGES (FINAL graph) EVOLBENCH_LAMBDA_ANCHOR (anchor.npz)
EVOLBENCH_LAMBDA_TRANCHE_PATHS (update substrate .npy, comma-sep) EVOLBENCH_LAMBDA_OUTD EVOLBENCH_LAMBDA_TAG
EVOLBENCH_LAMBDA_MAXSTEPS EVOLBENCH_LAMBDA_SEED. Usage: run_jina_update.py <w> <n_epochs>
"""
import os, sys, time, json, hashlib
from pathlib import Path
import numpy as np

HEAD = Path(os.environ["EVOLBENCH_LAMBDA_HEAD"]); EDGES = Path(os.environ["EVOLBENCH_LAMBDA_EDGES"])
ANCHOR = Path(os.environ.get("EVOLBENCH_LAMBDA_ANCHOR", "")); OUTD = Path(os.environ["EVOLBENCH_LAMBDA_OUTD"])
TRANCHE = os.environ["EVOLBENCH_LAMBDA_TRANCHE_PATHS"]; SEED = int(os.environ.get("EVOLBENCH_LAMBDA_SEED", "42"))


def _norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def _state_hash(model):
    h = hashlib.sha256()
    for k in sorted(model.state_dict()):
        h.update(k.encode()); h.update(model.state_dict()[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    w = float(sys.argv[1]); n_epochs = int(sys.argv[2])
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from _paths import ensure_paths; ensure_paths()
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    import torch
    OUTD.mkdir(parents=True, exist_ok=True)
    for f in ([HEAD, EDGES] + ([ANCHOR] if w > 0 else [])):
        if not Path(f).exists():
            raise SystemExit(f"missing prerequisite: {f}")
    torch.manual_seed(SEED); np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    pumap = ParametricUMAP.load(str(HEAD), device="cuda")
    warm_hash = _state_hash(pumap.model)
    warm_state = {k: v.detach().clone() for k, v in pumap.model.state_dict().items()}
    pumap.model = None                                   # edge-list admission guard; warm_state injected post-admission
    if w > 0:                                            # ANCHORED arm only — else clean unanchored fine-tune
        pumap.anchor_ids_path = str(ANCHOR); pumap.anchor_hold_weight = w
        pumap.anchor_hold_fraction = 0.05; pumap.anchor_holdout_fraction = 0.10
        pumap.anchored_init = "none"; pumap.anchored_init_path = ""
    else:
        pumap.anchor_ids_path = ""; pumap.anchor_hold_weight = 0.0
    pumap.batch_size = 16384; pumap.n_epochs = max(n_epochs, 50); pumap.warmup_steps = 0
    pumap._max_train_steps = int(os.environ.get("EVOLBENCH_LAMBDA_MAXSTEPS", "140000"))

    # MEMORY GUARD (card-005 review): a prenormalized substrate skips _norm (avoids the ~44GB transient the
    # all-array concatenate->_norm path spikes to on 2.4M x1536). Single bounded f32 representation; same
    # preprocessing as training/score. Set PRENORMED=1 for L2=1.0-on-disk substrates (DINO/CLIP columns).
    _paths = [p for p in TRANCHE.split(",") if p]
    X = np.asarray(np.load(_paths[0], mmap_mode="r"), np.float32) if len(_paths) == 1 \
        else np.concatenate([np.asarray(np.load(p, mmap_mode="r"), np.float32) for p in _paths])
    if os.environ.get("PRENORMED") != "1":
        X = _norm(X)
    n = X.shape[0]; t0 = time.time()
    pumap.fit(X, precomputed_edges_path=str(EDGES), random_state=SEED, verbose=False, warm_start_state=warm_state)
    wall = time.time() - t0; trained_hash = _state_hash(pumap.model)
    coords = np.asarray(pumap.transform(X, batch_size=8192), np.float32)
    tag = os.environ.get("EVOLBENCH_LAMBDA_TAG", f"w{w:g}")
    np.save(OUTD / f"coords-{tag}.npy", coords); pumap.save(str(OUTD / f"model-{tag}.pt"))
    for attr, nm in (("anchor_holdout_ids_", "anchor_holdout_ids"), ("anchor_ids_", "anchor_active_ids")):
        v = getattr(pumap, attr, None)
        if v is not None:
            np.save(OUTD / f"{nm}-{tag}.npy", np.asarray(v))
    r = np.linalg.norm(coords.astype(np.float64) - np.median(coords, 0), axis=1)
    man = {"schema": "card004-update-2026-09-10", "tag": tag, "w": w, "n": int(n),
           "max_train_steps": pumap._max_train_steps, "batch_size": 16384, "seed": SEED, "train_wall_s": round(wall, 1),
           "warm_start_hash": warm_hash, "trained_hash": trained_hash, "warm_start_changed": bool(warm_hash != trained_hash),
           "anchored": bool(w > 0), "head": str(HEAD), "edges": str(EDGES), "anchor": str(ANCHOR) if w > 0 else None,
           "coords_p50_radius": round(float(np.percentile(r, 50)), 3)}
    (OUTD / f"manifest-{tag}.json").write_text(json.dumps(man, indent=1))
    print(f"[update {tag}] w={w} n={n:,} {wall:.0f}s changed={warm_hash!=trained_hash} p50r={np.percentile(r,50):.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
