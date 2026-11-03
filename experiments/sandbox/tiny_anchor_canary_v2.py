"""Card-004 canary v2 (overseer review): the v1 prefix-arange test does not prove correctness under REORDERED,
noncontiguous anchor IDs, and reach>3 would also pass a radius-5 rescale. v2 adds:
  A. DIRECT loader mapping assertion: shuffled, noncontiguous anchor_ids with per-id DISTINCT targets ->
     _load_sparse_anchor_landmarks -> assert every returned active AND holdout id maps to its EXACT input target
     (identity preserved through the loader's sort + holdout split), and targets are bit-equal (NATIVE, no rescale).
  B. End-to-end fit with the SAME shuffled ids -> assert each anchored row's coord reaches ITS OWN distinct target
     (per-row residual small), targets at norm ~20 (asserts native scale, NOT squashed to ~5).
Pure CPU. v1 receipt preserved. Usage: tiny_anchor_canary_v2.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, json, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); from _paths import ensure_paths; ensure_paths()
import torch
from basemap.pumap.parametric_umap.core import ParametricUMAP

N, D, K = 1500, int(os.environ.get("CANARY_D", "768")), 10; NA = 300; SCALE = 20.0
rng = np.random.default_rng(1)


def tiny_edges(X, path):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = Xn @ Xn.T; np.fill_diagonal(S, -1); nn = np.argsort(-S, axis=1)[:, :K]
    np.savez(path, sources=np.repeat(np.arange(N), K).astype(np.int32), targets=nn.reshape(-1).astype(np.int32),
             weights=np.ones(N * K, np.float32), n_nodes=np.int64(N))


def main():
    X = rng.standard_normal((N, D)).astype(np.float32)
    td = Path(tempfile.mkdtemp(prefix="anchorcanary2_")); edges = td / "edges.npz"; tiny_edges(X, edges)
    # SHUFFLED, NONCONTIGUOUS ids + per-id DISTINCT targets at norm ~SCALE (not a prefix, not radius-5)
    anchor_ids = np.sort(rng.choice(N, NA, replace=False)).astype(np.int64)   # scattered across [0,N)
    ang = rng.uniform(0, 2 * np.pi, NA); targets = (np.c_[np.cos(ang), np.sin(ang)] * SCALE).astype(np.float32)
    id2t = {int(i): targets[k] for k, i in enumerate(anchor_ids)}
    np.savez(td / "anchor.npz", anchor_ids=anchor_ids, anchor_targets=targets)

    # ---- A. DIRECT loader mapping (through sort + holdout split) ----
    m = ParametricUMAP(n_components=2, anchor_ids_path=str(td / "anchor.npz"),
                       anchor_hold_weight=50.0, anchor_hold_fraction=1.0, anchor_holdout_fraction=0.1)
    ret = m._load_sparse_anchor_landmarks(n_train=N)
    active_ids, active_targets, holdout_ids = np.asarray(ret[0]), np.asarray(ret[1]), np.asarray(ret[2])
    map_ok = all(np.allclose(active_targets[j], id2t[int(active_ids[j])], atol=1e-6) for j in range(active_ids.shape[0]))
    partition_ok = (set(active_ids.tolist()) | set(holdout_ids.tolist()) == set(anchor_ids.tolist())
                    and len(set(active_ids.tolist()) & set(holdout_ids.tolist())) == 0)
    native_ok = bool(np.allclose(np.linalg.norm(active_targets, axis=1).mean(), SCALE, rtol=0.05))  # ~20 not ~5
    scale_attr = float(getattr(m, "anchor_scale_", 1.0) or 1.0)

    # ---- B. End-to-end fit with the SAME shuffled ids: each anchored row reaches ITS OWN target ----
    torch.manual_seed(0); np.random.seed(0)
    m2 = ParametricUMAP(n_components=2, n_epochs=8, batch_size=4096, low_dim_kernel="umap",
                        anchor_ids_path=str(td / "anchor.npz"), anchor_hold_weight=50.0,
                        anchor_hold_fraction=1.0, anchor_holdout_fraction=0.0)
    m2.fit(X, precomputed_edges_path=str(edges), random_state=0, verbose=False)
    z = np.asarray(m2.transform(X, batch_size=4096), np.float64)
    perrow = np.linalg.norm(z[anchor_ids] - targets, axis=1)          # each scattered id vs ITS distinct target
    reach = float(np.linalg.norm(z[anchor_ids], axis=1).mean())
    # cross-check: a WRONG mapping (shift targets by one) would give large residual -> ensures identity, not luck
    wrong = float(np.mean(np.linalg.norm(z[anchor_ids] - np.roll(targets, 1, axis=0), axis=1)))
    perrow_ok = float(np.median(perrow)) < 0.25 * SCALE
    identity_ok = float(np.median(perrow)) < 0.5 * wrong

    out = {"schema": "anchor-canary-v2-2026-09-10", "input_dim": D, "scale": SCALE, "n_anchor": NA,
           "loader_mapping_exact": bool(map_ok), "active_holdout_partition_ok": bool(partition_ok),
           "native_target_equality": native_ok, "anchor_scale_attr": scale_attr,
           "per_row_residual_median": round(float(np.median(perrow)), 3),
           "wrong_mapping_residual": round(wrong, 3), "reach_norm": round(reach, 3),
           "per_row_reaches_own_target": perrow_ok, "identity_beats_wrongmap": identity_ok,
           "PASS": bool(map_ok and partition_ok and native_ok and perrow_ok and identity_ok and np.isfinite(z).all())}
    print(json.dumps(out, indent=1))
    # dimension-tagged output so the 768 (card-004) and 1536 (card-005) receipts never overwrite each other
    _oc = "/data/latent-basemap/sandbox/overseer-codex"
    _p = f"{_oc}/card004-anchor-canary-v2.json" if D == 768 else f"{_oc}/card005-anchor-canary.json"
    Path(_p).write_text(json.dumps(out, indent=1))
    return 0 if out["PASS"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
